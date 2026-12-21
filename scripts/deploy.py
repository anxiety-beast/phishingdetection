"""Local/CI Docker staging with two slots and a fixed nginx gateway."""
import argparse
import json
import re
import subprocess
import time
import urllib.request
from pathlib import Path
from scripts.risk import record_history

NETWORK = 'phish-stage-net'
GATEWAY = 'phish-stage-gateway'
STATE = Path('.staging/state.json')
PORTS = {'blue': 18081, 'green': 18082}
PUBLIC = 'http://127.0.0.1:8080'


def docker(*args, check=True, data=None):
    result = subprocess.run(['docker', *args], input=data, text=True, capture_output=True)
    if check and result.returncode:
        raise RuntimeError(f'docker {args[0]} failed: {result.stderr.strip()}')
    return result


def name(slot):
    return 'phish-stage-' + slot


def ensure_network():
    if docker('network', 'inspect', NETWORK, check=False).returncode:
        docker('network', 'create', NETWORK)


def remove(container):
    docker('rm', '-f', container, check=False)


def wait_for_gateway(attempts=40):
    """Docker can return while the nginx entrypoint is still initializing."""
    for attempt in range(attempts):
        result = docker('exec', GATEWAY, 'cat', '/run/nginx.pid', check=False)
        pid = result.stdout.strip()
        if result.returncode == 0 and pid.isdecimal() and int(pid) > 0:
            return
        if attempt + 1 < attempts:
            time.sleep(0.25)
    raise RuntimeError('Staging gateway did not publish a valid nginx PID in time')


def route(slot):
    if docker('inspect', GATEWAY, check=False).returncode:
        docker('run', '-d', '--name', GATEWAY, '--network', NETWORK, '-p', '127.0.0.1:8080:80', 'nginx:alpine')
    else:
        docker('start', GATEWAY)
    wait_for_gateway()
    config = f'server {{ listen 80; location / {{ proxy_pass http://{name(slot)}:8080; proxy_connect_timeout 2s; proxy_read_timeout 3s; }} }}\n'
    docker('exec', '-i', GATEWAY, 'sh', '-c', 'cat > /etc/nginx/conf.d/default.conf && nginx -t && nginx -s reload', data=config)
    print(f'Gateway routed to {slot}', flush=True)


def health(base, release, attempts=15):
    for _ in range(attempts):
        try:
            with urllib.request.urlopen(base + '/health', timeout=2) as response:
                body = json.load(response)
                if response.status == 200 and body.get('status') == 'ok' and body.get('release') == release:
                    return body
        except (OSError, ValueError):
            pass
        time.sleep(1)
    raise RuntimeError(f'Health check failed: {base}, expected release={release}')


def smoke(base):
    """Check both decisions. A detector stuck on one label must fail staging."""
    for url, label, action in (
        ('https://example.org', 'legitimate', 0),
        ('https://verify.example.test', 'phishing', 1),
    ):
        req = urllib.request.Request(
            base + '/predict', data=json.dumps({'url': url}).encode(),
            headers={'Content-Type': 'application/json'},
        )
        with urllib.request.urlopen(req, timeout=3) as response:
            result = json.load(response)
            if (response.status != 200 or not isinstance(result, dict)
                    or result.get('label') != label or result.get('action') != action):
                raise RuntimeError(f'Prediction smoke test failed for {label} fixture')


def read_state():
    return json.loads(STATE.read_text()) if STATE.exists() else None


def save_state(slot, release):
    STATE.parent.mkdir(parents=True, exist_ok=True)
    temp = STATE.with_suffix('.tmp')
    temp.write_text(json.dumps({'slot': slot, 'release': release}, indent=2))
    temp.replace(STATE)


def deploy(image, release, broken=False, fail_after_switch=False):
    if not re.fullmatch(r'[A-Za-z0-9._-]{1,80}', release):
        raise ValueError('Invalid release identifier')
    old = read_state()
    if old:
        health(PUBLIC, old['release'], attempts=3)
    elif broken or fail_after_switch:
        raise RuntimeError('Deploy a stable release before testing rollback')
    slot = 'green' if old and old['slot'] == 'blue' else 'blue'
    demo = broken or fail_after_switch
    switched = False
    ensure_network()
    remove(name(slot))
    try:
        docker('run', '-d', '--name', name(slot), '--network', NETWORK,
               '-p', f'127.0.0.1:{PORTS[slot]}:8080', '-e', f'RELEASE={release}',
               '-e', f'BROKEN_HEALTH={int(broken)}', image)
        direct = f'http://127.0.0.1:{PORTS[slot]}'
        print('Candidate preflight:', health(direct, release, attempts=6 if broken else 20), flush=True)
        smoke(direct)
        switched = True  # route may partially change even when the command raises
        route(slot)
        print('Gateway post-switch:', health(PUBLIC, release), flush=True)
        if fail_after_switch:
            print('Injecting real candidate outage after switch', flush=True)
            docker('stop', name(slot))
        health(PUBLIC, release, attempts=4)
        smoke(PUBLIC)
    except Exception as exc:
        print(f'Deployment failed: {exc}', flush=True)
        try:
            if old:
                if switched:
                    route(old['slot'])
                restored = health(PUBLIC, old['release'])
                smoke(PUBLIC)
                print('ROLLBACK VERIFIED:', restored, flush=True)
            else:
                remove(GATEWAY)
            remove(name(slot))
        except Exception as rollback_error:
            print(f'ROLLBACK FAILED: {rollback_error}', flush=True)
            record_history(release, 'rollback_failed', demo)
            return 3
        record_history(release, 'rolled_back' if old else 'failed', demo)
        return 2 if old else 1
    save_state(slot, release)
    record_history(release, 'success', demo)
    print(f'DEPLOYMENT SUCCESS: {slot} / {release}', flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    deploy_parser = sub.add_parser('deploy')
    deploy_parser.add_argument('--image', required=True)
    deploy_parser.add_argument('--release', required=True)
    flags = deploy_parser.add_mutually_exclusive_group()
    flags.add_argument('--broken', action='store_true')
    flags.add_argument('--fail-after-switch', action='store_true')
    status = sub.add_parser('status')
    status.add_argument('--expect')
    sub.add_parser('cleanup')
    args = parser.parse_args()
    if args.command == 'deploy':
        return deploy(args.image, args.release, args.broken, args.fail_after_switch)
    if args.command == 'status':
        current = read_state()
        if not current:
            raise RuntimeError('No deployment')
        print('Active state:', current)
        print('Gateway:', health(PUBLIC, args.expect or current['release']))
        smoke(PUBLIC)
        return 0
    for container in (GATEWAY, name('blue'), name('green')):
        remove(container)
    docker('network', 'rm', NETWORK, check=False)
    STATE.unlink(missing_ok=True)
    print('Staging removed; deployment history retained.')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
