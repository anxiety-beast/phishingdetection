import pytest
from scripts.prioritize import prioritize
from scripts.risk import assess, read_tests, record_history, read_history
from scripts import deploy


def test_priority_previous_failure_then_dependency():
    tests = ['tests/test_detector.py::test_a','tests/test_api.py::test_b','tests/test_pipeline.py::test_c']
    result = prioritize(tests, ['app/detector.py'], {tests[2]: True})
    assert result[0][0] == tests[2]
    assert result[1][1] == result[2][1] == 20
    assert len(result) == len(tests)


def test_priority_direct_test_change():
    rows = prioritize(['tests/test_detector.py::a','tests/test_api.py::b'], ['tests/test_detector.py'], {})
    assert rows[0][0] == 'tests/test_detector.py::a' and rows[0][1] == 40


def test_risk_failed_tests_block():
    good = {'tests': 4, 'failures': 0, 'errors': 0, 'skipped': 0}
    bad = dict(good, failures=1)
    assert assess(['app/detector.py'], bad, [])['recommendation'].startswith('BLOCK')
    assert assess(['app/detector.py'], bad, [])['risk_score'] > assess(['app/detector.py'], good, [])['risk_score']


def test_risk_history(tmp_path):
    path = tmp_path / 'history.json'
    record_history('a', 'rolled_back', True, path)
    good = {'tests': 4, 'failures': 0, 'errors': 0, 'skipped': 0}
    assert assess([], good, read_history(path))['features']['recent_deployment_failure'] == 0
    record_history('b', 'rolled_back', False, path)
    assert assess([], good, read_history(path))['features']['recent_deployment_failure'] == 1


def test_read_junit(tmp_path):
    p = tmp_path / 'junit.xml'
    p.write_text('<testsuites><testsuite tests="3" failures="1" errors="0" skipped="0"/></testsuites>')
    assert read_tests(p)['failures'] == 1


@pytest.mark.parametrize('failure', ['preflight', 'post-switch'])
def test_rollback_orchestration(monkeypatch, tmp_path, failure):
    # Unit-test orchestration with fake Docker/HTTP; real Docker demo is separate.
    monkeypatch.setattr(deploy, 'STATE', tmp_path / 'state.json')
    deploy.save_state('blue', 'v1')
    events = []
    monkeypatch.setattr(deploy, 'ensure_network', lambda: None)
    monkeypatch.setattr(deploy, 'remove', lambda container: events.append(('remove', container)))
    monkeypatch.setattr(deploy, 'route', lambda slot: events.append(('route', slot)))
    monkeypatch.setattr(deploy, 'docker', lambda *args, **kw: events.append(args))
    monkeypatch.setattr(deploy, 'smoke', lambda base: None)
    monkeypatch.setattr(deploy, 'record_history', lambda *args: events.append(('history', *args)))
    def fake_health(base, release, attempts=15):
        if failure == 'preflight' and release == 'v2':
            raise RuntimeError('candidate unavailable')
        if failure == 'post-switch' and release == 'v2' and any(e[0] == 'stop' for e in events):
            raise RuntimeError('candidate stopped')
        return {'status': 'ok', 'release': release}
    monkeypatch.setattr(deploy, 'health', fake_health)
    assert deploy.deploy('demo', 'v2', broken=failure=='preflight', fail_after_switch=failure=='post-switch') == 2
    assert deploy.read_state() == {'slot':'blue','release':'v1'}
    if failure == 'post-switch':
        assert ('route','green') in events and ('route','blue') in events
    else:
        assert not any(e[0] == 'route' for e in events)


def test_successful_switch(monkeypatch, tmp_path):
    monkeypatch.setattr(deploy, 'STATE', tmp_path / 'state.json')
    deploy.save_state('blue', 'v1')
    for fn in ('ensure_network', 'remove', 'route', 'docker', 'smoke', 'record_history'):
        monkeypatch.setattr(deploy, fn, lambda *a, **kw: None)
    monkeypatch.setattr(deploy, 'health', lambda *a, **kw: {'status':'ok'})
    assert deploy.deploy('demo', 'v2') == 0
    assert deploy.read_state() == {'slot':'green','release':'v2'}


@pytest.mark.parametrize('wrong_label', [False, True])
def test_smoke_rejects_constant_or_inconsistent_predictor(monkeypatch, wrong_label):
    import io
    import json

    sent = []

    def request(req, timeout):
        sent.append(json.loads(req.data)['url'])
        result = {'label': 'legitimate', 'action': int(wrong_label and len(sent) == 2)}
        response = io.BytesIO(json.dumps(result).encode())
        response.status = 200
        return response

    monkeypatch.setattr(deploy.urllib.request, 'urlopen', request)
    with pytest.raises(RuntimeError, match='phishing'):
        deploy.smoke('http://127.0.0.1:8080')
    assert sent == ['https://example.org', 'https://verify.example.test']


def test_failed_rollback_smoke_never_prints_verified(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(deploy, 'STATE', tmp_path / 'state.json')
    deploy.save_state('blue', 'v1')
    for fn in ('ensure_network', 'remove', 'route', 'docker', 'record_history'):
        monkeypatch.setattr(deploy, fn, lambda *a, **kw: None)
    monkeypatch.setattr(deploy, 'health', lambda *a, **kw: {'status': 'ok'})

    def fail_smoke(base):
        raise RuntimeError('detector unavailable')

    monkeypatch.setattr(deploy, 'smoke', fail_smoke)
    assert deploy.deploy('demo', 'v2') == 3
    output = capsys.readouterr().out
    assert 'ROLLBACK FAILED' in output
    assert 'ROLLBACK VERIFIED' not in output


@pytest.mark.parametrize('exists', [False, True])
def test_gateway_waits_for_nginx_before_reloading(monkeypatch, exists):
    from subprocess import CompletedProcess

    pids = iter([(1, ''), (0, ''), (0, '1\n')])
    operations = []

    def docker(*args, **kwargs):
        if args[0] == 'inspect':
            return CompletedProcess(args, 0 if exists else 1)
        if args[-1] == '/run/nginx.pid':
            operations.append('probe')
            status, text = next(pids)
            return CompletedProcess(args, status, stdout=text)
        if args[0] == 'exec':
            assert 'nginx -t && nginx -s reload' in args[-1]
            assert 'phish-stage-green:8080' in kwargs['data']
            operations.append('reload')
        else:
            operations.append(args[0])
        return CompletedProcess(args, 0)

    monkeypatch.setattr(deploy, 'docker', docker)
    monkeypatch.setattr(deploy.time, 'sleep', lambda _: None)
    deploy.route('green')
    assert operations == ['start' if exists else 'run', 'probe', 'probe', 'probe', 'reload']


def test_gateway_timeout_does_not_reload(monkeypatch):
    from subprocess import CompletedProcess

    def docker(*args, **kwargs):
        assert args == ('exec', deploy.GATEWAY, 'cat', '/run/nginx.pid')
        return CompletedProcess(args, 0, stdout='0\n')

    sleeps = []
    monkeypatch.setattr(deploy, 'docker', docker)
    monkeypatch.setattr(deploy.time, 'sleep', sleeps.append)
    with pytest.raises(RuntimeError, match='valid nginx PID'):
        deploy.wait_for_gateway(attempts=3)
    assert len(sleeps) == 2
