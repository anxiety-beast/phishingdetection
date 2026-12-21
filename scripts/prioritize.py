"""Dependency-aware ordering; never drops regression tests."""
import os
import subprocess

DEPENDENCIES = {
    'tests/test_detector.py': ('app/detector.py',),
    'tests/test_api.py': ('app/server.py', 'app/detector.py', 'conftest.py'),
    'tests/test_http.py': ('app/server.py', 'app/detector.py', 'scripts/deploy.py'),
    'tests/test_ai_generated.py': ('app/server.py', 'app/detector.py', 'conftest.py'),
    'tests/test_pipeline.py': ('scripts/', '.github/workflows/', 'Dockerfile', 'conftest.py'),
}


def git(*args):
    p = subprocess.run(['git', *args], capture_output=True, text=True)
    return p.stdout.splitlines() if p.returncode == 0 else None


def changed_files():
    base = os.getenv('BASE_SHA', '')
    if not base or set(base) == {'0'} or not git('rev-parse', '--verify', base):
        base = 'HEAD~1'
    committed = git('diff', '--name-only', base, 'HEAD')
    if committed is None:
        committed = git('ls-files') or []
    local = git('diff', '--name-only', 'HEAD') or []
    untracked = git('ls-files', '--others', '--exclude-standard') or []
    return sorted(set(committed + local + untracked))


def prioritize(nodeids, paths, lastfailed):
    paths = [p.replace('\\', '/') for p in paths]
    rows = []
    for nodeid in nodeids:
        file = nodeid.split('::')[0].replace('\\', '/')
        direct = file in paths
        affected = any(p == d or (d.endswith('/') and p.startswith(d)) for p in paths for d in DEPENDENCIES.get(file, ()))
        prior = bool(lastfailed.get(nodeid))
        score = 100 * prior + 40 * direct + 20 * affected
        reason = '+'.join(name for enabled, name in [(prior, 'previous failure'), (direct, 'modified test'), (affected, 'dependency')] if enabled) or 'regression'
        rows.append((nodeid, score, reason))
    return sorted(rows, key=lambda r: (-r[1], r[0]))
