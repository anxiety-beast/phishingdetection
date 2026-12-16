import json
import threading
import urllib.request
import urllib.error
import pytest
from app.server import make_server

@pytest.fixture(scope='session')
def api():
    server = make_server(port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f'http://127.0.0.1:{server.server_port}'
    def call(path, payload=None):
        req = urllib.request.Request(base + path, data=None if payload is None else json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(req, timeout=3) as response:
                return response.status, json.load(response)
        except urllib.error.HTTPError as response:
            return response.code, json.load(response)
    yield call
    server.shutdown()
    server.server_close()
    thread.join(timeout=3)


def pytest_addoption(parser):
    parser.addoption('--changed', action='store', default=None, help='Comma-separated changed paths for demo')


def pytest_collection_modifyitems(config, items):
    from scripts.prioritize import changed_files, prioritize
    override = config.getoption('--changed')
    paths = override.split(',') if override is not None else changed_files()
    last = config.cache.get('cache/lastfailed', {})
    order = prioritize([item.nodeid for item in items], paths, last)
    by_id = {item.nodeid: item for item in items}
    items[:] = [by_id[nodeid] for nodeid, _, _ in order]
    print('\nTest priority:')
    for nodeid, score, reason in order:
        print(f'  {score:2d} {reason:20s} {nodeid}')
