"""Exercise a real loopback server with inert example URLs."""
import http.client
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from app.server import make_server, MAX_BODY_BYTES
from scripts.deploy import smoke


@pytest.fixture
def server():
    with make_server(port=0) as instance:
        thread = threading.Thread(target=instance.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        try:
            yield instance
        finally:
            instance.shutdown()
            thread.join(timeout=3)


def request(server, data=None, content_type='application/json', path='/predict', lengths=None):
    conn = http.client.HTTPConnection(*server.server_address, timeout=3)
    try:
        conn.putrequest('GET' if data is None else 'POST', path)
        if data is not None:
            conn.putheader('Content-Type', content_type)
            for length in ([str(len(data))] if lengths is None else lengths):
                conn.putheader('Content-Length', length)
        conn.endheaders(data)
        response = conn.getresponse()
        assert response.getheader('Cache-Control') == 'no-store'
        return response.status, json.load(response)
    finally:
        conn.close()


def test_real_staging_smoke(server):
    smoke(f'http://127.0.0.1:{server.server_port}')
    status, metrics = request(server, path='/metrics')
    assert status == 200
    assert metrics['prediction_counts'] == {'legitimate': 1, 'phishing': 1, 'rejected': 0}


@pytest.mark.parametrize('lengths', [[], ['2', '2'], ['zero'], ['-1'], ['0']])
def test_bad_lengths(server, lengths):
    assert request(server, b'{}', lengths=lengths)[0] == 400


@pytest.mark.parametrize('data', [b'{', b'\xff', b'[' * 1500 + b']' * 1500, b'null'])
def test_bad_json(server, data):
    assert request(server, data)[0] == 400


def test_content_type_and_size_boundaries(server):
    sample = b'{"url":"https://example.org"}'.ljust(MAX_BODY_BYTES)
    assert request(server, sample, 'text/plain')[0] == 415
    assert request(server, sample, 'application/json; charset=utf-8')[0] == 200
    assert request(server, sample + b' ')[0] == 413
    assert request(server, b'{}', lengths=['9' * 5000])[0] == 413


def test_aggregate_counts_are_thread_safe(server):
    def send(i):
        return request(server, b'{}' if i % 2 else b'{"url":"https://example.org"}')[0]

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(send, range(20))) == [200, 400] * 10
    assert request(server, path='/metrics')[1]['prediction_counts'] == {
        'legitimate': 10, 'phishing': 0, 'rejected': 10,
    }


def test_request_text_is_absent_from_responses_and_logs(server, capfd):
    secret = 'sample-private-marker'
    sample = json.dumps({'url': 'https://example.org/?value=' + secret}).encode()
    results = [
        request(server, sample),
        request(server, sample[:-1]),
        request(server, path='/unknown?value=' + secret),
        request(server, path='/metrics'),
    ]
    assert [status for status, _ in results] == [200, 400, 404, 200]
    assert secret not in repr(results)
    assert secret not in ''.join(capfd.readouterr())
