
def test_health(api):
    status, body = api('/health')
    assert status == 200 and body['status'] == 'ok'


def test_predict(api):
    status, body = api('/predict', {'url': 'https://example.org'})
    assert status == 200 and body['action'] == 0


def test_metrics(api):
    status, body = api('/metrics')
    assert status == 200 and body['uptime_seconds'] >= 0
