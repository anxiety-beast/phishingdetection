from app.detector import predict, train_q, features


def test_legitimate():
    assert predict('https://library.example.org')['label'] == 'legitimate'


def test_phishing_like():
    assert predict('https://verify.example.test')['label'] == 'phishing'


def test_ip_feature():
    assert features('http://203.0.113.8')['ip_host'] is True


def test_q_learning():
    q = train_q()
    assert q[0][0] > q[0][1]
    assert q[1][1] > q[1][0]
    assert q[2][1] > q[2][0]
