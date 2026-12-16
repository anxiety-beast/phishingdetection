"""Offline one-step Q-learning demonstration; never requests a submitted URL."""
import ipaddress
from urllib.parse import urlsplit

# Synthetic, reserved-domain examples. Labels: 0 = benign, 1 = suspicious.
TRAIN = [
    ('https://example.com', 0), ('https://docs.example.org/help', 0),
    ('https://shop.example.net/products', 0), ('http://example.org', 0),
    ('https://a.example.com/about', 0), ('https://www.example.net', 0),
    ('http://192.0.2.5/login', 1), ('https://verify-account.example.test/login', 1),
    ('https://secure-update.example.test', 1), ('https://example.com@fake.test', 1),
    ('https://a.b.c.d.example.test/login', 1),
    ('https://example.test/' + 'x' * 110, 1),
    ('http://198.51.100.3', 1), ('http://192.0.2.9@verify.example.test', 1), ('https://verify.a.b.c.example.test/' + 'x' * 100, 1), ('https://login.example.test/reset', 1),
]


def features(url):
    if not isinstance(url, str) or not url or len(url) > 2048 or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in url):
        raise ValueError('URL must be a nonempty string of at most 2048 characters without whitespace')
    try:
        parsed = urlsplit(url)
        host = parsed.hostname
        _ = parsed.port
    except ValueError as exc:
        raise ValueError('Invalid URL') from exc
    if parsed.scheme not in ('http', 'https') or not host or '\\' in url:
        raise ValueError('Only valid HTTP/HTTPS URLs are supported')
    try:
        ipaddress.ip_address(host)
        ip = True
    except ValueError:
        ip = False
        try:
            labels = host.rstrip('.').encode('idna').decode('ascii').split('.')
        except UnicodeError as exc:
            raise ValueError('Invalid hostname') from exc
        if len(labels) < 2 or any(not x or len(x) > 63 or x.startswith('-') or x.endswith('-') or not all(c.isalnum() or c == '-' for c in x) for x in labels):
            raise ValueError('Invalid hostname')
    return {
        'ip_host': ip,
        'userinfo': parsed.username is not None,
        'long_url': len(url) >= 100,
        'many_subdomains': host.count('.') >= 4 and not ip,
        'suspicious_words': any(w in host.lower() for w in ('login', 'verify', 'secure-update', 'password', 'account-update')),
    }


def state(url):
    # Bucket states to permit generalization with the very small toy dataset.
    return min(2, sum(features(url).values()))


def train_q(examples=TRAIN, epochs=30, alpha=0.2):
    q = [[0.0, 0.0] for _ in range(3)]
    for _ in range(epochs):
        for url, label in examples:
            s = state(url)
            # Explore both actions; one-step terminal episode, so gamma = 0.
            for action in (0, 1):
                reward = 1.0 if action == label else -1.0
                q[s][action] += alpha * (reward - q[s][action])
    return q


Q = train_q()


def predict(url):
    f = features(url)
    s = min(2, sum(f.values()))
    action = int(Q[s][1] > Q[s][0])
    return {'label': 'phishing' if action else 'legitimate', 'action': action,
            'state': s, 'q_values': [round(v, 4) for v in Q[s]], 'features': f,
            'model': 'toy-contextual-q-learning'}
