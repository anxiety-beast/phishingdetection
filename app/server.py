"""Small HTTP API, using only the Python standard library."""
import json
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock

from app.detector import predict

MAX_BODY_BYTES = 8192


class DetectorServer(ThreadingHTTPServer):
    """Counters belong to one running server. Never retain submitted text."""

    def __init__(self, address, handler):
        super().__init__(address, handler)
        self.started = time.monotonic()
        self._lock = Lock()
        self._counts = {'legitimate': 0, 'phishing': 0, 'rejected': 0}

    def count(self, outcome):
        with self._lock:
            self._counts[outcome] += 1

    def metrics(self):
        with self._lock:
            counts = self._counts.copy()
        return {'uptime_seconds': round(time.monotonic() - self.started, 2),
                'prediction_counts': counts}


class Handler(BaseHTTPRequestHandler):
    timeout = 5

    def log_message(self, format, *args):
        # The default implementation logs the entire request target, including
        # any query string. Counts are available from /metrics instead.
        pass

    def send_json(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == '/health':
            healthy = os.getenv('BROKEN_HEALTH', '0') != '1'
            self.send_json(200 if healthy else 503, {
                'status': 'ok' if healthy else 'unhealthy',
                'release': os.getenv('RELEASE', 'local'),
            })
        elif self.path == '/metrics':
            self.send_json(200, self.server.metrics())
        else:
            self.send_json(404, {'error': 'not found'})

    def reject(self, status, message):
        self.server.count('rejected')
        self.close_connection = True
        self.send_json(status, {'error': message})

    def do_POST(self):
        if self.path != '/predict':
            return self.send_json(404, {'error': 'not found'})
        if self.headers.get_content_type() != 'application/json':
            return self.reject(415, 'Expected application/json')
        lengths = self.headers.get_all('Content-Length', [])
        if ('Transfer-Encoding' in self.headers or len(lengths) != 1
                or not lengths[0].isascii() or not lengths[0].isdigit()):
            return self.reject(400, 'Expected a single valid Content-Length')
        digits = lengths[0].lstrip('0')
        if not digits:
            return self.reject(400, 'Request body is empty')
        if len(digits) > len(str(MAX_BODY_BYTES)) or int(digits) > MAX_BODY_BYTES:
            return self.reject(413, 'Request body exceeds 8192 bytes')
        length = int(digits)
        try:
            data = self.rfile.read(length)
        except TimeoutError:
            return self.reject(408, 'Request timed out')
        if len(data) != length:
            return self.reject(400, 'Incomplete request body')
        try:
            body = json.loads(data.decode('utf-8'))
        except (ValueError, RecursionError):
            return self.reject(400, 'Expected a valid UTF-8 JSON object')
        if not isinstance(body, dict):
            return self.reject(400, 'Expected a JSON object')
        try:
            result = predict(body.get('url'))
        except ValueError:
            return self.reject(400, 'Expected a valid HTTP or HTTPS URL')
        self.server.count(result['label'])
        self.send_json(200, result)


def make_server(host='127.0.0.1', port=8000):
    return DetectorServer((host, port), Handler)


if __name__ == '__main__':
    host = os.getenv('HOST', '127.0.0.1')
    port = int(os.getenv('PORT', '8000'))
    with make_server(host, port) as server:
        print(f'Listening on {host}:{port}', flush=True)
        server.serve_forever()
