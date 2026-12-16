"""Small HTTP API, using only the Python standard library."""
import json
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from app.detector import predict

START = time.monotonic()

class Handler(BaseHTTPRequestHandler):
    def send_json(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == '/health':
            healthy = os.getenv('BROKEN_HEALTH', '0') != '1'
            self.send_json(200 if healthy else 503, {'status': 'ok' if healthy else 'unhealthy', 'release': os.getenv('RELEASE', 'local')})
        elif self.path == '/metrics':
            self.send_json(200, {'uptime_seconds': round(time.monotonic() - START, 2)})
        else:
            self.send_json(404, {'error': 'not found'})

    def do_POST(self):
        if self.path != '/predict':
            return self.send_json(404, {'error': 'not found'})
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if length <= 0 or length > 8192:
                raise ValueError('Invalid request size')
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError('Expected JSON object')
            result = predict(body.get('url'))
        except (ValueError, UnicodeError, TypeError) as exc:
            return self.send_json(400, {'error': str(exc)})
        self.send_json(200, result)


def make_server(host='127.0.0.1', port=8000):
    return ThreadingHTTPServer((host, port), Handler)


if __name__ == '__main__':
    host = os.getenv('HOST', '127.0.0.1')
    port = int(os.getenv('PORT', '8000'))
    with make_server(host, port) as server:
        print(f'Listening on {host}:{port}', flush=True)
        server.serve_forever()
