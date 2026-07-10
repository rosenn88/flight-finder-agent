"""Test stand-in for a started endpoint: answers /api/tags, exits after 60s."""
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"models":[{"name":"llama3.2:3b"}]}')

    def log_message(self, *args):
        pass


threading.Timer(60, lambda: os._exit(0)).start()
HTTPServer(("127.0.0.1", 11500), Handler).serve_forever()
