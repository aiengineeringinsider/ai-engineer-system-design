"""Concept 12: a new TCP connection for each call, or one that stays open."""
import http.client
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"                      # permits connections that stay open
    disable_nagle_algorithm = True                     # send small packets immediately

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"ok")

    def log_message(self, *args):
        pass


def new_connections(port, n):
    for _ in range(n):
        c = http.client.HTTPConnection("127.0.0.1", port)
        c.request("GET", "/"); c.getresponse().read(); c.close()


def one_connection(port, n):
    c = http.client.HTTPConnection("127.0.0.1", port)
    for _ in range(n):
        c.request("GET", "/"); c.getresponse().read()
    c.close()


def main():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    for f in (new_connections, one_connection):
        start = time.perf_counter(); f(server.server_port, 500)
        print(f"{f.__name__:16} {(time.perf_counter() - start) * 2:.2f} ms for each call")
    server.shutdown()


if __name__ == "__main__":
    main()
