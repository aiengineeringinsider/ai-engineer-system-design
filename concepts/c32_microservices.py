"""Concept 32: one interface, first in the same process and later as a service."""
import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

DOCS = {"refund": "Refunds take 5 days.", "shipping": "Shipping is free."}


class LocalSearch:
    def search(self, query):
        return [text for word, text in DOCS.items() if word in query.lower()]


class RemoteSearch:                                     # same method, different place
    def __init__(self, url):
        self.url = url

    def search(self, query):
        r = urllib.request.Request(self.url, json.dumps({"query": query}).encode())
        with urllib.request.urlopen(r, timeout=2) as response:      # a network call can fail
            return json.load(response)


def assistant(question, search):                        # does not know which one it gets
    return " ".join(search.search(question)) or "I do not know."


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        query = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["query"]
        self.send_response(200); self.end_headers()
        self.wfile.write(json.dumps(LocalSearch().search(query)).encode())

    def log_message(self, *args):
        pass


def main():
    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    local = assistant("When do I get my refund?", LocalSearch())
    remote = assistant("When do I get my refund?", RemoteSearch(f"http://127.0.0.1:{server.server_port}"))
    server.shutdown()
    print(local, "|", remote)
    assert local == remote == "Refunds take 5 days."


if __name__ == "__main__":
    main()
