"""Concept 9: decide what an edge server can keep."""


def cache_header(path, private=False):
    if path.startswith("/v1/chat") or private:
        return "no-store"                                   # each answer is different or private
    if "." in path and path.startswith("/assets/"):
        return "public, max-age=31536000, immutable"        # the name changes with the content
    return "public, max-age=60, stale-while-revalidate=600"  # show the old page, update behind it


class Edge:
    def __init__(self, origin):
        self.origin, self.kept, self.hits, self.total = origin, {}, 0, 0

    def get(self, path):
        self.total += 1
        if path in self.kept:
            self.hits += 1
            return self.kept[path]
        body = self.origin(path)
        if cache_header(path) != "no-store":
            self.kept[path] = body
        return body


def main():
    edge = Edge(lambda p: f"content of {p}")
    for _ in range(100):
        for path in ("/assets/app.3f9a.js", "/docs/start", "/v1/chat/completions"):
            edge.get(path)
    print(f"requests {edge.total}, answered at the edge {edge.hits / edge.total:.0%}")
    assert edge.hits == 198


if __name__ == "__main__":
    main()
