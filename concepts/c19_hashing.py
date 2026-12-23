"""Concept 19: add a cache server and move only a few keys."""
import bisect
import hashlib


def h(text):
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


class Ring:
    def __init__(self, nodes, points=200):          # many points make the load equal
        self.ring = sorted((h(f"{n}#{i}"), n) for n in nodes for i in range(points))
        self.places = [p for p, _ in self.ring]

    def node(self, key):                            # the first point after the key
        i = bisect.bisect(self.places, h(key)) % len(self.ring)
        return self.ring[i][1]


def main():
    keys = [f"conversation-{i}" for i in range(20_000)]
    old, new = [f"gpu{i}" for i in range(10)], [f"gpu{i}" for i in range(11)]
    a, b = Ring(old), Ring(new)
    ring = sum(a.node(k) != b.node(k) for k in keys) / len(keys)
    modulo = sum(h(k) % 10 != h(k) % 11 for k in keys) / len(keys)
    print(f"keys that move from 10 to 11 servers: ring {ring:.0%}, modulo {modulo:.0%}")
    assert ring < 0.15 < 0.8 < modulo


if __name__ == "__main__":
    main()
