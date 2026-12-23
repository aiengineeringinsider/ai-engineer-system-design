"""Concept 31: find a healthy server that has the correct model."""


class Registry:
    def __init__(self, ttl=15):
        self.ttl, self.servers = ttl, {}

    def heartbeat(self, address, model, load, now):      # each server sends this every 5 seconds
        self.servers[address] = {"model": model, "load": load, "seen": now}

    def find(self, model, now):
        ready = [(s["load"], a) for a, s in self.servers.items()
                 if s["model"] == model and now - s["seen"] <= self.ttl]
        if not ready:
            raise LookupError(f"no healthy server for {model}")
        return min(ready)[1]                             # the least busy one


def main():
    r = Registry()
    r.heartbeat("10.0.0.1:8000", "small-v2", load=0.2, now=0)
    r.heartbeat("10.0.0.2:8000", "small-v2", load=0.7, now=0)
    print("second 5: ", r.find("small-v2", now=5))
    r.heartbeat("10.0.0.2:8000", "small-v2", load=0.7, now=15)   # the first server is silent
    print("second 20:", r.find("small-v2", now=20))
    assert r.find("small-v2", now=20) == "10.0.0.2:8000"


if __name__ == "__main__":
    main()
