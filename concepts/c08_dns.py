"""Concept 8: a DNS cache, and how long a failover takes."""


class Resolver:
    def __init__(self, records):
        self.records, self.cache = records, {}      # name -> (address, time to live)

    def lookup(self, name, now):
        address, expires = self.cache.get(name, (None, 0))
        if now >= expires:                          # ask the DNS server again
            address, ttl = self.records[name]
            self.cache[name] = (address, now + ttl)
        return address


def main():
    records = {"api.example.com": ("10.0.0.1", 60)}
    r = Resolver(records)
    r.lookup("api.example.com", now=0)
    records["api.example.com"] = ("10.1.0.1", 60)   # move the traffic to a different region
    seen = {t: r.lookup("api.example.com", t) for t in (10, 59, 60)}
    print(seen)
    assert seen[59] == "10.0.0.1" and seen[60] == "10.1.0.1"


if __name__ == "__main__":
    main()
