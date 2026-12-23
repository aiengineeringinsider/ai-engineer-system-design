"""Concept 30: a lock that expires, and a number that stops an old worker."""


class Locks:
    def __init__(self):
        self.held, self.number = {}, 0             # name -> (owner, time of expiry)

    def acquire(self, name, owner, now, seconds=30):
        if name in self.held and self.held[name][1] > now:
            return None                            # a different worker has it
        self.number += 1                           # increases with each lock
        self.held[name] = (owner, now + seconds)
        return self.number


class Index:
    def __init__(self):
        self.content, self.highest = None, 0

    def replace(self, content, number):
        if number < self.highest:
            return "refused: old lock"
        self.highest, self.content = number, content
        return "ok"


def main():
    locks, index = Locks(), Index()
    a = locks.acquire("reindex", "worker A", now=0)     # A then stops for 40 seconds
    print("B at second 10:", locks.acquire("reindex", "worker B", now=10))
    b = locks.acquire("reindex", "worker B", now=31)    # the lock of A expired
    print("B writes:", index.replace("new index", b))
    print("A writes:", index.replace("old index", a))   # A continues and does not know
    assert index.content == "new index"


if __name__ == "__main__":
    main()
