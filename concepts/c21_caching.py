"""Concept 21: cache-aside for embeddings, with only one calculation at a time."""
import threading
import time


class EmbeddingCache:
    def __init__(self, model, version):
        self.model, self.version, self.data = model, version, {}
        self.locks, self.guard, self.calls = {}, threading.Lock(), 0

    def get(self, text):
        key = (self.version, text)                    # a new model version gets new keys
        if key in self.data:
            return self.data[key]
        with self.guard:
            lock = self.locks.setdefault(key, threading.Lock())
        with lock:                                    # the others wait for the first one
            if key not in self.data:
                self.calls += 1
                self.data[key] = self.model(text)
        return self.data[key]


def main():
    def slow_model(text):
        time.sleep(0.05)
        return [len(text), text.count("a")]
    cache = EmbeddingCache(slow_model, version="v1")
    threads = [threading.Thread(target=cache.get, args=("refund policy",)) for _ in range(50)]
    [t.start() for t in threads]; [t.join() for t in threads]
    print("50 requests at the same time, model calls:", cache.calls)
    assert cache.calls == 1


if __name__ == "__main__":
    main()
