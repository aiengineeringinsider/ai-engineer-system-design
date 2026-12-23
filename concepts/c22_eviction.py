"""Concept 22: the hit rate of LRU, LFU, and FIFO."""
import random
from collections import Counter, OrderedDict


def hit_rate(policy, requests, size):
    kept, used, hits = OrderedDict(), Counter(), 0
    for key in requests:
        used[key] += 1
        if key in kept:
            hits += 1
            if policy == "LRU":
                kept.move_to_end(key)                     # now it is the newest
            continue
        if len(kept) >= size:
            if policy == "LFU":
                kept.pop(min(kept, key=used.__getitem__))   # the least used
            else:
                kept.popitem(last=False)                  # the oldest
        kept[key] = True
    return hits / len(requests)


def main():
    rng = random.Random(0)
    popular = lambda n, first: [first + int(rng.paretovariate(1.0)) for _ in range(n)]
    normal = popular(20_000, 0)
    batch = lambda i: list(range(10**6 + i * 300, 10**6 + (i + 1) * 300))      # keys that come one time
    scan = [k for i in range(10) for k in popular(1000, 0) + batch(i)]
    moved = popular(10_000, 0) + popular(10_000, 10**7)   # other questions become popular
    cases = {"a few popular questions": normal, "with a batch job": scan, "new popular questions": moved}
    for name, r in cases.items():
        print(f"{name:25}" + "   ".join(f"{p} {hit_rate(p, r, 100):.1%}" for p in ("LRU", "LFU", "FIFO")))
    assert hit_rate("LFU", scan, 100) > hit_rate("FIFO", scan, 100)


if __name__ == "__main__":
    main()
