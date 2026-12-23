"""Concept 18: a shard for each group of tenants, and a plan for a very large one."""
import hashlib
from collections import Counter

BIG = {"mega-corp": 4}                       # this tenant gets 4 parts


def shard(tenant, document, shards=8):
    key = tenant
    if tenant in BIG:                        # spread one tenant across more than one shard
        part = int(hashlib.sha256(document.encode()).hexdigest(), 16) % BIG[tenant]
        key = f"{tenant}#{part}"
    return int(hashlib.sha256(key.encode()).hexdigest(), 16) % shards


def shards_to_search(tenant, shards=8):      # a query must ask all the parts
    parts = [f"{tenant}#{p}" for p in range(BIG[tenant])] if tenant in BIG else [tenant]
    return {int(hashlib.sha256(k.encode()).hexdigest(), 16) % shards for k in parts}


def main():
    load = lambda: Counter(shard(t, f"d{i}") for t, n in
                           [("mega-corp", 40_000)] + [(f"t{k}", 500) for k in range(100)] for i in range(n))
    split = max(load().values())
    parts = BIG.pop("mega-corp")
    whole = max(load().values())
    BIG["mega-corp"] = parts
    print(f"largest shard: {whole:,} documents, after the split: {split:,}")
    print("shards for t1:", shards_to_search("t1"), " for mega-corp:", shards_to_search("mega-corp"))
    assert split < whole


if __name__ == "__main__":
    main()
