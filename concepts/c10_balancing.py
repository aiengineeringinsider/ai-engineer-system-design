"""Concept 10: round robin against least outstanding tokens."""
import random


def simulate(policy, workers=8, requests=4000, seed=1):
    rng, free_at, waits = random.Random(seed), [0.0] * workers, []
    for i in range(requests):
        now = i * 0.29                                   # one request each 0.29 s
        tokens = 2000 if rng.random() < 0.1 else 100     # some answers are very long
        if policy == "round robin":
            w = i % workers
        else:                                            # the worker with the least work left
            w = min(range(workers), key=lambda k: max(free_at[k], now))
        start = max(now, free_at[w])
        waits.append(start - now)
        free_at[w] = start + tokens / 200                # 200 tokens each second
    waits.sort()
    return waits[len(waits) // 2], waits[int(0.95 * len(waits))]


def main():
    out = {}
    for policy in ("round robin", "least outstanding tokens"):
        p50, p95 = out[policy] = simulate(policy)
        print(f"{policy:26} wait P50 {p50:5.2f} s, P95 {p95:5.2f} s")
    assert out["least outstanding tokens"][1] < out["round robin"][1]


if __name__ == "__main__":
    main()
