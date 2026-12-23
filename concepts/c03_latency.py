"""Concept 3: many calls make a rare slow call frequent."""
import random


def percentile(values, p):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(p / 100 * len(ordered)))]


def call(rng):                                   # 1 of 100 calls is slow
    return 1000 if rng.random() < 0.01 else rng.uniform(20, 40)


def request(rng, parallel_calls):                # the slowest call sets the time
    return max(call(rng) for _ in range(parallel_calls))


def main():
    rng = random.Random(0)
    for n in (1, 10, 50):
        t = [request(rng, n) for _ in range(20_000)]
        slow = sum(x == 1000 for x in t) / len(t)
        print(f"{n:3} calls: P50 {percentile(t, 50):6.0f} ms, P95 {percentile(t, 95):6.0f} ms, slow {slow:.1%}")
    assert abs(slow - (1 - 0.99 ** 50)) < 0.02


if __name__ == "__main__":
    main()
