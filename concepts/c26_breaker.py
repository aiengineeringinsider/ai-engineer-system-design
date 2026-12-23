"""Concept 26: timeout, retry with random waits, and a circuit breaker."""
import random


class Breaker:
    def __init__(self, failures=3, rest=30):
        self.failures, self.rest, self.count, self.open_until = failures, rest, 0, 0

    def call(self, f, now):
        if now < self.open_until:
            raise ConnectionError("circuit is open")          # fail immediately
        try:
            result = f()
        except TimeoutError:
            self.count += 1
            if self.count >= self.failures:
                self.open_until = now + self.rest             # rest, then try one call again
            raise
        self.count = 0
        return result


def waits(tries, base=0.5, longest=8, rng=random):
    """Exponential waits with full jitter, so clients do not return together."""
    return [rng.uniform(0, min(longest, base * 2 ** i)) for i in range(tries)]


def answer(primary, backup, breaker, now):
    try:
        return breaker.call(primary, now)
    except (TimeoutError, ConnectionError):
        return backup()


def main():
    calls = []
    def primary():
        calls.append(1); raise TimeoutError
    b = Breaker()
    results = {answer(primary, lambda: "answer from the backup model", b, now=t) for t in range(20)}
    print(results, "calls to the failed provider:", len(calls))
    print("waits:", [round(w, 2) for w in waits(5, rng=random.Random(0))])
    assert len(calls) == 3


if __name__ == "__main__":
    main()
