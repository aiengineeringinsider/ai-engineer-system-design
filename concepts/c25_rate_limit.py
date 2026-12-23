"""Concept 25: limit the tokens of each team in a window of one minute."""
from collections import defaultdict, deque


class TokenLimit:
    def __init__(self, tokens_per_minute):
        self.limit, self.used = tokens_per_minute, defaultdict(deque)

    def allow(self, team, tokens, now):
        w = self.used[team]
        while w and w[0][0] <= now - 60:                  # remove entries that are too old
            w.popleft()
        total = sum(t for _, t in w)
        if total + tokens <= self.limit:
            w.append((now, tokens))
            return True, 0
        if tokens > self.limit:
            return False, None                            # this request can never fit
        for when, t in w:                                 # when is there sufficient space?
            total -= t
            if total + tokens <= self.limit:
                return False, when + 60 - now             # the value for Retry-After


def main():
    r = TokenLimit(10_000)
    for now, tokens in ((0, 6000), (20, 3000), (30, 4000), (61, 4000)):
        print(f"second {now:2}, {tokens} tokens:", r.allow("search", tokens, now))
    assert r.allow("support", 9000, 61) == (True, 0)      # each team has its own limit


if __name__ == "__main__":
    main()
