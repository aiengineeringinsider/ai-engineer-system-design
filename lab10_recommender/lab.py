"""Lab 10: a recommender with candidate generation, ranking, and diversity."""
import numpy as np


class Recommender:
    """Stage 1 uses a fast score on all items. Stage 2 uses a better score on some items."""

    def __init__(self, items: int = 5000, dim: int = 16, creators: int = 50, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.true = rng.normal(size=(items, dim))
        self.fast = self.true + 0.8 * rng.normal(size=(items, dim))      # item tower: approximate
        self.quality = rng.normal(size=items)
        self.creator = rng.integers(0, creators, items)

    def value(self, user: np.ndarray, ids: np.ndarray) -> np.ndarray:
        """The ranking model. It is accurate but expensive."""
        return self.true[ids] @ user + self.quality[ids]

    def candidates(self, user: np.ndarray, n: int) -> np.ndarray:
        return np.argsort(-(self.fast @ user))[:n]

    def recommend(self, user: np.ndarray, n: int = 300, k: int = 10, per_creator: int = 2) -> np.ndarray:
        ids = self.candidates(user, n)
        ids = ids[np.argsort(-self.value(user, ids))]
        slate, count = [], {}
        for i in ids:
            c = self.creator[i]
            if count.get(c, 0) < per_creator:
                slate.append(i)
                count[c] = count.get(c, 0) + 1
            if len(slate) == k:
                break
        return np.array(slate)


def main() -> None:
    r = Recommender()
    users = np.random.default_rng(1).normal(size=(50, 16))
    everything = np.arange(len(r.true))
    print(f"{'candidates':>11} {'ranker calls':>13} {'part of the best value':>23}")
    best = [np.sort(r.value(u, everything))[-10:].sum() for u in users]
    for n in (10, 50, 300, 1000, 5000):
        got = [r.value(u, r.recommend(u, n, per_creator=99)).sum() for u in users]
        print(f"{n:>11} {n / len(everything):>12.1%} {np.sum(got) / np.sum(best):>23.1%}")
    slate = r.recommend(users[0])
    print("\ncreators in one slate (maximum 2 items each):", r.creator[slate].tolist())


if __name__ == "__main__":
    main()
