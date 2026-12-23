import numpy as np

def release_gate(current: np.ndarray, new: np.ndarray, margin: float = 0.02,
                 rounds: int = 10_000, seed: int = 0) -> tuple[str, float, float]:
    """Scores of the two versions on the SAME examples, in the same order."""
    diff = new - current
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), (rounds, len(diff)))].mean(1)
    low, high = np.quantile(means, [0.025, 0.975])
    if low > -margin:
        return "PASS", low, high            # surely not worse than the margin
    if high < -margin:
        return "BLOCK", low, high           # surely worse
    return "MORE DATA", low, high           # the test set is too small to decide
