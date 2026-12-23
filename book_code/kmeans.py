import numpy as np

def kmeans(x: np.ndarray, k: int, steps: int = 50, seed: int = 0):
    rng = np.random.default_rng(seed)
    centers = x[rng.choice(len(x), k, replace=False)].astype(float)
    for _ in range(steps):
        distance = ((x[:, None] - centers[None]) ** 2).sum(-1)     # (n, k)
        label = distance.argmin(1)
        new = np.array([x[label == j].mean(0) if (label == j).any() else centers[j]
                        for j in range(k)])
        if np.allclose(new, centers):
            break
        centers = new
    return centers, label
