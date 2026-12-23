import numpy as np

def top_k(query: np.ndarray, docs: np.ndarray, k: int) -> list[tuple[int, float]]:
    q = query / max(np.linalg.norm(query), 1e-12)
    d = docs / np.maximum(np.linalg.norm(docs, axis=1, keepdims=True), 1e-12)
    scores = d @ q
    k = min(k, len(scores))
    best = np.argpartition(-scores, k - 1)[:k]        # O(n), not sorted
    best = best[np.argsort(-scores[best])]            # sort only k items
    return [(int(i), float(scores[i])) for i in best]
