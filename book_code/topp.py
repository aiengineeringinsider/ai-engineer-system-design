import numpy as np

def sample(logits: np.ndarray, temperature: float, top_p: float, rng) -> int:
    if temperature == 0:
        return int(logits.argmax())
    z = logits / temperature
    p = np.exp(z - z.max())                       # subtract max: no overflow
    p /= p.sum()
    order = np.argsort(-p)
    before = np.cumsum(p[order]) - p[order]       # mass before each token
    keep = order[before < top_p]                  # always keeps the first one
    return int(rng.choice(keep, p=p[keep] / p[keep].sum()))
