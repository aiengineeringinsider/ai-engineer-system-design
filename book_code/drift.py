import numpy as np

def psi(reference: np.ndarray, live: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index. The bins come from the reference data."""
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))[1:-1]
    a = np.bincount(np.searchsorted(edges, reference), minlength=bins) / len(reference)
    b = np.bincount(np.searchsorted(edges, live), minlength=bins) / len(live)
    a, b = np.clip(a, 1e-4, None), np.clip(b, 1e-4, None)
    return float(((b - a) * np.log(b / a)).sum())
