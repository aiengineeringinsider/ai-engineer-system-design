"""Small helpers that the paper projects share. All data is local: no downloads."""
import math
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


def seed(n=0):
    torch.manual_seed(n)
    torch.set_num_threads(2)


def digits(classes=range(10)):
    """8x8 images of digits, scaled to 0..1. Returns x_train, y_train, x_test, y_test."""
    d = load_digits()
    keep = [i for i, y in enumerate(d.target) if y in set(classes)]
    x, y = d.data[keep] / 16.0, d.target[keep]
    a, b, c, e = train_test_split(x, y, test_size=0.25, random_state=0, stratify=y)
    f = lambda v: torch.tensor(v, dtype=torch.float32)
    return f(a), torch.tensor(c), f(b), torch.tensor(e)


def ring(n, modes=8, std=0.08):
    """Points from 8 small clusters on a circle of radius 2."""
    k = torch.randint(0, modes, (n,))
    angle = 2 * math.pi * k / modes
    return torch.stack([2 * angle.cos(), 2 * angle.sin()], 1) + std * torch.randn(n, 2)


def ring_report(points, modes=8):
    """How many clusters have points, and what part of the points is near a cluster."""
    angle = 2 * math.pi * torch.arange(modes) / modes
    centers = torch.stack([2 * angle.cos(), 2 * angle.sin()], 1)
    dist, near = torch.cdist(points, centers).min(1)
    good = dist < 0.32                      # 4 standard deviations
    counts = torch.bincount(near[good], minlength=modes)
    return int((counts > 0.02 * len(points)).sum()), float(good.float().mean())


def count(params):
    return sum(p.numel() for p in params if p.requires_grad)
