"""Lab 9: LoRA from first principles. Train two small matrices, not the full matrix."""
import numpy as np


class LoRALinear:
    """y = x (W + scale * A B). W is frozen. Only A and B change."""

    def __init__(self, w: np.ndarray, rank: int, alpha: float = 8.0, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.w, self.scale = w, alpha / rank
        self.a = rng.normal(scale=0.1, size=(w.shape[0], rank))
        self.b = np.zeros((rank, w.shape[1]))      # zero: the first output is equal to the base model

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return x @ self.w + self.scale * (x @ self.a) @ self.b

    def step(self, x: np.ndarray, y: np.ndarray, lr: float) -> float:
        err = self(x) - y
        g = 2 * err / len(x)
        grad_b = self.scale * (x @ self.a).T @ g
        grad_a = self.scale * x.T @ (g @ self.b.T)
        self.a -= lr * grad_a
        self.b -= lr * grad_b
        return float((err ** 2).sum(1).mean())

    def merge(self) -> np.ndarray:
        """Add the adapter to the weights. Then the serving cost is the same as the base model."""
        return self.w + self.scale * self.a @ self.b

    @property
    def trainable(self) -> int:
        return self.a.size + self.b.size


def experiment(rank: int, steps: int = 1500, dim: int = 64, true_rank: int = 4):
    rng = np.random.default_rng(1)
    w = rng.normal(size=(dim, dim)) / np.sqrt(dim)
    change = rng.normal(size=(dim, true_rank)) @ rng.normal(size=(true_rank, dim)) / dim
    x = rng.normal(size=(512, dim))
    y = x @ (w + change)
    layer = LoRALinear(w.copy(), rank)
    first = layer.step(x, y, 0.0)
    for _ in range(steps):
        last = layer.step(x, y, 0.02)
    return layer, w, first, last


def main() -> None:
    print("The new task changes the weights with a matrix of rank 4.\n")
    print(f"{'rank':>4} {'trainable':>10} {'of full':>8} {'loss before':>12} {'loss after':>11}")
    for rank in (1, 2, 4, 8):
        layer, w, first, last = experiment(rank)
        print(f"{rank:>4} {layer.trainable:>10} {layer.trainable / w.size:>8.1%} {first:>12.4f} {last:>11.6f}")


if __name__ == "__main__":
    main()
