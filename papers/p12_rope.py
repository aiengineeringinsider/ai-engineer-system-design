"""Paper 12. RoFormer: rotate queries and keys, so attention sees the distance."""
import torch
from torch import nn
from shared import seed

VOCAB, DIM, BACK = 16, 64, 3


def rotate(x, pos, base=10000.0):
    """Turn each pair of numbers in x by an angle that grows with the position."""
    half = x.shape[-1] // 2
    angle = pos[:, None] * base ** (-torch.arange(half) / half)
    a, b = x[..., :half], x[..., half:]
    return torch.cat([a * angle.cos() - b * angle.sin(), a * angle.sin() + b * angle.cos()], -1)


class Model(nn.Module):
    def __init__(self, rope, longest=256):
        super().__init__()
        self.rope, self.embed = rope, nn.Embedding(VOCAB, DIM)
        self.pos = None if rope else nn.Embedding(longest, DIM)
        self.q, self.k, self.v = (nn.Linear(DIM, DIM, bias=False) for _ in range(3))
        self.head = nn.Linear(DIM, VOCAB)

    def forward(self, ids):
        pos = torch.arange(ids.shape[1])
        x = self.embed(ids) + (0 if self.rope else self.pos(pos))
        q, k = self.q(x), self.k(x)
        if self.rope:
            q, k = rotate(q, pos), rotate(k, pos)
        return self.head(nn.functional.scaled_dot_product_attention(q, k, self.v(x), is_causal=True))


def run(rope, train_length=32, steps=1500):
    """The task: write the token that came 3 places before."""
    seed()
    model = Model(rope)
    opt = torch.optim.Adam(model.parameters(), 3e-3)
    for _ in range(steps):
        x = torch.randint(0, VOCAB, (64, train_length))
        loss = nn.functional.cross_entropy(model(x)[:, BACK:].flatten(0, 1), x[:, :-BACK].flatten())
        opt.zero_grad(); loss.backward(); opt.step()
    out = {}
    for n in (32, 64, 128):
        x = torch.randint(0, VOCAB, (200, n))
        out[n] = (model(x)[:, BACK:].argmax(-1) == x[:, :-BACK]).float().mean().item()
    return out


def main():
    seed()
    q, k = torch.randn(DIM), torch.randn(DIM)
    dot = lambda m, n: (rotate(q[None], torch.tensor([m])) @ rotate(k[None], torch.tensor([n])).T).item()
    print(f"distance 5: positions (7, 2) {dot(7, 2):.4f}, positions (107, 102) {dot(107, 102):.4f}")
    out = {"check": abs(dot(7, 2) - dot(107, 102)), "RoPE": run(True), "learned positions": run(False)}
    for name in ("RoPE", "learned positions"):
        print(f"{name:18}" + "   ".join(f"length {n}: {a:.2f}" for n, a in out[name].items()))
    return out


if __name__ == "__main__":
    main()
