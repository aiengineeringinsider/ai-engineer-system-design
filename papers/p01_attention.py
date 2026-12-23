"""Paper 1. Attention Is All You Need: build attention and teach it to reverse a sequence."""
import math
import torch
from torch import nn
from shared import seed

VOCAB, LENGTH, DIM = 20, 10, 64


def attention(q, k, v, mask=None):
    scores = q @ k.transpose(-2, -1) / math.sqrt(k.shape[-1])
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    weights = scores.softmax(-1)
    return weights @ v, weights


class MultiHead(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv, self.out = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)

    def forward(self, x, mask=None):
        b, n, d = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        y, self.weights = attention(q, k, v, mask)
        return self.out(y.transpose(1, 2).reshape(b, n, d))


class Reverser(nn.Module):
    def __init__(self, positions=True):
        super().__init__()
        self.embed, self.positions = nn.Embedding(VOCAB, DIM), positions
        pos = torch.arange(LENGTH)[:, None]
        freq = torch.exp(-math.log(10000.0) * torch.arange(0, DIM, 2) / DIM)
        self.register_buffer("pe", torch.stack([(pos * freq).sin(), (pos * freq).cos()], -1).flatten(1))
        self.attn, self.n1, self.n2 = MultiHead(DIM, 1), nn.LayerNorm(DIM), nn.LayerNorm(DIM)
        self.ff = nn.Sequential(nn.Linear(DIM, 128), nn.ReLU(), nn.Linear(128, DIM))
        self.head = nn.Linear(DIM, VOCAB)

    def forward(self, ids):
        x = self.embed(ids) + (self.pe if self.positions else 0)
        x = self.n1(x + self.attn(x))
        return self.head(self.n2(x + self.ff(x)))


def train(positions, steps=600):
    seed()
    model = Reverser(positions)
    opt = torch.optim.Adam(model.parameters(), 2e-3)
    for _ in range(steps):
        x = torch.randint(0, VOCAB, (128, LENGTH))
        loss = nn.functional.cross_entropy(model(x).flatten(0, 1), x.flip(1).flatten())
        opt.zero_grad(); loss.backward(); opt.step()
    x = torch.randint(0, VOCAB, (1000, LENGTH))
    accuracy = (model(x).argmax(-1) == x.flip(1)).float().mean().item()
    return accuracy, model.attn.weights.mean((0, 1)).detach()


def main():
    acc, weights = train(True)
    acc_no, _ = train(False)
    on_target = weights.flip(1).diagonal().mean().item()
    print(f"accuracy with positions    {acc:.3f}")
    print(f"accuracy without positions {acc_no:.3f}")
    print(f"attention on the mirrored position {on_target:.2f}")
    return dict(acc=acc, acc_no=acc_no, on_target=on_target, weights=weights)


if __name__ == "__main__":
    main()
