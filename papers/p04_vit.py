"""Paper 4. Vision Transformer: cut an image into patches and read them as tokens."""
import torch
from torch import nn
from shared import digits, seed


class ViT(nn.Module):
    def __init__(self, patch=2, dim=64, depth=2, positions=True):
        super().__init__()
        self.patch, tokens = patch, (8 // patch) ** 2
        self.embed = nn.Linear(patch * patch, dim)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.randn(1, tokens + 1, dim) * 0.02) if positions else None
        layer = nn.TransformerEncoderLayer(dim, 4, 128, 0.1, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.head = nn.Linear(dim, 10)

    def forward(self, x):
        p = self.patch
        x = x.view(-1, 8, 8).unfold(1, p, p).unfold(2, p, p).flatten(1, 2).flatten(2)
        x = torch.cat([self.cls.expand(len(x), -1, -1), self.embed(x)], 1)
        if self.pos is not None:
            x = x + self.pos
        return self.head(self.encoder(x)[:, 0])


def train(epochs=40, part=1.0, **kw):
    seed()
    x, y, xt, yt = digits()
    n = int(len(x) * part)
    x, y, model = x[:n], y[:n], ViT(**kw)
    opt = torch.optim.AdamW(model.parameters(), 1e-3)
    for _ in range(int(epochs / part)):                  # same number of steps for each run
        for i in torch.randperm(n).split(64):
            loss = nn.functional.cross_entropy(model(x[i]), y[i])
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        return (model(xt).argmax(1) == yt).float().mean().item()


def main():
    out = {"patch 2x2": train(), "patch 4x4": train(patch=4),
           "no positions": train(positions=False), "10% of the data": train(part=0.1)}
    for name, acc in out.items():
        print(f"{name:18} accuracy {acc:.3f}")
    return out


if __name__ == "__main__":
    main()
