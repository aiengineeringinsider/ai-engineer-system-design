"""Paper 11. LLaMA: build its block and compare it with the older GPT-2 block."""
import torch
from torch import nn
from pydoc_data import topics
from shared import count, seed

CONTEXT = 96


def rotate(x):
    half = x.shape[-1] // 2
    angle = torch.arange(x.shape[-2])[:, None] * 10000.0 ** (-torch.arange(half) / half)
    a, b = x[..., :half], x[..., half:]
    return torch.cat([a * angle.cos() - b * angle.sin(), a * angle.sin() + b * angle.cos()], -1)


class RMSNorm(nn.Module):                          # no mean, no bias: only the size
    def __init__(self, dim):
        super().__init__()
        self.g = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return self.g * x / (x.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()


class SwiGLU(nn.Module):                           # one branch opens and closes the other
    def __init__(self, dim):
        super().__init__()
        h = int(8 * dim / 3)
        self.a, self.b, self.c = nn.Linear(dim, h, False), nn.Linear(dim, h, False), nn.Linear(h, dim, False)

    def forward(self, x):
        return self.c(nn.functional.silu(self.a(x)) * self.b(x))


class Block(nn.Module):
    def __init__(self, dim, heads, llama):
        super().__init__()
        self.heads, self.llama = heads, llama
        self.qkv, self.out = nn.Linear(dim, 3 * dim, not llama), nn.Linear(dim, dim, not llama)
        norm = RMSNorm if llama else nn.LayerNorm
        self.n1, self.n2 = norm(dim), norm(dim)
        self.ff = SwiGLU(dim) if llama else nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        if self.llama:
            q, k = rotate(q), rotate(k)
        y = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(y.transpose(1, 2).reshape(b, n, d))
        return x + self.ff(self.n2(x))


class LM(nn.Module):
    def __init__(self, dim, llama, layers=2):
        super().__init__()
        self.embed, self.pos = nn.Embedding(128, dim), None if llama else nn.Embedding(CONTEXT, dim)
        self.blocks = nn.ModuleList(Block(dim, 4, llama) for _ in range(layers))
        self.norm, self.head = RMSNorm(dim) if llama else nn.LayerNorm(dim), nn.Linear(dim, 128, False)

    def forward(self, ids):
        x = self.embed(ids)
        if self.pos is not None:
            x = x + self.pos(torch.arange(ids.shape[1]))
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))


def text():                                        # the help text that comes with Python
    s = "\n".join(topics.topics.values()).encode("ascii", "ignore")
    data = torch.tensor(list(s))
    cut = int(0.9 * len(data))
    return data[:cut], data[cut:]


def loss_on(model, data, n):
    i = torch.randint(0, len(data) - CONTEXT - 1, (n,))
    x = torch.stack([data[j:j + CONTEXT + 1] for j in i])
    return nn.functional.cross_entropy(model(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten())


def train(dim, llama, steps=700, run=0):
    seed(run)
    model, (tr, te) = LM(dim, llama), text()
    opt = torch.optim.AdamW(model.parameters(), 3e-3)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
    for _ in range(steps):
        loss = loss_on(model, tr, 32)
        opt.zero_grad(); loss.backward(); opt.step(); plan.step()
    model.eval(); torch.manual_seed(9)
    with torch.no_grad():
        return loss_on(model, te, 400).item(), count(model.parameters())


def main():
    out = {}
    for name, dim, llama in (("GPT-2 style, 96", 96, False), ("LLaMA style, 96", 96, True),
                             ("LLaMA style, 48", 48, True), ("LLaMA style, 192", 192, True)):
        loss, params = train(dim, llama)
        out[name] = (loss, params)
        print(f"{name:18} test loss {loss:.3f}   parameters {params:,}", flush=True)
    return out


if __name__ == "__main__":
    main()
