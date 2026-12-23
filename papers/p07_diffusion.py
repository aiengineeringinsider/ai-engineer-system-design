"""Paper 7. DDPM: add noise in small steps, and learn to remove it."""
import torch
from torch import nn
from shared import ring, ring_report, seed

T = 100
beta = torch.linspace(1e-3, 0.12, T)
alpha = 1 - beta
abar = alpha.cumprod(0)


class Denoiser(nn.Module):
    def __init__(self, h=128):
        super().__init__()
        self.time = nn.Embedding(T, 32)
        self.net = nn.Sequential(nn.Linear(34, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h),
                                 nn.SiLU(), nn.Linear(h, 2))

    def forward(self, x, t):
        return self.net(torch.cat([x, self.time(t)], 1))


def add_noise(x0, t, noise):                       # one jump from the data to step t
    a = abar[t][:, None]
    return a.sqrt() * x0 + (1 - a).sqrt() * noise


def train(steps=6000):
    seed()
    model = Denoiser()
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        x0, t, noise = ring(512), torch.randint(0, T, (512,)), torch.randn(512, 2)
        loss = ((model(add_noise(x0, t, noise), t) - noise) ** 2).mean()     # predict the noise
        opt.zero_grad(); loss.backward(); opt.step(); plan.step()
    return model


@torch.no_grad()
def sample(model, n=2000, keep=()):
    x, saved = torch.randn(n, 2), {}
    for t in reversed(range(T)):
        if t + 1 in keep:
            saved[t + 1] = x.clone()
        noise = model(x, torch.full((n,), t))
        x = (x - beta[t] / (1 - abar[t]).sqrt() * noise) / alpha[t].sqrt()
        if t > 0:
            x = x + beta[t].sqrt() * torch.randn_like(x)
    saved[0] = x
    return saved


def main():
    saved = sample(train(), keep=(100, 50, 20))
    modes, good = ring_report(saved[0])
    print(f"noise left at the last step: {(1 - abar[-1]).item():.4f} of the variance")
    print(f"{modes} of 8 clusters, {good:.0%} of the points are near a cluster")
    return dict(modes=modes, good=good, saved=saved)


if __name__ == "__main__":
    main()
