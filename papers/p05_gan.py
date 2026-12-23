"""Paper 5. GAN: a generator and a discriminator compete on a ring of 8 clusters."""
import torch
from torch import nn
from shared import ring, ring_report, seed

bce = nn.functional.binary_cross_entropy_with_logits


def mlp(i, o, h=128):
    return nn.Sequential(nn.Linear(i, h), nn.LeakyReLU(0.2), nn.Linear(h, h), nn.LeakyReLU(0.2), nn.Linear(h, o))


def train(run, steps=6000, noise=8):
    seed(run)
    G, D = mlp(noise, 2), mlp(2, 1)
    g_opt = torch.optim.Adam(G.parameters(), 5e-4, (0.5, 0.9))
    d_opt = torch.optim.Adam(D.parameters(), 5e-4, (0.5, 0.9))
    for _ in range(steps):
        real, fake = ring(256), G(torch.randn(256, noise))
        # 1. D learns to give 1 to real points and 0 to generated points.
        d_loss = bce(D(real), torch.ones(256, 1)) + bce(D(fake.detach()), torch.zeros(256, 1))
        d_opt.zero_grad(); d_loss.backward(); d_opt.step()
        # 2. G learns to make D answer 1.
        g_loss = bce(D(fake), torch.ones(256, 1))
        g_opt.zero_grad(); g_loss.backward(); g_opt.step()
    with torch.no_grad():
        return G(torch.randn(2000, noise))


def main(runs=3):
    out = []
    for run in range(runs):
        points = train(run)
        modes, good = ring_report(points)
        out.append((modes, good, points))
        print(f"run {run}: {modes} of 8 clusters, {good:.0%} of the points are near a cluster")
    return out


if __name__ == "__main__":
    main()
