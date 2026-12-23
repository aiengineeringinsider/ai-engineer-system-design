"""Paper 14. VAE: compress digits to a few random numbers, then draw new digits."""
import torch
from torch import nn
from shared import digits, seed


class VAE(nn.Module):
    def __init__(self, latent=2):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 2 * latent))
        self.dec = nn.Sequential(nn.Linear(latent, 128), nn.ReLU(), nn.Linear(128, 64))

    def forward(self, x):
        mean, logvar = self.enc(x).chunk(2, -1)
        z = mean + (0.5 * logvar).exp() * torch.randn_like(mean)      # the random part is outside
        return self.dec(z), mean, logvar


def losses(model, x, kl_weight=1.0):
    y, mean, logvar = model(x)
    rebuild = nn.functional.binary_cross_entropy_with_logits(y, x, reduction="none").sum(1)
    kl = 0.5 * (mean ** 2 + logvar.exp() - 1 - logvar).sum(1)         # distance to N(0, 1)
    return (rebuild + kl_weight * kl).mean(), rebuild.mean(), kl.mean()


def train(latent, kl_weight=1.0, steps=4000):
    seed()
    x, _, xt, _ = digits()
    model = VAE(latent)
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    for _ in range(steps):
        loss = losses(model, x[torch.randint(0, len(x), (128,))], kl_weight)[0]
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return model, [v.item() for v in losses(model, xt)]


def main():
    out = {}
    for latent in (2, 8):
        model, (loss, rebuild, kl) = train(latent)
        out[latent] = (loss, rebuild, kl, model)
        print(f"{latent} latent numbers: negative ELBO {loss:.1f} = rebuild {rebuild:.1f} + KL {kl:.1f}")
    # Check the KL formula with random samples.
    m, s = torch.tensor(0.7), torch.tensor(0.5)
    z, N = m + s * torch.randn(1_000_000), torch.distributions.Normal
    sampled = (N(m, s).log_prob(z) - N(0.0, 1.0).log_prob(z)).mean().item()
    formula = 0.5 * (m ** 2 + s ** 2 - 1 - (s ** 2).log()).item()
    print(f"KL from the formula {formula:.3f}, from samples {sampled:.3f}")
    out["kl"] = (formula, sampled)
    return out


if __name__ == "__main__":
    main()
