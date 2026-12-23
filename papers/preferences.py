"""Shared setup for papers 10 and 13: a small writer, a judge with a hidden rule, and pairs."""
import torch
from torch import nn
from shared import seed

VOCAB, LENGTH = 12, 8


def true_score(s):
    """The hidden taste of the judge: go up, but never jump more than 2."""
    step = s[:, 1:] - s[:, :-1]
    return ((step >= 1) & (step <= 2)).float().sum(1) - 2 * (step > 2).float().sum(1)


class Writer(nn.Module):
    def __init__(self, h=64):
        super().__init__()
        self.embed, self.rnn, self.out = nn.Embedding(VOCAB + 1, h), nn.GRU(h, h, batch_first=True), nn.Linear(h, VOCAB)

    def logits(self, s):
        start = torch.full((len(s), 1), VOCAB)
        return self.out(self.rnn(self.embed(torch.cat([start, s[:, :-1]], 1)))[0])

    def logp(self, s):                             # log-probability of each token
        return self.logits(s).log_softmax(-1).gather(-1, s[..., None])[..., 0]

    @torch.no_grad()
    def write(self, n):
        x, state, out = torch.full((n, 1), VOCAB), None, []
        for _ in range(LENGTH):
            h, state = self.rnn(self.embed(x), state)
            x = torch.distributions.Categorical(logits=self.out(h[:, -1])).sample()[:, None]
            out.append(x)
        return torch.cat(out, 1)


def demonstrations(n):
    """Examples from people: usually up by 1 or 2, with many mistakes."""
    s = [torch.randint(0, 5, (n,))]
    for _ in range(LENGTH - 1):
        good, other = s[-1] + torch.randint(1, 3, (n,)), s[-1] + torch.randint(-3, 2, (n,))
        s.append(torch.where(torch.rand(n) < 0.5, good, other).clamp(0, VOCAB - 1))
    return torch.stack(s, 1)


def sft(steps=600):
    seed()
    model, data = Writer(), demonstrations(4000)
    opt = torch.optim.Adam(model.parameters(), 3e-3)
    for _ in range(steps):
        loss = -model.logp(data[torch.randint(0, len(data), (128,))]).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return model


def pairs(model, n=3000, noise=0.1):
    """The judge compares two answers. Ten percent of the decisions are wrong."""
    a, b = model.write(n), model.write(n)
    a_better = true_score(a) + 0.01 * torch.randn(n) > true_score(b)
    a_better ^= torch.rand(n) < noise
    return torch.where(a_better[:, None], a, b), torch.where(a_better[:, None], b, a)
