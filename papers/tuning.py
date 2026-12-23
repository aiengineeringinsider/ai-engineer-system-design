"""Shared setup for papers 2 and 3: pretrain on digits 0 to 4, then adapt to digits 5 to 9."""
import copy
import torch
from torch import nn
from shared import count, digits, seed


class Net(nn.Module):
    def __init__(self, width=256):
        super().__init__()
        self.l1, self.l2, self.l3 = nn.Linear(64, width), nn.Linear(width, width), nn.Linear(width, width)
        self.head = nn.Linear(width, 5)

    def forward(self, x):
        for layer in (self.l1, self.l2, self.l3):
            x = layer(x).relu()
        return self.head(x)


def fit(model, x, y, steps, lr=2e-3):
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr)
    for _ in range(steps):
        i = torch.randint(0, len(x), (64,))
        loss = nn.functional.cross_entropy(model(x[i]), y[i])
        opt.zero_grad(); loss.backward(); opt.step()
    return model


def accuracy(model, x, y):
    return (model(x).argmax(1) == y).float().mean().item()


def pretrained():
    seed()
    x, y, _, _ = digits(range(5))
    return fit(Net(), x, y, 600)


def adapt(base, change, steps=300):
    """Freeze the base, apply `change`, give it a new head, and train on digits 5 to 9."""
    seed(1)
    x, y, xt, yt = digits(range(5, 10))
    model = copy.deepcopy(base)
    for p in model.parameters():
        p.requires_grad = False
    change(model)
    model.head = nn.Linear(model.head.in_features, 5)
    fit(model, x, y - 5, steps)
    return accuracy(model, xt, yt - 5), count(model.parameters()), model


def unfreeze(model):
    for p in model.parameters():
        p.requires_grad = True
