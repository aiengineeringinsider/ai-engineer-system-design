"""Paper 9. Switch Transformer: send each input to one expert, and keep the load equal."""
import torch
from torch import nn
from shared import count, digits, seed


class SwitchLayer(nn.Module):
    def __init__(self, dim, hidden, experts):
        super().__init__()
        self.router = nn.Linear(dim, experts, bias=False)
        self.experts = nn.ModuleList(
            nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, dim)) for _ in range(experts))

    def forward(self, x):
        p = self.router(x).softmax(-1)
        gate, choice = p.max(-1)
        out = torch.zeros_like(x)
        for e, expert in enumerate(self.experts):
            mine = choice == e
            if mine.any():                               # only the selected expert runs
                out[mine] = expert(x[mine]) * gate[mine, None]    # the gate lets the router learn
        share = nn.functional.one_hot(choice, p.shape[-1]).float().mean(0)
        self.balance = len(self.experts) * (share * p.mean(0)).sum()     # 1.0 when the load is equal
        self.share = share.detach()
        return x + out


class Net(nn.Module):
    def __init__(self, experts=4):
        super().__init__()
        self.inp, self.moe, self.head = nn.Linear(64, 32), SwitchLayer(32, 64, experts), nn.Linear(32, 10)

    def forward(self, x):
        return self.head(self.moe(self.inp(x).relu()))


def train(weight, steps=1500):
    seed(3)
    x, y, xt, yt = digits()
    model = Net()
    opt = torch.optim.Adam(model.parameters(), 2e-3)
    for _ in range(steps):
        i = torch.randint(0, len(x), (128,))
        loss = nn.functional.cross_entropy(model(x[i]), y[i]) + weight * model.moe.balance
        opt.zero_grad(); loss.backward(); opt.step()
    acc = (model(xt).argmax(1) == yt).float().mean().item()
    return acc, model.moe.share, model


def main():
    out = {}
    for name, weight in (("no balance loss", 0.0), ("balance loss", 0.1)):
        acc, share, model = train(weight)
        out[name] = (acc, share.tolist())
        print(f"{name:16} accuracy {acc:.3f}   load of each expert {[f'{s:.0%}' for s in share.tolist()]}")
    every, one = count(model.moe.experts.parameters()), count(model.moe.experts[0].parameters())
    print(f"expert parameters: {every:,} in total, {one:,} used for each input")
    return out


if __name__ == "__main__":
    main()
