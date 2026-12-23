"""Paper 10. InstructGPT: demonstrations, then a reward model, then PPO with a KL cost."""
import copy
import torch
from torch import nn
from preferences import VOCAB, pairs, sft, true_score
from shared import seed


class RewardModel(nn.Module):
    def __init__(self, h=64):
        super().__init__()
        self.embed, self.rnn, self.out = nn.Embedding(VOCAB, h), nn.GRU(h, h, batch_first=True), nn.Linear(h, 1)

    def forward(self, s):
        return self.out(self.rnn(self.embed(s))[0][:, -1])[:, 0]


def train_reward(better, worse, steps=400):
    seed(1)
    rm = RewardModel()
    opt = torch.optim.Adam(rm.parameters(), 2e-3)
    for _ in range(steps):
        i = torch.randint(0, len(better), (128,))
        loss = -nn.functional.logsigmoid(rm(better[i]) - rm(worse[i])).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return rm


def ppo(start, rm, kl_cost, rounds=200, clip=0.2):
    seed(2)
    policy, reference = copy.deepcopy(start), start
    opt = torch.optim.Adam(policy.parameters(), 1e-3)
    for _ in range(rounds):
        s = policy.write(512)
        with torch.no_grad():
            old = policy.logp(s).sum(1)
            reward = rm(s) - kl_cost * (old - reference.logp(s).sum(1))
            advantage = (reward - reward.mean()) / (reward.std() + 1e-6)
        for _ in range(4):
            ratio = (policy.logp(s).sum(1) - old).exp()
            loss = -torch.min(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return policy


@torch.no_grad()
def report(name, policy, rm, reference):
    s = policy.write(4000)
    kl = (policy.logp(s) - reference.logp(s)).sum(1).mean().item()
    unique = len(torch.unique(s, dim=0)) / len(s)
    row = dict(rm=rm(s).mean().item(), true=true_score(s).mean().item(), kl=kl, unique=unique)
    print(f"{name:18} reward model {row['rm']:6.2f}   true score {row['true']:5.2f}   KL {kl:5.1f}   different {unique:.0%}")
    return row


def main():
    base = sft()
    better, worse = pairs(base)
    rm = train_reward(better, worse)
    out = {"SFT": report("SFT", base, rm, base)}
    for cost in (1.0, 0.2, 0.0):
        out[cost] = report(f"PPO, KL cost {cost}", ppo(base, rm, cost), rm, base)
    return out


if __name__ == "__main__":
    main()
