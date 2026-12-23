"""Paper 13. DPO: use the same pairs, but no reward model and no reinforcement learning."""
import copy
import torch
from torch import nn
from p10_rlhf import report, train_reward
from preferences import pairs, sft
from shared import seed


def dpo(start, better, worse, beta, steps=600):
    seed(2)
    policy, reference = copy.deepcopy(start), start
    opt = torch.optim.Adam(policy.parameters(), 5e-4)
    with torch.no_grad():
        ref_gap = reference.logp(better).sum(1) - reference.logp(worse).sum(1)
    for _ in range(steps):
        i = torch.randint(0, len(better), (128,))
        gap = policy.logp(better[i]).sum(1) - policy.logp(worse[i]).sum(1)
        loss = -nn.functional.logsigmoid(beta * (gap - ref_gap[i])).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return policy


def main():
    base = sft()
    better, worse = pairs(base)
    rm = train_reward(better, worse)              # used only to compare with paper 10
    out = {"SFT": report("SFT", base, rm, base)}
    for beta in (1.0, 0.3, 0.1):
        out[beta] = report(f"DPO, beta {beta}", dpo(base, better, worse, beta), rm, base)
    return out


if __name__ == "__main__":
    main()
