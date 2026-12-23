"""Paper 2. LoRA: adapt a frozen network with two small matrices, then merge them."""
import torch
from torch import nn
from shared import digits
from tuning import adapt, pretrained, unfreeze


class LoRALinear(nn.Module):
    def __init__(self, base, rank=4, alpha=8):
        super().__init__()
        self.base, self.scale = base, alpha / rank
        self.A = nn.Parameter(torch.randn(rank, base.in_features) / rank ** 0.5)
        self.B = nn.Parameter(torch.zeros(base.out_features, rank))    # the change starts at zero

    def forward(self, x):
        return self.base(x) + self.scale * (x @ self.A.T @ self.B.T)

    def merge(self):
        with torch.no_grad():
            self.base.weight += self.scale * self.B @ self.A
        return self.base


def add_lora(rank):
    def change(model):
        for name in ("l1", "l2", "l3"):
            setattr(model, name, LoRALinear(getattr(model, name), rank))
    return change


def main():
    base, out = pretrained(), {}
    for name, change in [("new head only", lambda m: None), ("LoRA rank 2", add_lora(2)),
                         ("LoRA rank 8", add_lora(8)), ("full fine-tuning", unfreeze)]:
        acc, params, model = adapt(base, change)
        out[name] = (acc, params)
        print(f"{name:18} accuracy {acc:.3f}   trainable parameters {params:,}")
        if name == "LoRA rank 8":
            x = digits()[2]
            before = model(x)
            for layer in ("l1", "l2", "l3"):
                setattr(model, layer, getattr(model, layer).merge())
            out["merge_error"] = (model(x) - before).abs().max().item()
    print(f"largest change after the merge: {out['merge_error']:.1e}")
    return out


if __name__ == "__main__":
    main()
