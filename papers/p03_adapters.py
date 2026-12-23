"""Paper 3. Adapters: put small bottleneck modules after frozen layers."""
import torch
from torch import nn
from shared import digits
from tuning import accuracy, adapt, pretrained, unfreeze


class Adapter(nn.Module):
    def __init__(self, layer, size):
        super().__init__()
        self.layer = layer
        self.down, self.up = nn.Linear(layer.out_features, size), nn.Linear(size, layer.out_features)
        nn.init.normal_(self.up.weight, std=1e-3)       # almost the identity at the start
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        h = self.layer(x)
        return h + self.up(self.down(h).relu())


def add_adapters(size):
    def change(model):
        for name in ("l1", "l2", "l3"):
            setattr(model, name, Adapter(getattr(model, name), size))
    return change


def main():
    base, out = pretrained(), {}
    for name, change in [("new head only", lambda m: None), ("adapter size 4", add_adapters(4)),
                         ("adapter size 16", add_adapters(16)), ("full fine-tuning", unfreeze)]:
        acc, params, model = adapt(base, change)
        out[name] = (acc, params)
        # Put the old head back: does the shared base still know digits 0 to 4?
        if name.startswith(("adapter", "full")):
            if name.startswith("adapter"):
                for layer in ("l1", "l2", "l3"):
                    setattr(model, layer, getattr(model, layer).layer)
            model.head = base.head
            _, _, x, y = digits(range(5))
            out[name] += (accuracy(model, x, y),)
        old = f"   old task {out[name][2]:.3f}" if len(out[name]) > 2 else ""
        print(f"{name:18} new task {acc:.3f}   trainable parameters {params:,}{old}")
    return out


if __name__ == "__main__":
    main()
