"""Paper 6. BERT: predict hidden words with context from both sides."""
import random
import torch
from torch import nn
from shared import seed

# The word that decides the answer can come before OR after the hidden word.
ANIMAL = {"cat": "meows", "dog": "barks", "cow": "moos", "duck": "quacks"}
COLOR = ["red", "blue", "old", "small"]
WORDS = ["[PAD]", "[MASK]", "the", "and", "then", "sleeps"] + list(ANIMAL) + list(ANIMAL.values()) + COLOR
ID = {w: i for i, w in enumerate(WORDS)}


def sentence(rng):
    a = rng.choice(list(ANIMAL))
    return ["the", rng.choice(COLOR), a, ANIMAL[a], "and", "then", "sleeps"]


def batch(rng, n):
    return torch.tensor([[ID[w] for w in sentence(rng)] for _ in range(n)])


class Encoder(nn.Module):
    def __init__(self, both_sides, dim=48):
        super().__init__()
        self.embed, self.pos, self.both = nn.Embedding(len(WORDS), dim), nn.Embedding(7, dim), both_sides
        layer = nn.TransformerEncoderLayer(dim, 4, 96, 0.0, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.head = nn.Linear(dim, len(WORDS))

    def forward(self, ids):
        n = ids.shape[1]
        mask = None if self.both else torch.triu(torch.ones(n, n, dtype=torch.bool), 1)
        return self.head(self.encoder(self.embed(ids) + self.pos(torch.arange(n)), mask=mask))


def train(both_sides, steps=500):
    seed()
    rng, model = random.Random(0), Encoder(both_sides)
    opt = torch.optim.Adam(model.parameters(), 2e-3)
    for _ in range(steps):
        x = batch(rng, 64)
        hide = torch.rand(x.shape) < 0.15                       # hide 15 percent of the words
        # The loss counts only the hidden words. BERT also keeps or swaps some of them.
        loss = nn.functional.cross_entropy(model(x.masked_fill(hide, ID["[MASK]"]))[hide], x[hide])
        opt.zero_grad(); loss.backward(); opt.step()
    x, result = batch(random.Random(1), 1000), {}
    for name, place in (("animal", 2), ("sound", 3)):
        hidden = x.clone(); hidden[:, place] = ID["[MASK]"]
        result[name] = (model(hidden)[:, place].argmax(-1) == x[:, place]).float().mean().item()
    return result


def main():
    out = {"both sides": train(True), "left side only": train(False)}
    for name, r in out.items():
        print(f"{name:15} hidden animal {r['animal']:.2f}   hidden sound {r['sound']:.2f}")
    return out


if __name__ == "__main__":
    main()
