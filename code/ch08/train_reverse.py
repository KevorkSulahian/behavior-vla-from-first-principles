"""Chapter 08 as one script: train the MiniVLA transformer to reverse a sequence of digits, with and without positions.

The model is `minivla.ch08.Transformer`, the stack built in the chapter (attention, rotary position embeddings,
RMSNorm, gated feed-forward, pre-norm blocks). Reversing a sequence needs to know where each token is, so the run
without position information cannot learn it: each output knows its own token but not which input sits opposite,
so the best it can do is guess the most common of the other digits (about 32% for 8 digits).

  python3 code/ch08/train_reverse.py                     # both models, 600 steps each, CPU, a few seconds
  python3 code/ch08/train_reverse.py --steps 2000 --length 12
"""
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F

from minivla.ch08 import Transformer


class SequenceModel(nn.Module):
    """Token embedding, the chapter's transformer (no mask: every token sees every token), and a linear read-out."""

    def __init__(self, vocab, d_model=64, n_layers=2, n_heads=4, rope=True):
        super().__init__()
        self.embed = nn.Embedding(vocab, d_model)
        self.body = Transformer(n_layers, d_model, n_heads, hidden=4 * d_model, rope=rope)
        self.head = nn.Linear(d_model, vocab)

    def forward(self, tokens):
        return self.head(self.body(self.embed(tokens)))


def reverse_batch(n, length, vocab, generator=None):
    x = torch.randint(0, vocab, (n, length), generator=generator)
    return x, x.flip(1)


def train(rope, steps=600, length=8, vocab=10, batch=64, lr=3e-3, seed=0):
    """Train one model; returns it with its per-step losses."""
    torch.manual_seed(seed)
    model = SequenceModel(vocab, rope=rope)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    g, losses = torch.Generator().manual_seed(seed + 1), []
    for _ in range(steps):
        x, y = reverse_batch(batch, length, vocab, g)
        loss = F.cross_entropy(model(x).reshape(-1, vocab), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return model, losses


@torch.no_grad()
def accuracy(model, length=8, vocab=10, n=1000, seed=2):
    x, y = reverse_batch(n, length, vocab, torch.Generator().manual_seed(seed))
    return (model(x).argmax(-1) == y).float().mean().item()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--length", type=int, default=8)
    a = ap.parse_args()
    for name, rope in (("with RoPE", True), ("no positions", False)):
        model, losses = train(rope, a.steps, a.length)
        print(f"{name:13s} final loss {sum(losses[-20:]) / 20:.3f}   accuracy on new sequences "
              f"{accuracy(model, a.length):.1%}")


if __name__ == "__main__":
    main()
