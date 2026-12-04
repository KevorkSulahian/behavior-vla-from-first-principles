# %% [markdown]
# # Chapter 08: exercise solutions
#
# Solutions for the practice section of chapter 08 (Transformers from first principles). The layers come from
# `minivla.ch08`, the code built in the chapter. Run from the repository root (`make code-notebooks` rebuilds this
# notebook from `exercise-solutions.py`).

# %%
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from minivla.ch08 import MultiHeadAttention, Transformer

sys.path.insert(0, str(Path("code/ch08").resolve()))
import train_reverse  # noqa: E402  the chapter's standalone script

# %% [markdown]
# ## Progressive: multi-query attention
#
# With `n_kv_heads=1`, all four query heads read one shared key and one shared value projection. Each layer's key and
# value projections shrink from `d x d` to `d x head_dim`.

# %%
def n_params(module):
    return sum(p.numel() for p in module.parameters())


full = Transformer(n_layers=4, d_model=128, n_heads=4, hidden=512)
mqa = Transformer(n_layers=4, d_model=128, n_heads=4, hidden=512, n_kv_heads=1)
print(f"parameters: {n_params(full):,} with 4 key-value heads, {n_params(mqa):,} with 1 "
      f"(saves {n_params(full) - n_params(mqa):,} = 4 layers x 2 projections x 128 x 96)")

# %% [markdown]
# The cache still gives exactly the recomputed answer, and it is four times smaller.

# %%
torch.manual_seed(0)
layer = MultiHeadAttention(d_model=16, n_heads=4, n_kv_heads=1).double()
prefix, suffix = torch.randn(1, 5, 16, dtype=torch.float64), torch.randn(1, 3, 16, dtype=torch.float64)
mask = torch.ones(8, 8, dtype=torch.bool)
mask[:5, 5:] = False
full_out = layer(torch.cat([prefix, suffix], 1), mask=mask)[:, 5:]
_, cache = layer(prefix, mask=mask[:5, :5], return_kv=True)
cached_out = layer(suffix, mask=mask[5:], kv_cache=cache)
print("largest difference, cached vs recomputed:", (cached_out - full_out).abs().max().item())
print("cached keys per layer:", tuple(cache[0].shape), "-> 1 head instead of 4: a 4x smaller cache")

# %% [markdown]
# ## Challenge: length generalisation
#
# Train on 8 digits, test on 12. RoPE needs no table, so it runs on any length. Learned absolute positions need one
# row per position: with a table of 8 rows the model cannot even run on 12 tokens, so we give it 16 rows, of which
# rows 8-15 are never trained.

# %%
class AbsolutePositionModel(nn.Module):
    def __init__(self, vocab, max_len, d_model=64):
        super().__init__()
        self.embed, self.pos = nn.Embedding(vocab, d_model), nn.Embedding(max_len, d_model)
        self.body = Transformer(2, d_model, 4, 4 * d_model, rope=False)
        self.head = nn.Linear(d_model, vocab)

    def forward(self, tokens):
        return self.head(self.body(self.embed(tokens) + self.pos(torch.arange(tokens.shape[1]))))


def train_model(model, steps=600, length=8):
    torch.manual_seed(0)
    opt, g = torch.optim.AdamW(model.parameters(), lr=3e-3), torch.Generator().manual_seed(1)
    for _ in range(steps):
        x, y = train_reverse.reverse_batch(64, length, 10, g)
        loss = F.cross_entropy(model(x).reshape(-1, 10), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


@torch.no_grad()
def per_position_accuracy(model, length):
    x, y = train_reverse.reverse_batch(1000, length, 10, torch.Generator().manual_seed(2))
    return (model(x).argmax(-1) == y).float().mean(0)


rope_model, _ = train_reverse.train(rope=True, steps=600, length=8)
torch.manual_seed(0)
absolute_model = train_model(AbsolutePositionModel(10, max_len=16))
for name, model in (("RoPE", rope_model), ("absolute", absolute_model)):
    at8, at12 = per_position_accuracy(model, 8), per_position_accuracy(model, 12)
    print(f"{name:8s} length 8: {at8.mean():.1%}   length 12: {at12.mean():.1%}   per position at 12: "
          f"{[round(v, 2) for v in at12.tolist()]}")

# %% [markdown]
# Both models reverse eight digits almost perfectly, and both fail on twelve: about 25% with RoPE and 14% with
# absolute positions, against 10% for guessing. Neither learned the rule "output position i copies input position
# T - 1 - i" for any length T; each learned the eight pairings it was trained on. The absolute model has never seen
# rows 8-11 of its position table, so those tokens carry untrained vectors. RoPE has no table and runs on any length,
# but the relative offsets it learned only line up with the right inputs at length 8 (a few positions do better than
# chance at length 12; this run does not say why). Running on a longer sequence and generalising to it are different
# properties: reversing any length needs training on many lengths, or a signal that tells each token how far it is
# from the end.
