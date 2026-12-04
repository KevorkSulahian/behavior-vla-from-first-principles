"""Tests for the transformer built in chapter 08 (minivla.ch08) and the chapter's standalone script."""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from minivla.ch08 import MultiHeadAttention, Transformer, apply_rope, scaled_dot_product_attention

sys.path.insert(0, str(Path(__file__).parent))
import train_reverse  # noqa: E402


def test_attention_matches_torch():
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 3, 5, 8, dtype=torch.float64) for _ in range(3))
    mask = torch.ones(5, 5, dtype=torch.bool).tril()
    ours, w = scaled_dot_product_attention(q, k, v, mask)
    assert torch.allclose(ours, F.scaled_dot_product_attention(q, k, v, attn_mask=mask))
    assert torch.allclose(w.sum(-1), torch.ones(2, 3, 5, dtype=torch.float64))
    assert (w[..., 0, 1:] == 0).all()  # the first token sees only itself


def test_rope_depends_only_on_offset():
    torch.manual_seed(1)
    q, k = torch.randn(1, 32, dtype=torch.float64), torch.randn(1, 32, dtype=torch.float64)
    score = lambda m, n: (apply_rope(q, torch.tensor([m])) @ apply_rope(k, torch.tensor([n])).T).item()  # noqa: E731
    assert np.isclose(score(3, 1), score(103, 101)) and not np.isclose(score(3, 1), score(3, 2))
    assert torch.allclose(apply_rope(q, torch.tensor([0])), q)  # position 0 is the identity rotation


def test_kv_cache_matches_recomputation_with_grouped_heads():
    torch.manual_seed(2)
    layer = MultiHeadAttention(d_model=16, n_heads=4, n_kv_heads=2).double()
    prefix, suffix = torch.randn(1, 5, 16, dtype=torch.float64), torch.randn(1, 3, 16, dtype=torch.float64)
    mask = torch.ones(8, 8, dtype=torch.bool)
    mask[:5, 5:] = False  # the prefix cannot see the suffix, so its keys and values do not depend on it
    full = layer(torch.cat([prefix, suffix], 1), mask=mask)[:, 5:]
    _, cache = layer(prefix, mask=mask[:5, :5], return_kv=True)
    assert cache[0].shape == (1, 2, 5, 4)  # two key-value heads, not four
    cached = layer(suffix, mask=mask[5:], kv_cache=cache)
    assert torch.allclose(cached, full)


def test_stack_shapes_and_parameter_split():
    stack = Transformer(n_layers=4, d_model=128, n_heads=4, hidden=512)
    assert stack(torch.randn(2, 7, 128)).shape == (2, 7, 128)
    attn = sum(p.numel() for b in stack.blocks for p in b.attn.parameters())
    ffn = sum(p.numel() for b in stack.blocks for p in b.ffn.parameters())
    assert attn == 4 * 4 * 128 * 128 and ffn == 4 * 3 * 128 * 512


def test_reverse_needs_positions():
    with_rope, _ = train_reverse.train(rope=True, steps=300)
    without, _ = train_reverse.train(rope=False, steps=300)
    assert train_reverse.accuracy(with_rope) > 0.9
    assert train_reverse.accuracy(without) < 0.4  # bound: the most common of the other seven digits, about 32%
