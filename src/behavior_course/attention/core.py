"""Modules 08/09/15/18 — attention from first principles, the openpi block mask, the PiBehavior
token layout, and the mixed-layer KV transform.

Educational PyTorch/NumPy. Production counterparts (VERIFIED_CODE):
  * openpi/src/openpi/models/pi0.py::make_attn_mask          (mask semantics)
  * src/b1k/models/pi_behavior.py::embed_prefix/embed_suffix (ar_mask layout, C-MASK-001)
  * src/b1k/models/pi_behavior.py::KVCacheTransform          (C-KV-001)
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

# ---------------------------------------------------------------- attention by hand (Module 08)


def softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - np.max(x, axis=axis, keepdims=True)  # stability: softmax is shift-invariant
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def attention_np(Q, K, V, mask=None):
    """softmax(Q K^T / sqrt(d) + mask) V. mask: bool [Tq, Tk], True = may attend."""
    d = Q.shape[-1]
    scores = Q @ K.T / math.sqrt(d)
    if mask is not None:
        scores = np.where(mask, scores, -np.inf)
    w = softmax_np(scores)
    return w @ V, w


def causal_mask(T: int) -> np.ndarray:
    return np.tril(np.ones((T, T), dtype=bool))


def make_attn_mask(input_mask: np.ndarray, ar_mask: np.ndarray) -> np.ndarray:
    """NumPy port of openpi pi0.make_attn_mask (big_vision prefix-LM convention).

    ar_mask[i] = True starts a new block: tokens attend to every token whose cumulative
    ar count is <= theirs. All-False -> fully bidirectional; all-True -> causal.
    input_mask [B, N] marks real (non-padding) tokens.
    """
    input_mask = np.asarray(input_mask, bool)
    ar_mask = np.broadcast_to(np.asarray(ar_mask, bool), input_mask.shape)
    cumsum = np.cumsum(ar_mask, axis=1)
    attn = cumsum[:, None, :] <= cumsum[:, :, None]
    valid = input_mask[:, None, :] & input_mask[:, :, None]
    return attn & valid


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.h, self.dh = n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x, mask=None, kv_cache=None, return_kv=False):
        B, T, _ = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.dh).unbind(2)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))  # [B, h, T, dh]
        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)
        att = q @ k.transpose(-1, -2) / math.sqrt(self.dh)
        if mask is not None:
            att = att.masked_fill(~mask[:, None], float("-inf"))
        y = (att.softmax(-1) @ v).transpose(1, 2).reshape(B, T, -1)
        y = self.out(y)
        return (y, (k, v)) if return_kv else y


class Block(nn.Module):
    """Pre-norm transformer block: x + MHA(LN(x)); x + MLP(LN(x))."""

    def __init__(self, d, h):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = MultiHeadAttention(d, h)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, mask=None):
        x = x + self.attn(self.ln1(x), mask)
        return x + self.mlp(self.ln2(x))


class TinyTransformer(nn.Module):
    def __init__(self, vocab, d=32, h=4, layers=2, max_len=64):
        super().__init__()
        self.emb, self.pos = nn.Embedding(vocab, d), nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList(Block(d, h) for _ in range(layers))
        self.head = nn.Linear(d, vocab)

    def forward(self, tok, mask=None):
        x = self.emb(tok) + self.pos(torch.arange(tok.shape[1]))
        for b in self.blocks:
            x = b(x, mask)
        return self.head(x)


# ---------------------------------------------------------------- PiBehavior token layout (Module 15)

GROUPS = ("image", "task_base", "stage", "state", "fast", "action")


def pibehavior_layout(n_img=3, n_state=4, n_fast=4, n_action=4, with_fast=True):
    """Token groups and ar_mask exactly as built by embed_prefix/embed_suffix (sizes shrunk).

    Production sizes: 3x256 image tokens, 1 base task + 4 stage tokens, 32 state tokens
    (32-dim padded state, one token per dim), up to 200 FAST tokens, 30 action tokens.
    """
    groups, ar = [], []
    groups += ["image"] * n_img; ar += [False] * n_img
    groups += ["task_base"]; ar += [False]
    groups += ["stage"] * 4; ar += [True, False, False, False]
    groups += ["state"] * n_state; ar += [False] * n_state
    if with_fast:
        groups += ["fast"] * n_fast; ar += [True] * n_fast
    prefix_len = len(groups)
    groups += ["action"] * n_action; ar += [True] + [False] * (n_action - 1)
    return groups, np.array(ar), prefix_len


def pibehavior_full_mask(groups, ar, prefix_len, drop_fast_for_actions=True):
    """Prefix mask from make_attn_mask; suffix (action) rows attend to all prefix tokens except FAST
    (FAST KV entries are cut from the cache) plus suffix block — as in compute_detailed_loss."""
    N = len(groups)
    m = make_attn_mask(np.ones((1, N), bool), ar)[0]
    if drop_fast_for_actions:
        for i in range(prefix_len, N):
            for j in range(prefix_len):
                m[i, j] = groups[j] != "fast"
    return m


def can_attend(groups, mask, src: str, dst: str) -> bool:
    """True if ANY token of group `src` can attend to ANY token of group `dst`."""
    ii = [i for i, g in enumerate(groups) if g == src]
    jj = [j for j, g in enumerate(groups) if g == dst]
    return bool(mask[np.ix_(ii, jj)].any())


# ---------------------------------------------------------------- mixed-layer KV transform (Module 18)


class KVMix(nn.Module):
    """PyTorch twin of KVCacheTransform: K'_d = sum_s Wk[d,s] K_s + bk[d] (same for V, separate W).

    cache: [L, B, T, H, Dh]. Identity init + zero bias => exact no-op (test).
    """

    def __init__(self, n_layers: int, n_kv_heads: int, head_dim: int):
        super().__init__()
        self.k_coeffs = nn.Parameter(torch.eye(n_layers))
        self.v_coeffs = nn.Parameter(torch.eye(n_layers))
        self.k_bias = nn.Parameter(torch.zeros(n_layers, n_kv_heads, head_dim))
        self.v_bias = nn.Parameter(torch.zeros(n_layers, n_kv_heads, head_dim))

    def forward(self, k, v):
        k2 = torch.einsum("ds,sbtkh->dbtkh", self.k_coeffs, k) + self.k_bias[:, None, None]
        v2 = torch.einsum("ds,sbtkh->dbtkh", self.v_coeffs, v) + self.v_bias[:, None, None]
        return k2.to(k.dtype), v2.to(v.dtype)
