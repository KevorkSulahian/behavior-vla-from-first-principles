import numpy as np
import torch

from behavior_course.attention.core import (
    KVMix,
    MultiHeadAttention,
    attention_np,
    can_attend,
    causal_mask,
    make_attn_mask,
    pibehavior_full_mask,
    pibehavior_layout,
)


def test_hand_attention_three_tokens():
    Q = np.array([[1.0, 0], [0, 1], [1, 1]]); K = Q.copy(); V = np.array([[1.0, 0], [0, 1], [1, 1]])
    out, w = attention_np(Q, K, V, causal_mask(3))
    assert np.allclose(w[0], [1, 0, 0])  # first token sees only itself
    assert np.allclose(w.sum(1), 1) and np.allclose(np.triu(w, 1), 0)


def test_ar_mask_extremes():
    im = np.ones((1, 4), bool)
    assert make_attn_mask(im, np.zeros(4, bool))[0].all()
    assert np.array_equal(make_attn_mask(im, np.ones(4, bool))[0], causal_mask(4))


def test_pibehavior_isolation_rules():
    g, ar, p = pibehavior_layout()
    m = pibehavior_full_mask(g, ar, p)
    yes = [("stage", "image"), ("stage", "task_base"), ("state", "stage"), ("stage", "state"),
           ("fast", "state"), ("action", "image"), ("action", "stage"), ("action", "state"), ("task_base", "image")]
    no = [("image", "stage"), ("task_base", "stage"), ("image", "state"), ("task_base", "state"),
          ("action", "fast"), ("image", "action"), ("stage", "action"), ("stage", "fast")]
    for s, d in yes:
        assert can_attend(g, m, s, d), (s, d)
    for s, d in no:
        assert not can_attend(g, m, s, d), (s, d)


def test_fast_is_causal_within_itself():
    g, ar, p = pibehavior_layout()
    m = pibehavior_full_mask(g, ar, p)
    f = [i for i, x in enumerate(g) if x == "fast"]
    assert np.array_equal(m[np.ix_(f, f)], causal_mask(len(f)))


def test_kv_cache_equivalence():
    torch.manual_seed(0)
    mha = MultiHeadAttention(16, 4)
    x = torch.randn(1, 6, 16)
    full = mha(x, torch.tril(torch.ones(6, 6, dtype=torch.bool))[None])
    _, kv = mha(x[:, :5], torch.tril(torch.ones(5, 5, dtype=torch.bool))[None], return_kv=True)
    last = mha(x[:, 5:], kv_cache=kv)
    assert torch.allclose(full[:, 5], last[:, 0], atol=1e-5)


def test_kvmix_identity_is_noop():
    k, v = torch.randn(3, 2, 5, 1, 8), torch.randn(3, 2, 5, 1, 8)
    k2, v2 = KVMix(3, 1, 8)(k, v)
    assert torch.equal(k2, k) and torch.equal(v2, v)


def test_kvmix_mixes_layers():
    m = KVMix(3, 1, 4)
    with torch.no_grad():
        m.k_coeffs.copy_(torch.tensor([[0.0, 0, 1], [0, 1, 0], [1, 0, 0]]))
    k = torch.arange(3.0)[:, None, None, None, None].expand(3, 1, 1, 1, 4)
    k2, _ = m(k, k)
    assert torch.equal(k2[:, 0, 0, 0, 0], torch.tensor([2.0, 1.0, 0.0]))
