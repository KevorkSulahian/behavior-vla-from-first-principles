"""Tests for chapter 18 (minivla.ch18): the KV mixer and MiniVLAKVMix. None needs the LIBERO data."""
import torch

from minivla.ch09 import MiniVLA, MiniVLAConfig
from minivla.ch18 import KVMix, MiniVLAKVMix


def test_mixer_identity_and_axis_order():
    mix = KVMix(3, 2, 4)
    cache = [(torch.full((1, 2, 5, 4), float(s)), torch.full((1, 2, 5, 4), 10.0 * s)) for s in range(3)]
    out = mix(cache)
    assert all(torch.equal(o[0], c[0]) and torch.equal(o[1], c[1]) for o, c in zip(out, cache, strict=True))
    with torch.no_grad():
        mix.k_coeffs[0] = torch.tensor([0.0, 0.0, 1.0])             # destination 0 reads source 2
    out = mix(cache)
    assert out[0][0].eq(2.0).all() and out[2][0].eq(2.0).all() and out[1][0].eq(1.0).all()


def test_minivla_with_mixer_matches_plain_at_init_and_trains():
    cfg = MiniVLAConfig(vocab=10, horizon=4, n_layers=2)
    torch.manual_seed(0)
    plain, mixed = MiniVLA(cfg).eval(), MiniVLAKVMix(cfg).eval()
    mixed.load_state_dict(plain.state_dict(), strict=False)
    images = torch.randint(0, 256, (2, 2, 64, 64, 3), dtype=torch.uint8)
    ids, mask = torch.randint(1, 10, (2, 16)), torch.ones(2, 16, dtype=torch.bool)
    prefix, pmask = plain.embed_prefix(images, ids, mask, torch.randn(2, 8))
    x, t = torch.randn(2, 4, 7), torch.rand(2)
    assert torch.allclose(mixed(prefix, pmask, x, t), plain(prefix, pmask, x, t), atol=1e-6)
    # a fresh MiniVLA's AdaRMS gates are zero (chapter 09), so its action stream ignores the cache and no gradient
    # reaches the mixer; open the gates as training would before checking that the mixer can learn
    for block in mixed.blocks:
        torch.nn.init.normal_(block.act.attn_norm.modulation.weight, std=0.1)
    mixed(prefix, pmask, x, t).square().sum().backward()
    assert mixed.kv_mix.k_coeffs.grad.abs().sum() > 0 and mixed.kv_mix.v_bias.grad.abs().sum() > 0
