#!/usr/bin/env python3
"""Equivalence checks on the real SmolVLA for B6 (mixed-layer KV) and B7 (correlated inpainting).

  1. B6 identity init: patched training loss and sampled chunk equal stock SmolVLA (same noise/time).
  2. B6 is live: a non-identity mix changes the sampled chunk.
  3. B7: with the constraint enforced to the last step, the first `keep` actions equal the previous plan.

Run: CUDA_VISIBLE_DEVICES="" envs/lerobot/.venv/bin/python experiments/lerobot/check_kv_inpaint.py
"""
import importlib.util
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("variants", HERE / "variants.py")
V = importlib.util.module_from_spec(spec); spec.loader.exec_module(V)
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # noqa: E402

torch.manual_seed(0)
B = 2


def inputs(cfg):
    g = torch.Generator().manual_seed(1)
    images = [torch.rand(B, 3, 512, 512, generator=g) * 2 - 1]
    img_masks = [torch.ones(B, dtype=torch.bool)]
    lang = torch.randint(0, 1000, (B, 12), generator=g); lmask = torch.ones(B, 12, dtype=torch.bool)
    state = torch.randn(B, cfg.max_state_dim, generator=g)
    actions = torch.randn(B, cfg.chunk_size, cfg.max_action_dim, generator=g)
    noise = torch.randn(actions.shape, generator=g); time = torch.tensor([0.3, 0.8])
    return images, img_masks, lang, lmask, state, actions, noise, time


ok = True
with torch.no_grad():
    stock = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base").eval().float()
    images, img_masks, lang, lmask, state, actions, noise, time = inputs(stock.config)
    ref_loss = stock.model.forward(images, img_masks, lang, lmask, state, actions, noise=noise, time=time)
    ref_act = stock.model.sample_actions(images, img_masks, lang, lmask, state, noise=noise)
    del stock

    V.patch_kv_mix()
    pol = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base").eval().float()
    m = pol.model
    assert hasattr(m.vlm_with_expert, "kv_mix")
    loss = m.forward(images, img_masks, lang, lmask, state, actions, noise=noise, time=time)
    act = m.sample_actions(images, img_masks, lang, lmask, state, noise=noise)
    e1, e2 = (ref_loss - loss).abs().max().item(), (ref_act - act).abs().max().item()
    print(f"[1] B6 identity: max|Δloss|={e1:.2e}  max|Δactions|={e2:.2e}")
    ok &= e1 < 1e-3 and e2 < 1e-3

    mix = m.vlm_with_expert.kv_mix
    mix.k_coeffs.copy_(0.7 * torch.eye(16) + 0.3 * torch.roll(torch.eye(16), 1, 0))
    e3 = (m.sample_actions(images, img_masks, lang, lmask, state, noise=noise) - ref_act).abs().max().item()
    print(f"[2] B6 non-identity mix changes actions: max|Δ|={e3:.2e}")
    ok &= e3 > 1e-3
    mix.k_coeffs.copy_(torch.eye(16))

    V.patch_inpainting(HERE / "assets/libero_chunk_L.pt", keep=4, threshold=-1.0)  # enforce through t=0
    prev = 0.5 * torch.randn(B, 4, 7)
    out = m.sample_actions(images, img_masks, lang, lmask, state, initial_actions=prev)
    e4 = (out[:, :4, :7] - prev).abs().max().item()
    free = (out[:, 4:, :7] - ref_act[:, 4:, :7]).abs().mean().item()
    print(f"[3] B7 pinned prefix: max|a[:4] - prev|={e4:.2e}  (rest moved by mean {free:.3f})")
    ok &= e4 < 1e-4

print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
