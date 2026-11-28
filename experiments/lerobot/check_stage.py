#!/usr/bin/env python3
"""Checks on the real SmolVLA for B3 (stage token + stage head + voting tracker).

  1. No leakage: the stage prediction is identical whatever stage is fed in (the stage token sits in its own
     causal block after the state, and the head reads only language-token outputs).
  2. Train/inference consistency: logits from the inference path (prefix stashed during sample_actions) equal
     the training path's for the same inputs.
  3. The stage input matters to the actions, CE starts near ln(5), and gradients reach the stage embedding
     (through the action expert) and the head.

Run: CUDA_VISIBLE_DEVICES="" envs/lerobot/.venv/bin/python experiments/lerobot/check_stage.py
"""
import importlib.util
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("variants", HERE / "variants.py")
V = importlib.util.module_from_spec(spec); spec.loader.exec_module(V)
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # noqa: E402

V.patch_stage(HERE / "assets/libero_task_ids.json")
pol = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base").float()
m = pol.model
B = 2
g = torch.Generator().manual_seed(1)
images = [torch.rand(B, 3, 512, 512, generator=g) * 2 - 1]
img_masks = [torch.ones(B, dtype=torch.bool)]
lang = torch.randint(0, 1000, (B, 48), generator=g); lmask = torch.ones(B, 48, dtype=torch.bool); lmask[1, 30:] = False
state = torch.randn(B, 32, generator=g)
actions = torch.randn(B, 50, 32, generator=g)
noise = torch.randn(actions.shape, generator=g); time = torch.tensor([0.3, 0.8])
task = torch.tensor([3, 17])
ok = True

with torch.no_grad():
    m.eval()
    logits, acts = [], []
    for st in ([0, 0], [4, 2]):
        m._course_stage_in = (task, torch.tensor(st))
        acts.append(m.sample_actions(images, img_masks, lang, lmask, state, noise=noise))
        pout = m.vlm_with_expert._course_prefix_out  # stashed by the prefill inside sample_actions
        s, e, lm = m._course_lang
        mm = lm.to(pout.dtype)[..., None]
        logits.append(m.stage_head(((pout[:, s:e] * mm).sum(1) / mm.sum(1)).float()))
    e1 = (logits[0] - logits[1]).abs().max().item()
    e_act = (acts[0] - acts[1]).abs().max().item()
    print(f"[1] stage prediction vs stage input: max|Δlogits|={e1:.2e} (must be 0); actions moved {e_act:.2e}")
    ok &= e1 < 1e-5 and e_act > 1e-4  # after init the token is small but not zero

    m._course_stage_in = (task, torch.tensor([0, 0]))
    m.forward(images, img_masks, lang, lmask, state, actions, noise=noise, time=time)
    e2 = (m._course_aux_logits - logits[0]).abs().max().item()
    print(f"[2] training-path vs inference-path stage logits: max|Δ|={e2:.2e}")
    ok &= e2 < 1e-4

m.train()
stage = torch.tensor([1, 3])
m._course_stage_in = (task, stage)
flow = m.forward(images, img_masks, lang, lmask, state, actions, noise=noise, time=time)
ce = F.cross_entropy(m._course_aux_logits, stage)
(flow.mean() + 0.1 * ce).backward()
g_emb = m.stage_embed.weight.grad.abs().sum().item(); g_head = m.stage_head.weight.grad.abs().sum().item()
print(f"[3] CE at init {ce.item():.3f} (ln 5 = {math.log(5):.3f}); grad |stage_embed|={g_emb:.3e} |head|={g_head:.3e}")
ok &= abs(ce.item() - math.log(5)) < 1.0 and g_emb > 0 and g_head > 0
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
