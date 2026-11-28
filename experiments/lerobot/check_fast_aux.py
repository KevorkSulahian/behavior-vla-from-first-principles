#!/usr/bin/env python3
"""Checks on the real SmolVLA for B4 (FAST auxiliary loss), with the language model trainable (C3 setting).

  1. The flow-matching loss is unchanged by appending FAST tokens (they sit after the state token, are causal,
     and are cropped from the cache before the action expert), i.e. equals stock SmolVLA for the same noise/time.
  2. The FAST cross-entropy starts near ln(vocab) and its gradient reaches the FAST embedding AND the VLM.

Run: CUDA_VISIBLE_DEVICES="" envs/lerobot/.venv/bin/python experiments/lerobot/check_fast_aux.py
"""
import importlib.util
import math
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("variants", HERE / "variants.py")
V = importlib.util.module_from_spec(spec); spec.loader.exec_module(V)
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata  # noqa: E402
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # noqa: E402

STATS = Path(LeRobotDatasetMetadata("HuggingFaceVLA/libero").root) / "meta/stats.json"
B = 2
g = torch.Generator().manual_seed(1)
images = [torch.rand(B, 3, 512, 512, generator=g) * 2 - 1]
img_masks = [torch.ones(B, dtype=torch.bool)]
lang = torch.randint(0, 1000, (B, 12), generator=g); lmask = torch.ones(B, 12, dtype=torch.bool)
state = torch.randn(B, 32, generator=g)
actions = torch.zeros(B, 50, 32); actions[:, :, :7] = torch.cumsum(torch.randn(B, 50, 7, generator=g), 1) / 10
noise = torch.randn(actions.shape, generator=g); time = torch.tensor([0.3, 0.8])

with torch.no_grad():
    stock = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base").eval().float()
    ref = stock.model.forward(images, img_masks, lang, lmask, state, actions, noise=noise, time=time)
    del stock

V.patch_fast_aux(HERE / "assets/fast_tokenizer", STATS)
pol = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base", train_expert_only=False).float()
m = pol.model
m.vlm_with_expert.train_expert_only = False
for p in m.vlm_with_expert.vlm.parameters():  # loading froze the VLM; C3/B4 training builds it trainable
    p.requires_grad = True
m.vlm_with_expert.set_requires_grad()  # re-freezes only vision (C3) and the unused last layer
m.train()
flow = m.forward(images, img_masks, lang, lmask, state, actions, noise=noise, time=time)
ce, acc = m._course_aux
e1 = (flow - ref).abs().max().item()
print(f"[1] flow loss with FAST tokens vs stock: max|Δ|={e1:.2e}")
print(f"[2] FAST CE at init = {ce.mean():.3f} (ln vocab = {math.log(1024):.3f}), acc = {acc:.3f}")
(flow.mean() + 0.1 * ce.mean()).backward()
g_emb = m.fast_embed.weight.grad.abs().sum().item()
vlm_layer0 = m.vlm_with_expert.get_vlm_model().text_model.layers[0].self_attn.q_proj.weight
g_vlm = vlm_layer0.grad.abs().sum().item() if vlm_layer0.grad is not None else 0.0
print(f"    grad |fast_embed|={g_emb:.3e}  grad |VLM layer0 q_proj|={g_vlm:.3e}")
ok = e1 < 1e-3 and abs(ce.mean().item() - math.log(1024)) < 1.0 and g_emb > 0 and g_vlm > 0
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
