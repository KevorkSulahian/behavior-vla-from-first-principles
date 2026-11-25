#!/usr/bin/env python3
"""LeRobot training with ONE documented change per course variant (Phase 2, Parts A–C).

Runs LeRobot 0.7.0's own `lerobot-train` (lerobot.scripts.lerobot_train:main) unchanged, after applying the
variant's patch. All remaining CLI args are passed through to LeRobot.

Variants (see reports/plan_phase2_models_ablations.md):
  stock         no patch (A1 ACT, A2 Diffusion, A3/B0/C1 SmolVLA default: vision + LM frozen, expert trained)
  vision_only   C2: SmolVLA with the LM frozen but the vision encoder TRAINABLE. Not expressible with SmolVLA's flags,
                because train_expert_only freezes the whole VLM, including vision.
Other variants (C3/C4) are plain LeRobot flags:
  C3: --policy.freeze_vision_encoder=true  --policy.train_expert_only=false
  C4: --policy.freeze_vision_encoder=false --policy.train_expert_only=false

PiBehavior-lite patches (Part B, experiments/lerobot/variants.py), combinable with any variant:
  --corr-noise assets/libero_chunk_L.pt    B1 correlated noise
  --task-ids assets/libero_task_ids.json   B2 opaque task ids instead of language
  --multisample K                          B5 K flow-matching draws per VLM pass

Usage: envs/lerobot/.venv/bin/python experiments/lerobot/train_variant.py --variant stock [patches] -- <lerobot-train args>
"""
import argparse
import json
import sys


def patch_vision_only():
    from lerobot.policies.smolvla import smolvlm_with_expert as M
    orig = M.SmolVLMWithExpertModel.set_requires_grad

    def set_requires_grad(self):
        orig(self)  # freezes the whole VLM (train_expert_only=True expected)
        vm = self.get_vlm_model().vision_model
        for p in vm.parameters():
            p.requires_grad = True
        # the connector (vision -> LM projection) belongs to the "eyes" as well
        for p in self.get_vlm_model().connector.parameters():
            p.requires_grad = True

    orig_train = M.SmolVLMWithExpertModel.train

    def train(self, mode: bool = True):
        orig_train(self, mode)
        if mode:
            self.get_vlm_model().vision_model.train()
            self.get_vlm_model().connector.train()
        return self

    M.SmolVLMWithExpertModel.set_requires_grad = set_requires_grad
    M.SmolVLMWithExpertModel.train = train
    print("[train_variant] vision_only: vision encoder + connector trainable, language model frozen", flush=True)


def report_trainable():
    """Log trainable parameter counts per block once the policy is built (for the anatomy table)."""
    from lerobot.policies.smolvla import modeling_smolvla as S
    orig = S.SmolVLAPolicy.__init__

    def init(self, *a, **k):
        orig(self, *a, **k)
        groups = {}
        for n, p in self.named_parameters():
            g = ("vision" if "vision_model" in n else "connector" if "connector" in n else
                 "language_model" if ".vlm." in n or "text_model" in n else "action_expert" if "lm_expert" in n else "other")
            t = groups.setdefault(g, [0, 0])
            t[0] += p.numel()
            t[1] += p.numel() if p.requires_grad else 0
        print("[train_variant] params(total, trainable):", json.dumps(groups), flush=True)

    S.SmolVLAPolicy.__init__ = init


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="stock", choices=["stock", "vision_only"])
    ap.add_argument("--corr-noise", default=None)
    ap.add_argument("--task-ids", default=None)
    ap.add_argument("--multisample", type=int, default=1)
    a, rest = ap.parse_known_args()
    if rest and rest[0] == "--":
        rest = rest[1:]
    if a.variant == "vision_only":
        patch_vision_only()
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("variants", Path(__file__).with_name("variants.py"))
    V = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(V)
    if a.corr_noise:
        V.patch_correlated_noise(a.corr_noise)
    if a.task_ids:
        V.patch_task_id_prompts(a.task_ids)
    if a.multisample > 1:
        V.patch_multisample(a.multisample)
    try:
        report_trainable()
    except Exception as e:  # non-SmolVLA policies
        print("[train_variant] param report unavailable:", e)
    from lerobot.scripts.lerobot_train import main
    sys.argv = ["lerobot-train", *rest]
    main()
