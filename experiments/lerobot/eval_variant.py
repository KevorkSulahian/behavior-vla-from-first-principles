#!/usr/bin/env python3
"""lerobot-eval (LeRobot 0.7.0, unchanged) with the inference-side PiBehavior-lite patches.

  --corr-noise PATH     B1 (must match training)        --task-ids PATH   B2 (must match training)
  --compress N_EXEC N_STEPS                              B8 action compression (e.g. 26 20 for chunk 50)

Usage: envs/lerobot/.venv/bin/python experiments/lerobot/eval_variant.py [patches] -- <lerobot-eval args>
"""
import argparse
import importlib.util
import sys
from pathlib import Path

def dataset_root():
    """The copy LeRobot itself reads (its hub cache), so no second 33 GB copy is needed."""
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    return Path(LeRobotDatasetMetadata("HuggingFaceVLA/libero").root)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--corr-noise", default=None)
    ap.add_argument("--task-ids", default=None)
    ap.add_argument("--compress", type=int, nargs=2, default=None, metavar=("N_EXEC", "N_STEPS"))
    a, rest = ap.parse_known_args()
    rest = rest[1:] if rest and rest[0] == "--" else rest
    spec = importlib.util.spec_from_file_location("variants", Path(__file__).with_name("variants.py"))
    V = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(V)
    if a.corr_noise:
        V.patch_correlated_noise(a.corr_noise)
    if a.task_ids:
        V.patch_task_id_prompts(a.task_ids)
    if a.compress:
        V.patch_compression(a.compress[0], a.compress[1], dataset_root() / "meta/stats.json")
    from lerobot.scripts.lerobot_eval import main
    sys.argv = ["lerobot-eval", *rest]
    main()
