#!/usr/bin/env python3
"""Train PI0.5 (lerobot/pi05_base) with Standard FM or GeCO on few-shot LIBERO-Long (libero_10)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import pi05_patches as P


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["fm", "geco"])
    ap.add_argument("--train-stats", action="store_true")
    ap.add_argument("--expected-frames", type=int, default=54447)
    ap.add_argument("--meta-out", default=None, help="Optional JSON file to record param counts & stats info")
    a, rest = ap.parse_known_args()
    if rest and rest[0] == "--":
        rest = rest[1:]

    P.patch_paligemma_tokenizer()
    param_info = P.patch_pi05_freeze_and_report()
    stats_info = P.patch_train_episode_stats(a.expected_frames) if a.train_stats else {}
    if a.mode == "fm":
        P.patch_pi05_fm(real_dims=7, fast_frozen_prefix=True)
    else:
        P.patch_pi05_geco(k_max=10, real_dims=7, t_input=0.0, schedule="e", verify_zero_pad=True)

    from lerobot.scripts.lerobot_train import main as train_main

    sys.argv = ["lerobot-train", *rest]
    try:
        train_main()
    finally:
        if a.meta_out:
            Path(a.meta_out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.meta_out).write_text(
                json.dumps({"mode": a.mode, "params": param_info, "train_stats": stats_info}, indent=2)
            )


if __name__ == "__main__":
    main()
