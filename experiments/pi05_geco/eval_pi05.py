#!/usr/bin/env python3
"""Evaluate PI0.5 (FM or GeCO) on LIBERO suites with paired OOD score & optional cam_noise logging."""
from __future__ import annotations

import argparse
import atexit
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
    ap.add_argument("--cam-noise-std", type=float, default=0.0, help="Gaussian noise std in [0,1] pixel space (e.g. 18/255)")
    a, rest = ap.parse_known_args()
    if rest and rest[0] == "--":
        rest = rest[1:]

    out_dir = Path(next(r.split("=", 1)[1] for r in rest if r.startswith("--output_dir=")))

    P.patch_paligemma_tokenizer()
    P.patch_pi05_freeze_and_report()
    if a.mode == "fm":
        ost = P.patch_pi05_fm(real_dims=7, score_times=(1.0, 0.5), fast_frozen_prefix=True)
        kind = "fm_loss"
    else:
        ost = P.patch_pi05_geco(k_max=10, real_dims=7, t_input=0.0, schedule="e", verify_zero_pad=True)
        kind = "geco"

    noise_state = P.patch_cam_noise(a.cam_noise_std) if a.cam_noise_std > 0 else None

    def dump_scores() -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = {"kind": kind, "calls": ost["calls"]}
        if "tau" in ost:
            payload["tau"] = ost["tau"]
        if "eta" in ost:
            payload["eta"] = ost["eta"]
        if "times" in ost:
            payload["times"] = ost["times"]
        if noise_state is not None:
            payload["cam_noise_std"] = noise_state["std"]
            payload["cam_noise_calls"] = noise_state["calls_perturbed"]
        (out_dir / "ood_scores.json").write_text(json.dumps(payload))
        print(f"[eval_pi05] wrote {len(ost['calls'])} calls ({kind}) -> {out_dir / 'ood_scores.json'}", flush=True)

    atexit.register(dump_scores)

    from lerobot.scripts.lerobot_eval import main as eval_main

    sys.argv = ["lerobot-eval", *rest]
    eval_main()


if __name__ == "__main__":
    main()
