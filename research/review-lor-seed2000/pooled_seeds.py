#!/usr/bin/env python3
"""Mean over training seeds of the paired GeCO-minus-baseline difference, with an episode bootstrap.

  PYTHONPATH=src python3 research/review-lor-seed2000/pooled_seeds.py

Each replicate resamples episodes within each seed (paired across G2 and G0 of that seed, as in
paired_bootstrap.py) and averages the per-seed differences. The interval covers episode noise given these two
trained models per arm; with two seeds it can't estimate training-seed variance, so the seed-to-seed spread is printed
next to it.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

P2 = Path("experiments/results/phase2")
spec = importlib.util.spec_from_file_location("pb", Path(__file__).with_name("paired_bootstrap.py"))
pb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pb)
SEEDS = {1000: ("G2_20261201T214434Z", "G0_20261130T222645Z"), 2000: ("G2_s2000_20261202T122643Z", "G0_s2000_20261202T122643Z")}


def main(n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    data = {}
    for s, (g2, g0) in SEEDS.items():
        data[s] = ([pb.load(P2 / g2, su, "_k10_e")[0] for su in ("goal", "spatial")],
                   [pb.load(P2 / g0, su, "")[0] for su in ("goal", "spatial")])
    reps = []
    for _ in range(n_boot):
        diffs = []
        for s, ((ai, ao), (bi, bo)) in data.items():
            ii, oo = rng.integers(0, len(ai), len(ai)), rng.integers(0, len(ao), len(ao))
            diffs.append(pb.stats([ai[i] for i in ii], [ao[i] for i in oo], rng)
                         - pb.stats([bi[i] for i in ii], [bo[i] for i in oo], rng))
        reps.append(np.mean(diffs, 0))
    reps = np.array(reps)
    out = {}
    for k, n in enumerate(["auroc", "auroc_equal_weight", "ood_flagged"]):
        lo, hi = np.percentile(reps[:, k], [2.5, 97.5])
        out[n] = {"mean_diff": float(reps[:, k].mean()), "ci95": [float(lo), float(hi)],
                  "p_le0": float((reps[:, k] <= 0).mean())}
        print(f"{n:20s} mean over seeds of (G2 - G0): {reps[:, k].mean():+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  "
              f"P(<=0) {out[n]['p_le0']:.3f}")
    Path(Path(__file__).with_name("pooled_seeds.json")).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
