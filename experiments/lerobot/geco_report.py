#!/usr/bin/env python3
"""GeCO reproduction report: paper Table 5 (Goal -> Spatial) vs ours, from the G0 / G1 run folders.

  .venv/bin/python experiments/lerobot/geco_report.py [--g0 FOLDER] [--g1 FOLDER] [--json OUT]

Defaults to the newest non-smoke G0_* and G1_* folders in experiments/results/phase2.
Filters (moving average, leaky bucket) use the paper's thresholds rescaled to our score scale (see SCALE below),
and also an ID-calibrated variant (thresholds set from the ID score distribution), since the paper's absolute
thresholds belong to its own model and normalisation.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

from behavior_course.metrics import geco as G

ROOT = Path(__file__).resolve().parents[2]
P2 = ROOT / "experiments/results/phase2"
spec = importlib.util.spec_from_file_location("variants", Path(__file__).with_name("variants.py"))
V = importlib.util.module_from_spec(spec); spec.loader.exec_module(V)

PAPER = {  # Table 5, Goal -> Spatial
    "Baseline (Moving Avg)": {"auroc": 0.53, "tnr": 14.4, "tpr": 27.8, "time_saved": 10.3},
    "Ours (Moving Avg)": {"auroc": 0.93, "tnr": 82.4, "tpr": 89.7, "time_saved": 42.4},
    "Ours (Leaky Bucket)": {"auroc": 0.93, "tnr": 84.0, "tpr": 90.0, "time_saved": 44.3},
}
SCALE = math.sqrt(50 * 7 / (16 * 7))  # residual norm over the chunk grows like sqrt(dims): ours 50x7, paper 16x7


def newest(prefix: str) -> Path:
    c = sorted(p for p in P2.glob(f"{prefix}_2*") if (p / "eval_libero_spatial/ood_scores.json").exists())
    if not c:
        raise SystemExit(f"no finished {prefix} run in {P2}")
    return c[-1]


def success(folder: Path, suite: str) -> tuple[int, int]:
    o = json.loads((folder / f"eval_{suite}/eval_info.json").read_text())["overall"]
    return int(o["n_success"]) if "n_success" in o else round(o["pc_success"] * o["n_episodes"] / 100), \
        int(o["n_episodes"])


def analyse(folder: Path, exec_steps: int = 10) -> dict:
    kind, ide = G.load_scores(folder / "eval_libero_goal/ood_scores.json")
    _, ood = G.load_scores(folder / "eval_libero_spatial/ood_scores.json")
    out = {"folder": folder.name, "kind": kind, **G.detection_table(ide, ood)}
    out["success_goal"], out["success_spatial"] = success(folder, "libero_goal"), success(folder, "libero_spatial")
    if kind == "geco":
        rules = {"Moving Avg (paper thr x scale)": lambda e: V.moving_average_flags(e, 5, 0.6 * SCALE),
                 "Leaky Bucket (paper thr x scale)": lambda e: V.leaky_bucket_flags(e, 0.5 * SCALE, 0.0, 0.7 * SCALE)}
    else:
        rules = {}
    # ID-calibrated moving average: threshold = the 90th percentile of the ID calls' 5-call moving averages
    ma = np.concatenate([np.convolve(e, np.ones(5) / 5, "valid") if len(e) >= 5 else e for e in ide])
    thr = float(np.percentile(ma, 90))
    rules["Moving Avg (ID-calibrated)"] = lambda e, t=thr: V.moving_average_flags(e, 5, t)
    out["filters"] = {}
    for name, rule in rules.items():
        ts = G.time_saved(ood, rule, exec_steps=exec_steps)
        false = G.time_saved(ide, rule, exec_steps=exec_steps)["episodes_flagged"]
        out["filters"][name] = {**ts, "id_episodes_wrongly_stopped": false}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--g0", default=None)
    ap.add_argument("--g1", default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    g0 = Path(a.g0) if a.g0 else newest("G0")
    g1 = Path(a.g1) if a.g1 else newest("G1")
    rep = {"paper_table5": PAPER, "baseline_G0": analyse(g0), "geco_G1": analyse(g1)}
    for k in ("baseline_G0", "geco_G1"):
        r = rep[k]
        lo, hi = r["auroc_ci95"]
        print(f"{k:12} AUROC {r['auroc']:.3f} [{lo:.3f}, {hi:.3f}]  OOD flagged {100 * r['ood_flagged']:.1f}% at "
              f"ID kept {100 * r['id_kept']:.1f}%  ({r['n_id_calls']} ID / {r['n_ood_calls']} OOD calls)  "
              f"success goal {r['success_goal']} spatial {r['success_spatial']}")
        for n, f in r["filters"].items():
            print(f"    {n:34} time saved {100 * f['time_saved']:.1f}%  OOD eps stopped "
                  f"{100 * f['episodes_flagged']:.0f}%  ID eps wrongly stopped {100 * f['id_episodes_wrongly_stopped']:.0f}%")
    g, b = rep["geco_G1"]["auroc"], rep["baseline_G0"]["auroc"]
    verdict = ("verified" if g >= 0.8 and g - b > 0.1 else "falsified" if g < 0.8 or g - b <= 0.1 else "inconclusive")
    rep["verdict_rule"] = "falsified if GeCO AUROC < ~0.8 or baseline within ~0.1 of GeCO (hackathon criterion)"
    rep["verdict_point_estimate"] = verdict
    print(f"\nPaper: GeCO 0.93 vs baseline 0.53.  Ours: GeCO {g:.3f} vs baseline {b:.3f} -> {verdict} "
          "(point estimates; check the CIs before stating it)")
    if a.json:
        Path(a.json).write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
