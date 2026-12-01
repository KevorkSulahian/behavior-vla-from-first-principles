#!/usr/bin/env python3
"""GeCO reproduction report: paper Table 5 (Goal -> Spatial) vs every evaluation we ran.

  .venv/bin/python experiments/lerobot/geco_report.py --g0 FOLDER --geco FOLDER [--geco FOLDER ...] [--json OUT]

For the baseline folder (G0) and each GeCO folder (G1, G2, ...), every evaluation pair present is reported:
eval_libero_goal{sfx} (ID) with eval_libero_spatial{sfx} (OOD), sfx = "" (K_max = 10), "_k30", "_k100", ...
Per pair: AUROC on J = 20 sampled calls per episode with a 95% episode-bootstrap interval (the paper's protocol),
the equal-weight-per-episode AUROC, the 90%-ID-retention operating point, task success, and, where the run recorded
the residual of every refinement step, the paper's online filters (App. D: inside each planning call) and Time Saved.

Verdict rule (stated before the results; Table 5's claim is that GeCO beats the FM-loss baseline):
  verified      GeCO's best AUROC >= 0.85 and its interval lies above the baseline's
  falsified     the interval of GeCO's AUROC at the paper's own setting (K_max = 10) lies below the baseline's,
                and no GeCO evaluation's interval lies above the baseline's
  inconclusive  otherwise
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

from behavior_course.metrics import geco as G

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("variants", Path(__file__).with_name("variants.py"))
V = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V)

PAPER = {  # Table 5, Goal -> Spatial. "TPR" = ID kept, "TNR" = OOD flagged (the caption's own definitions)
    "Baseline (Moving Avg)": {"auroc": 0.53, "ood_flagged": 14.4, "id_kept": 27.8, "time_saved": 10.3},
    "Ours (Moving Avg)": {"auroc": 0.93, "ood_flagged": 82.4, "id_kept": 89.7, "time_saved": 42.4},
    "Ours (Leaky Bucket)": {"auroc": 0.93, "ood_flagged": 84.0, "id_kept": 90.0, "time_saved": 44.3},
}
HORIZON = {"libero_spatial": 280}  # LeRobot's LIBERO-Spatial episode limit (the paper's protocol: 300)


def success(e: Path) -> float:
    return json.loads((e / "eval_info.json").read_text())["overall"]["pc_success"]


def pairs(folder: Path):
    for gi in sorted(folder.glob("eval_libero_goal*")):
        if not gi.is_dir():
            continue
        sfx = gi.name.removeprefix("eval_libero_goal")
        so = folder / f"eval_libero_spatial{sfx}"
        if (gi / "ood_scores.json").exists() and (so / "ood_scores.json").exists():
            yield sfx, gi, so


def analyse(folder: Path, sfx: str, gi: Path, so: Path, exec_steps: int = 10) -> dict:
    kind, ide = G.load_scores(gi / "ood_scores.json")
    _, ood = G.load_scores(so / "ood_scores.json")
    out = {"folder": folder.name, "eval": sfx or "_k10", "kind": kind, **G.detection_table(ide, ood),
           "success_goal": success(gi), "success_spatial": success(so)}
    steps = G.load_step_norms(so / "ood_scores.json"), G.load_step_norms(gi / "ood_scores.json")
    if kind == "geco" and steps[0] is not None:
        rules = {"Moving Avg (App. D: w=5, 0.6)": lambda r: V.moving_average_flags(r, 5, 0.6),
                 "Leaky Bucket (App. D: 0.5, 0, 0.7)": lambda r: V.leaky_bucket_flags(r, 0.5, 0.0, 0.7)}
        out["filters"] = {}
        for name, rule in rules.items():
            ts = G.time_saved(steps[0], rule, exec_steps, HORIZON["libero_spatial"])
            idf = G.time_saved(steps[1], rule, exec_steps, HORIZON["libero_spatial"])["episodes_flagged"]
            out["filters"][name] = {**ts, "id_episodes_wrongly_stopped": idf}
    return out


def verdict(base: dict, geco: list[dict]) -> str:
    blo, bhi = base["auroc_ci95"]
    above = [g for g in geco if g["auroc_ci95"][0] > bhi]
    if above and max(g["auroc"] for g in above) >= 0.85:
        return "verified"
    k10 = [g for g in geco if g["eval"] == "_k10"]
    if k10 and all(g["auroc_ci95"][1] < blo for g in k10) and not above:
        return "falsified"
    return "inconclusive"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--g0", required=True)
    ap.add_argument("--geco", action="append", required=True, help="a GeCO run folder (repeatable)")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    g0 = Path(a.g0)
    base = [analyse(g0, *p) for p in pairs(g0)][0]
    rows = [analyse(Path(f), *p) for f in a.geco for p in pairs(Path(f))]
    for r in [base, *rows]:
        lo, hi = r["auroc_ci95"]
        elo, ehi = r["auroc_equal_weight_ci95"]
        print(f"{r['folder'][:2]}{r['eval']:6} AUROC {r['auroc']:.3f} [{lo:.3f}, {hi:.3f}]  equal-weight "
              f"{r['auroc_equal_weight']:.3f} [{elo:.3f}, {ehi:.3f}]  OOD flagged {100 * r['ood_flagged']:.1f}% at ID "
              f"kept {100 * r['id_kept']:.1f}%  success goal {r['success_goal']:.0f}% spatial {r['success_spatial']:.0f}%")
        for n, f in r.get("filters", {}).items():
            print(f"        {n:36} time saved {100 * f['time_saved']:.1f}%  OOD eps stopped "
                  f"{100 * f['episodes_flagged']:.0f}%  ID eps wrongly stopped {100 * f['id_episodes_wrongly_stopped']:.0f}%")
    v = verdict(base, rows)
    print(f"\nPaper: GeCO 0.93 vs baseline 0.53.  Verdict by the rule in this script's docstring: {v}")
    if a.json:
        Path(a.json).write_text(json.dumps({"paper_table5": PAPER, "baseline": base, "geco": rows, "verdict": v,
                                            "verdict_rule": __doc__.split("Verdict rule")[1].strip()}, indent=1))


if __name__ == "__main__":
    main()
