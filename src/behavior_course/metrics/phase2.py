"""Collect Phase 2 (LeRobot/LIBERO) run folders into one table. Used by book chapters 37-39.

Folder layout (experiments/lerobot/run.py): experiments/results/phase2/<RUN>_<UTC>/run.json + eval_<suite>/eval_info.json
Smoke runs (20 steps, 1 episode) are plumbing checks and are excluded unless include_smoke=True.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from behavior_course.data.provenance import REPO_ROOT
from behavior_course.metrics.scores import wilson_ci

PHASE2 = REPO_ROOT / "experiments" / "results" / "phase2"


def phase2_table(root: Path = PHASE2, include_smoke: bool = False) -> pd.DataFrame:
    rows = []
    for r in sorted(root.glob("*/run.json")) if root.exists() else []:
        meta = json.loads(r.read_text())
        if meta.get("smoke") and not include_smoke:
            continue
        for ev in sorted(r.parent.glob("eval_*/eval_info.json")):
            o = json.loads(ev.read_text()).get("overall", {})
            k, n = int(o.get("n_success", 0)), int(o.get("n_episodes", 0))
            lo, hi = wilson_ci(k, n)
            rows.append({"run": meta["run"], "title": meta["title"], "part": meta["part"], "label": meta["label"],
                         "suite": ev.parent.name.removeprefix("eval_"), "steps": meta["steps"], "successes": k,
                         "episodes": n, "success": k / n if n else None, "ci95_low": lo, "ci95_high": hi,
                         "folder": r.parent.name})
    return pd.DataFrame(rows)
