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
        try:
            meta = json.loads(r.read_text())
        except ValueError:  # empty/partial run.json left by a crash mid-launch
            continue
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


def episode_outcomes(folder: Path) -> pd.DataFrame:
    """One row per evaluated episode of a run folder: suite, task_id, episode (index within the task), success.

    In LeRobot's LIBERO env, episode k of a task starts from that task's fixed initial state k, so two runs with
    the same trials-per-task see the same starting scenes episode by episode: outcomes can be paired."""
    rows = []
    for ev in sorted(Path(folder).glob("eval_*/eval_info.json")):
        for t in json.loads(ev.read_text()).get("per_task", []):
            for k, s in enumerate(t["metrics"]["successes"]):
                rows.append({"suite": ev.parent.name.removeprefix("eval_"), "task_id": int(t["task_id"]),
                             "episode": k, "success": bool(s)})
    return pd.DataFrame(rows, columns=["suite", "task_id", "episode", "success"])


def paired_vs_baseline(folder: Path, baseline: Path, n_boot: int = 10_000, seed: int = 0) -> pd.DataFrame:
    """Per suite: success difference (run − baseline) on matched episodes, with a 95% interval from a bootstrap
    that resamples whole tasks (outcomes within a task are correlated; Module 29b), plus the discordant counts
    (run won / baseline won) that McNemar's test uses."""
    import numpy as np
    m = episode_outcomes(folder).merge(episode_outcomes(baseline), on=["suite", "task_id", "episode"],
                                       suffixes=("", "_base"))
    rng, rows = np.random.default_rng(seed), []
    for suite, g in m.groupby("suite"):
        d = g.success.astype(int) - g.success_base.astype(int)
        per_task = d.groupby(g.task_id).agg(["sum", "count"]).to_numpy(float)  # [tasks, (sum, n)]
        idx = rng.integers(0, len(per_task), (n_boot, len(per_task)))
        boot = per_task[idx, 0].sum(1) / per_task[idx, 1].sum(1)
        rows.append({"suite": suite, "episodes": len(d), "diff": float(d.mean()),
                     "ci95_low": float(np.quantile(boot, 0.025)), "ci95_high": float(np.quantile(boot, 0.975)),
                     "run_only": int((d == 1).sum()), "baseline_only": int((d == -1).sum())})
    return pd.DataFrame(rows)
