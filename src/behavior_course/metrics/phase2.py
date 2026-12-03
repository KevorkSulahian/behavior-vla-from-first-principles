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
                         "seed": meta.get("seed", 1000), "folder": r.parent.name})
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
    return paired_outcomes(episode_outcomes(folder), episode_outcomes(baseline), n_boot, seed)


def paired_outcomes(run: pd.DataFrame, base: pd.DataFrame, n_boot: int = 10_000, seed: int = 0) -> pd.DataFrame:
    """paired_vs_baseline on two episode_outcomes tables (e.g. after renaming re-evaluated suites)."""
    import numpy as np
    m = run.merge(base, on=["suite", "task_id", "episode"], suffixes=("", "_base"))
    rng, rows = np.random.default_rng(seed), []
    for suite, g in m.groupby("suite"):
        d = g.success.astype(int) - g.success_base.astype(int)
        per_task = d.groupby(g.task_id).agg(["sum", "count"]).to_numpy(float)  # [tasks, (sum, n)]
        idx = rng.integers(0, len(per_task), (n_boot, len(per_task)))
        boot = per_task[idx, 0].sum(1) / per_task[idx, 1].sum(1)
        b_, c_ = int((d == 1).sum()), int((d == -1).sum())
        rows.append({"suite": suite, "episodes": len(d), "diff": float(d.mean()),
                     "ci95_low": float(np.quantile(boot, 0.025)), "ci95_high": float(np.quantile(boot, 0.975)),
                     "run_only": b_, "baseline_only": c_, "mcnemar_p": mcnemar_exact(b_, c_)})
    return pd.DataFrame(rows)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar test on the discordant pairs: under H0 each of the b + c discordant episodes is
    equally likely to favour either run, so min(b, c) ~ Binomial(b + c, 1/2). It treats episodes as independent,
    which overstates certainty when outcomes cluster by task; read it next to the task-level bootstrap."""
    from math import comb
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def variant_stats(folder: Path) -> dict:
    """The diagnostic dicts each patch prints at the end of a run ("[variants] B7 inpainting stats: {...}"),
    keyed by "<log name>:<label>". Values are parsed with ast.literal_eval (plain literals only)."""
    import ast
    import re
    out = {}
    for log in sorted(Path(folder).glob("*.log")):
        for line in log.read_text(errors="replace").replace("\r", "\n").splitlines():
            m = re.match(r"\[variants\] (.+? stats): (\{.*?\})", line)
            if m:
                out[f"{log.stem}:{m.group(1)}"] = ast.literal_eval(m.group(2))
    return out


def train_log_series(folder: Path, pattern: str) -> pd.DataFrame:
    """Numbers logged by a patch during training, e.g. pattern r"B3 step (\d+): stage_ce=([\d.]+)
    stage_acc=([\d.]+)" -> one row per match (columns c0, c1, ...). Progress bars use carriage returns, so the
    log is split on both newline kinds first."""
    import re
    text = (Path(folder) / "train.log").read_text(errors="replace").replace("\r", "\n")
    rows = [tuple(float(g) for g in m.groups()) for m in re.finditer(pattern, text)]
    return pd.DataFrame(rows, columns=[f"c{i}" for i in range(len(rows[0]))] if rows else None)


def read_safetensors(path: Path, keys=None) -> dict:
    """Read float tensors from a .safetensors file with numpy only (8-byte header length, JSON header, raw
    little-endian data), so the book can inspect a checkpoint without torch."""
    import numpy as np
    raw = Path(path).read_bytes()
    n = int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8:8 + n])
    dtypes = {"F32": np.float32, "F16": np.float16, "F64": np.float64}
    out = {}
    for k, v in header.items():
        if k == "__metadata__" or (keys is not None and k not in keys):
            continue
        lo, hi = v["data_offsets"]
        buf = raw[8 + n + lo:8 + n + hi]
        if v["dtype"] == "BF16":  # bfloat16 = the top 16 bits of a float32
            a = (np.frombuffer(buf, np.uint16).astype(np.uint32) << 16).view(np.float32)
        else:
            a = np.frombuffer(buf, dtypes[v["dtype"]])
        out[k] = a.reshape(v["shape"])
    return out
