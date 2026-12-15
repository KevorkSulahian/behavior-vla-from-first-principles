"""Online failure warning from per-call policy scores: the measurements chapter 42 (book chapter 38) uses.

A closed-loop evaluation writes, for every episode, one score per planning call (GeCO: the residual norm after every
refinement step; flow matching: the Diff-DAgger loss). These helpers turn that log into early-warning numbers that do
not reward a detector for things it should not get credit for:

* length: a failing episode runs to the time limit, so it simply has more calls. ``episode_scores`` reads a fixed
  number of calls (the first ``horizon``) from every episode.
* task identity: some tasks always fail. A score that only recognises the task already separates failures from
  successes when episodes of all tasks are pooled. ``stratified_auroc`` compares a failure only with successes of the
  same task (and the same model), and ``task_prior`` is the detector that knows nothing but the task.

    from behavior_course.metrics import early_warning as EW
    run = EW.load_run("experiments/results/pi05_geco/pi05_GeCO_s1000/eval_libero_10")
    s = EW.episode_scores(run, k=1, horizon=10)      # r_1, mean over the first 10 calls
    EW.pooled_auroc(s, run.success), EW.stratified_auroc(s, run.success, run.task)
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from behavior_course.metrics import geco as _geco


@dataclass
class Run:
    """One evaluation suite of one model: per-episode outcome, task id and per-call score trajectories."""
    success: np.ndarray            # bool, one per episode, evaluation order
    task: np.ndarray               # int task id, one per episode
    calls: list[list[list[float]]]  # per episode, per planning call: GeCO residual r_0..r_K, or [FM-loss score]
    kind: str                      # "geco" or "fm_loss"
    name: str = ""
    episode: np.ndarray | None = None  # index of the episode within its task (the LIBERO starting scene)

    def __len__(self) -> int:
        return len(self.success)


def load_run(suite_dir: str | Path, name: str = "") -> Run:
    """Read ``eval_info.json`` and ``ood_scores.json`` of one evaluation folder (the layout in AGENTS.md)."""
    d = Path(suite_dir)
    info = json.loads((d / "eval_info.json").read_text())["per_task"]
    success = np.array([bool(s) for t in info for s in t["metrics"]["successes"]])
    task = np.array([int(t["task_id"]) for t in info for _ in t["metrics"]["successes"]])
    episode = np.array([j for t in info for j in range(len(t["metrics"]["successes"]))])
    raw = json.loads((d / "ood_scores.json").read_text())
    by_ep: dict[int, list[list[float]]] = {}
    for c in raw["calls"]:  # [episode, final score, steps used, per-step norms (GeCO) or per-time losses (FM)]
        by_ep.setdefault(int(c[0]), []).append(list(c[3]) if raw["kind"] == "geco" else [float(c[1])])
    calls = [by_ep.get(i, []) for i in range(len(success))]
    return Run(success, task, calls, raw["kind"], name or d.parent.name, episode)


def split(run: Run, lo: int, hi: int | None = None) -> Run:
    """The episodes whose index within their task is in [lo, hi): e.g. split(run, 5) keeps scenes 5 onwards, the
    fresh episodes of an evaluation re-run with more episodes per task."""
    if run.episode is None:
        raise ValueError("this Run has no episode index")
    keep = (run.episode >= lo) & (run.episode < (hi if hi is not None else np.inf))
    idx = np.flatnonzero(keep)
    return Run(run.success[idx], run.task[idx], [run.calls[i] for i in idx], run.kind, run.name, run.episode[idx])


def call_score(steps: list[float], k: int | None = None) -> float:
    """One planning call's score. GeCO: r_k, the residual after k refinement updates (k=None: the last one, r_K;
    a call that stopped early keeps its last value). Flow matching has a single score; k is ignored."""
    if k is None or len(steps) == 1:
        return float(steps[-1])
    return float(steps[min(k, len(steps) - 1)])


def episode_scores(run: Run, k: int | None = None, horizon: int | None = 10) -> np.ndarray:
    """Mean call score over the first ``horizon`` calls of each episode (None: all calls), NaN for an empty one."""
    out = []
    for ep in run.calls:
        v = [call_score(c, k) for c in (ep[:horizon] if horizon else ep)]
        out.append(float(np.mean(v)) if v else float("nan"))
    return np.array(out)


def auroc(neg, pos) -> float:
    """P(score of a positive > score of a negative), ties count half (``geco.auroc``); NaN if a side is empty."""
    if len(neg) == 0 or len(pos) == 0:
        return float("nan")
    return _geco.auroc(neg, pos)


def pooled_auroc(scores, success) -> float:
    """Failure = positive, every failure against every success, whatever the task."""
    scores, success = np.asarray(scores, float), np.asarray(success, bool)
    keep = ~np.isnan(scores)
    return auroc(scores[keep & success], scores[keep & ~success])


def stratified_auroc(scores, success, strata) -> tuple[float, int]:
    """AUROC over (success, failure) pairs from the same stratum only (e.g. task, or task x model seed). Every pair
    counts once, so a stratum with many pairs weighs more. Returns (AUROC, number of pairs); strata with only
    successes or only failures contribute nothing."""
    scores, success, strata = np.asarray(scores, float), np.asarray(success, bool), np.asarray(strata)
    wins, pairs = 0.0, 0
    for s in np.unique(strata):
        m = (strata == s) & ~np.isnan(scores)
        neg, pos = scores[m & success], scores[m & ~success]
        if len(neg) and len(pos):
            n = len(neg) * len(pos)
            wins += auroc(neg, pos) * n
            pairs += n
    return (wins / pairs if pairs else float("nan")), pairs


def task_prior(train_success, train_task, task) -> np.ndarray:
    """The detector that only knows the task: each episode's score is its task's failure rate in another run
    (e.g. the other training seed). It never looks at the robot."""
    train_success, train_task = np.asarray(train_success, bool), np.asarray(train_task)
    rate = {t: 1.0 - train_success[train_task == t].mean() for t in np.unique(train_task)}
    return np.array([rate.get(t, np.nan) for t in np.asarray(task)])


def bootstrap_ci(stat, arrays: tuple, strata=None, n_boot: int = 2000, seed: int = 0, level: float = 0.95):
    """Percentile interval of ``stat(*resampled arrays)``, resampling episodes (within each stratum if given)."""
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    groups = [np.flatnonzero(np.asarray(strata) == s) for s in np.unique(strata)] if strata is not None else [np.arange(n)]
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(g, len(g)) for g in groups])
        v = stat(*(np.asarray(a)[idx] for a in arrays))
        if not np.isnan(v):
            vals.append(v)
    a = (1 - level) / 2
    return float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a))


def moving_average(x, w: int = 3) -> np.ndarray:
    """Causal moving average: element j is the mean of x[max(0, j-w+1) .. j]."""
    x = np.asarray(x, float)
    c = np.concatenate([[0.0], np.cumsum(x)])
    j = np.arange(len(x))
    lo = np.maximum(0, j - w + 1)
    return (c[j + 1] - c[lo]) / (j + 1 - lo)


def alarm(run: Run, k: int | None = 1, keep: float = 0.95, w: int = 3, calibrate: Run | None = None) -> dict:
    """Online stop alarm: stop an episode at the first call whose causal w-call moving average exceeds a threshold.
    The threshold is the ``keep`` quantile of the successful episodes' peak averages, so about ``keep`` of
    successes run uninterrupted; it is set on ``calibrate`` (default: this run, as in the paper) and applied here.
    Reports the share of failures stopped before their last call and the share of their calls saved."""
    def traces(r):
        return [moving_average([call_score(c, k) for c in ep], w) for ep in r.calls]
    cal = calibrate or run
    peaks = np.sort([t.max() for t, ok in zip(traces(cal), cal.success, strict=True) if ok and len(t)])
    theta = float(peaks[min(len(peaks) - 1, max(0, math.ceil(keep * len(peaks)) - 1))])
    tr = traces(run)
    ok_kept = float(np.mean([t.max() <= theta for t, ok in zip(tr, run.success, strict=True) if ok and len(t)]))
    caught, saved = [], []
    for t, ok in zip(tr, run.success, strict=True):
        if ok or not len(t):
            continue
        hits = np.flatnonzero(t > theta)
        j = int(hits[0]) if len(hits) else None
        caught.append(j is not None and j < len(t) - 1)
        saved.append(0.0 if j is None else (len(t) - j - 1) / len(t))
    return {"threshold": theta, "ok_kept": ok_kept, "fail_caught_early": float(np.mean(caught)),
            "steps_saved": float(np.mean(saved)), "n_fail": len(caught)}


def paired_difference(before, after) -> dict:
    """Paired success comparison on the same starting scenes: difference, normal 95% interval, the discordant
    pairs (wins: only ``after`` succeeded; losses: only ``before``) and the exact two-sided McNemar p-value."""
    a, b = np.asarray(before, float), np.asarray(after, float)
    d = b - a
    n = len(d)
    m, se = float(d.mean()), float(d.std(ddof=1) / math.sqrt(n))
    wins, losses = int((d > 0).sum()), int((d < 0).sum())
    k, nn = min(wins, losses), wins + losses
    p = min(1.0, 2 * sum(math.comb(nn, i) for i in range(k + 1)) / 2 ** nn) if nn else 1.0
    return {"n": n, "before": int(a.sum()), "after": int(b.sum()), "diff": m, "lo": m - 1.96 * se,
            "hi": m + 1.96 * se, "wins": wins, "losses": losses, "p_mcnemar": p}
