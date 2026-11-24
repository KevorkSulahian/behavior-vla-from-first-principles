"""Module 31 — challenge metrics, implemented independently from the official evaluator.

Definitions (VERIFIED_PRIMARY_DOC, BEHAVIOR-1K docs/challenge/evaluation.md; paper §8.2.1):
  episode partial success q_e = satisfied goal predicates / total goal predicates (at episode end)
  task score              = mean_e q_e      (10 episodes per task in the protocol)
  q_score                 = mean over tasks of task score
  binary success          = 1[q_e == 1]
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np


def episode_q(satisfied: int, total: int) -> float:
    if total <= 0:
        raise ValueError("total predicates must be > 0")
    return satisfied / total


def q_score(episodes: list[dict]) -> dict:
    """episodes: [{'task': name, 'satisfied': k, 'total': n}, ...] -> per-task and overall."""
    per = defaultdict(list)
    for e in episodes:
        per[e["task"]].append(episode_q(e["satisfied"], e["total"]))
    task_q = {t: float(np.mean(v)) for t, v in per.items()}
    task_bin = {t: float(np.mean([q == 1.0 for q in v])) for t, v in per.items()}
    return {"q_score": float(np.mean(list(task_q.values()))),
            "binary_success": float(np.mean(list(task_bin.values()))),
            "per_task_q": task_q, "per_task_binary": task_bin}


def bootstrap_ci(values, n_boot=10_000, alpha=0.05, seed=0):
    rng = np.random.default_rng(seed)
    v = np.asarray(values, float)
    means = rng.choice(v, (n_boot, len(v)), replace=True).mean(1)
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_difference(a, b, **kw):
    """Paired bootstrap CI of mean(a - b) for matched instances/seeds (Module 33)."""
    return bootstrap_ci(np.asarray(a, float) - np.asarray(b, float), **kw)
