"""Module 31 — challenge metrics, implemented independently from the official evaluator.

Documented definition (BEHAVIOR-1K docs/challenge/evaluation.md; paper §8.2.1):
  episode partial success q_e = satisfied goal predicates / total goal predicates (at episode end)
EXECUTED definition (OmniGibson/omnigibson/metrics/task_metric.py @ 684a8305, claim C-METRIC-004):
  q_e = 1 if task success else max over goal groundings g of
        #(predicates in g that were FALSE at start and TRUE at end) / |g|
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


def episode_q_official(initial: list[list[bool]], final: list[list[bool]], success: bool) -> float:
    """Exact re-implementation of TaskMetric.end_callback. initial/final: per grounding option, per predicate."""
    if success:
        return 1.0
    return max(sum(int((not i) and f) for i, f in zip(opt_i, opt_f, strict=True)) / len(opt_i)
               for opt_i, opt_f in zip(initial, final, strict=True))


def episode_q_documented(final_one_option: list[bool]) -> float:
    """The simplified documented formula (satisfied / total) for a single grounding."""
    return sum(final_one_option) / len(final_one_option)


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


def wilson_ci(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion. Better than p±z·se at small n or p near 0/1
    (e.g. 100/100 successes gives (0.963, 1.0), not the meaningless (1.0, 1.0))."""
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / den
    return (max(0.0, centre - half), min(1.0, centre + half))
