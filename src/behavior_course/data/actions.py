"""Module 12 — action chunks, delta actions, per-timestamp normalisation.

Mirrors (VERIFIED_CODE @ ca556f74):
  * scripts/compute_norm_stats.py::process_episode_file   chunk construction (same state for whole chunk)
  * src/b1k/transforms_normalize.py::NormalizeWithPerTimestamp._normalize    (x-mu)/(sigma+1e-6)
"""

from __future__ import annotations

import numpy as np

from behavior_course.robotics.r1pro import DELTA_MASK


def make_delta_chunks(states: np.ndarray, actions: np.ndarray, horizon: int, mask=DELTA_MASK) -> np.ndarray:
    """states [T, D], actions [T, D] absolute -> chunks [T-H+1, H, D] in delta space.
    Every step of chunk i subtracts states[i] on masked dims."""
    m = np.asarray(mask, bool)[: actions.shape[1]]
    out = []
    for i in range(len(states) - horizon + 1):
        c = actions[i:i + horizon].copy()
        c[:, m] -= states[i, m]
        out.append(c)
    return np.array(out)


def per_timestamp_stats(chunks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """chunks [N, H, D] -> mean, std of shape [H, D] (np.std, population, like production)."""
    return chunks.mean(axis=0), chunks.std(axis=0)


def normalize(x, mean, std):
    return (x - mean) / (std + 1e-6)


def unnormalize(x, mean, std):
    return x * (std + 1e-6) + mean


def global_quantile_normalize(x, q01, q99):
    """FAST's re-normalisation: clip to [q01, q99] then map to [-1, 1] (TokenizeFASTActions)."""
    x = np.clip(x, q01, q99)
    return 2.0 * (x - q01) / np.maximum(q99 - q01, 1e-6) - 1.0


def random_walk_demo(T: int, D: int, rng: np.random.Generator, step: float = 0.02):
    """SYNTHETIC joint trajectory: actions are the next state (position control)."""
    q = np.cumsum(step * rng.standard_normal((T + 1, D)), axis=0)
    return q[:-1], q[1:]
