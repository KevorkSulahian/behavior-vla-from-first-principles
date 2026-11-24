"""Module 03 — behaviour cloning in a 2-D world, and how it breaks off-distribution.

Status: TOY_ANALOGUE for the paper's failure-analysis observation (Sec. 9.2.2) and the
transcript's explanation (~28:14) that demonstrations contain almost no recovery data.

Environment: a point robot at p in R^2 must reach the goal g = (1, 0). The "expert" walks
along the x-axis toward the goal. Its demonstrations therefore only ever visit y ~ 0.
A policy fitted to those demos has never seen y != 0, so a small push off the line makes
it extrapolate — the compounding-error / covariate-shift story in miniature.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GOAL = np.array([1.0, 0.0])


def expert_action(p: np.ndarray, speed: float = 0.05) -> np.ndarray:
    """Step straight toward the goal (an expert that would recover — if we ever recorded it)."""
    d = GOAL - p
    n = np.linalg.norm(d)
    return d if n < speed else speed * d / n


def collect_demos(n_demos: int, rng: np.random.Generator, y_noise: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Demonstrations start on the line y~0 (like idealised, rolled-back teleop data)."""
    X, Y = [], []
    for _ in range(n_demos):
        p = np.array([rng.uniform(-1.0, 0.0), rng.normal(0, y_noise)])
        for _ in range(60):
            a = expert_action(p)
            X.append(p.copy())
            Y.append(a)
            p = p + a
    return np.array(X), np.array(Y)


def features(P: np.ndarray) -> np.ndarray:
    """Quadratic features [1, x, y, x^2, xy, y^2] — enough capacity to overfit the line."""
    x, y = P[:, 0], P[:, 1]
    return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=1)


@dataclass
class LinearBCPolicy:
    W: np.ndarray  # [6, 2]

    @classmethod
    def fit(cls, X: np.ndarray, Y: np.ndarray, ridge: float = 1e-6) -> LinearBCPolicy:
        F = features(X)
        W = np.linalg.solve(F.T @ F + ridge * np.eye(F.shape[1]), F.T @ Y)
        return cls(W)

    def __call__(self, p: np.ndarray) -> np.ndarray:
        return (features(p[None]) @ self.W)[0]


def rollout(policy, p0: np.ndarray, steps: int = 80, push_at: int | None = None,
            push: np.ndarray | None = None) -> np.ndarray:
    """Closed-loop rollout; optionally apply an external push (an unrecorded perturbation)."""
    p = np.array(p0, dtype=float)
    traj = [p.copy()]
    for t in range(steps):
        if push_at is not None and t == push_at:
            p = p + push
        p = p + policy(p)
        traj.append(p.copy())
    return np.array(traj)


def final_distance(traj: np.ndarray) -> float:
    return float(np.linalg.norm(traj[-1] - GOAL))
