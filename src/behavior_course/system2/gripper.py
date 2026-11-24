"""Module 16 — gripper-retry heuristic (TOY_ANALOGUE state machine + loader for the real rules).

The production rules live in src/b1k/shared/correction_rules.py, which depends only on numpy and
logging, so the historical file can be loaded directly (`load_production_rules`) — no copy needed.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

UPSTREAM = Path(__file__).resolve().parents[3] / "historical/upstream/behavior-1k-solution"


def load_production_rules(upstream: Path = UPSTREAM):
    """Import the pinned correction_rules.py as a module (pure numpy)."""
    path = upstream / "src/b1k/shared/correction_rules.py"
    spec = importlib.util.spec_from_file_location("b1k_correction_rules", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def derive_closure_table(stage_seq: np.ndarray, gripper_seq: np.ndarray, closed_thr: float = -0.98):
    """Data-driven version of the rule as SPOKEN (transcript 28:42): the set of stages in which the
    gripper was ever closed in demonstrations. Production instead ships static tables (C-GRIP-001)."""
    return sorted({int(s) for s, g in zip(stage_seq, gripper_seq, strict=True) if g < closed_thr})


class GraspRetryToy:
    """1-D toy: a grasp succeeds with prob p. A failed grasp leaves the gripper fully closed on
    nothing. A demo-only policy never reopens (no recovery data); the heuristic reopens when the
    gripper is closed in a stage where demos never had it closed -> retry."""

    def __init__(self, p_success: float, rng: np.random.Generator):
        self.p, self.rng = p_success, rng

    def episode(self, use_retry: bool, max_attempts: int = 5) -> bool:
        for _ in range(max_attempts if use_retry else 1):
            if self.rng.random() < self.p:
                return True
        return False

    def success_rate(self, use_retry: bool, n: int = 10_000) -> float:
        return float(np.mean([self.episode(use_retry) for _ in range(n)]))
