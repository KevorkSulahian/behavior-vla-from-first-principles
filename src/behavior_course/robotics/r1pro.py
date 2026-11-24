"""Module 01 — the R1Pro 23-D action/state contract, transcribed from PINNED code.

Never edit these tables from memory. Each constant cites the pinned file it was read from;
tests/regression/test_r1pro_contract.py re-derives them from the pinned sources when the
clone is present and fails on any drift.

Pinned revisions (research/snapshots/2025-solution-version.txt):
  winning repo  ca556f74a455cef7987a2be4537b5ac85cc56dd7
  BEHAVIOR-1K   684a83050ddd398de231e6aa7fc605bc34458d4b
"""

from __future__ import annotations

from dataclasses import dataclass

# Source: BEHAVIOR-1K/OmniGibson/omnigibson/learning/utils/eval_utils.py::ACTION_QPOS_INDICES["R1Pro"]
ACTION_GROUPS: dict[str, tuple[int, int]] = {
    "base": (0, 3),
    "torso": (3, 7),
    "left_arm": (7, 14),
    "left_gripper": (14, 15),
    "right_arm": (15, 22),
    "right_gripper": (22, 23),
}
ACTION_DIM = 23
MODEL_ACTION_DIM = 32  # PiBehaviorConfig.action_dim — actions/state are zero-padded 23 -> 32
ACTION_HORIZON = 30  # PiBehaviorConfig.action_horizon

# Per-dimension names. Group membership is verified; the semantic labels for base
# (vel x / vel y / yaw-rate) follow the loss names in pi_behavior.py::compute_detailed_loss
# ("action_loss_base_vel_x/_y/_z").
DIM_NAMES: list[str] = (
    ["base_vel_x", "base_vel_y", "base_vel_z(yaw)"]
    + [f"torso_{i}" for i in range(4)]
    + [f"left_arm_{i}" for i in range(7)]
    + ["left_gripper"]
    + [f"right_arm_{i}" for i in range(7)]
    + ["right_gripper"]
)

# Source: src/b1k/training/config.py::LeRobotB1KDataConfig.create with use_delta_joint_actions=True
#   _transforms.make_bool_mask(-3, 3, -1, 7, -1, 7, -1)
DELTA_MASK_SPEC = (-3, 3, -1, 7, -1, 7, -1)

# Source: training config pi_behavior_b1k_fast: fast_encoded_dims="0:6,7:23"
FAST_ENCODED_RANGES = ((0, 6), (7, 23))

# Source: src/b1k/models/pi_behavior_config.py::TASK_NUM_STAGES (index = task id)
TASK_NUM_STAGES = (
    5, 6, 15, 15, 14, 12, 9, 15, 10, 15,
    7, 13, 10, 15, 15, 15, 15, 11, 13, 12,
    14, 15, 9, 15, 15, 15, 15, 15, 15, 15,
    11, 10, 10, 13, 5, 5, 14, 6, 8, 10,
    5, 15, 8, 15, 12, 11, 9, 14, 15, 15,
)


def make_bool_mask(*dims: int) -> tuple[bool, ...]:
    """Re-implementation of openpi.transforms.make_bool_mask (openpi @ 01177e02).

    Positive n -> n Trues, negative n -> n Falses.
    """
    out: list[bool] = []
    for d in dims:
        out.extend([d > 0] * abs(d))
    return tuple(out)


DELTA_MASK = make_bool_mask(*DELTA_MASK_SPEC)


@dataclass(frozen=True)
class DimInfo:
    index: int
    name: str
    group: str
    is_delta: bool
    fast_encoded: bool


def action_table() -> list[DimInfo]:
    """Rows for the 23-D action table in book/chapters/01-behavior-r1pro.qmd."""
    rows = []
    fast = {i for a, b in FAST_ENCODED_RANGES for i in range(a, b)}
    for i in range(ACTION_DIM):
        group = next(g for g, (a, b) in ACTION_GROUPS.items() if a <= i < b)
        rows.append(DimInfo(i, DIM_NAMES[i], group, DELTA_MASK[i], i in fast))
    return rows


def to_delta(actions, state, mask=DELTA_MASK):
    """a_delta = a_abs - q_current on masked dims (openpi DeltaActions semantics).

    actions: [H, 23] absolute; state: [23]. Every timestep in the chunk subtracts the SAME
    current state (paper Eq. 4; compute_norm_stats.py chunk loop).
    """
    import numpy as np

    actions = np.asarray(actions, dtype=float).copy()
    m = np.asarray(mask, dtype=bool)
    actions[..., m] -= np.asarray(state, dtype=float)[m]
    return actions


def to_absolute(delta_actions, state, mask=DELTA_MASK):
    import numpy as np

    out = np.asarray(delta_actions, dtype=float).copy()
    m = np.asarray(mask, dtype=bool)
    out[..., m] += np.asarray(state, dtype=float)[m]
    return out


def gripper_width_to_action(raw_width_sum: float, max_width: float = 0.1) -> float:
    """State-side gripper normalisation from b1k_policy.extract_state_from_proprio:
    sum of both finger positions in [0, 0.1] m  ->  [-1, 1]  (-1 closed, +1 open)."""
    return 2.0 * (raw_width_sum / max_width) - 1.0
