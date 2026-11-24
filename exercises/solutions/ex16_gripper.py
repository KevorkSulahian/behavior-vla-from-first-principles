import numpy as np


def always_open_fix(state, actions, side_idx, closed_thr=-0.98):
    """If state[side_idx] < thr: return tile(state) with that gripper set to 1.0, else actions."""
    if state[side_idx] < closed_thr:
        out = np.tile(state, (actions.shape[0], 1)); out[:, side_idx] = 1.0
        return out
    return actions
