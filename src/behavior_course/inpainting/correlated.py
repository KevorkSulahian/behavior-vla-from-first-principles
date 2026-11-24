"""Modules 21-23 — rolling chunks, correlation-aware inpainting, action compression.

NumPy re-implementation of the inference-time logic (VERIFIED_CODE @ ca556f74):
  * PiBehavior._precompute_correction_matrix    M = Sigma_UO Sigma_OO^-1 via PD solve + ridge
  * PiBehavior.sample_actions (step / apply_correlated_correction)
  * B1KPolicyWrapper._interpolate_actions / act (compression, velocity scaling, gripper check)
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import interp1d
from scipy.linalg import solve


def index_sets(n_keep: int, keep_dims: int, horizon: int, action_dim: int):
    """O = first n_keep timesteps x first keep_dims dims (flattened t-major), U = the rest."""
    O = np.array([t * action_dim + d for t in range(n_keep) for d in range(keep_dims)], int)
    Oset = set(O.tolist())
    U = np.array([i for i in range(horizon * action_dim) if i not in Oset], int)
    return O, U


def correction_matrix(Sigma: np.ndarray, O: np.ndarray, U: np.ndarray) -> np.ndarray:
    """Sigma_UO Sigma_OO^-1 with the production ridge eps = 1e-6 * max(mean diag, 1), PD solve."""
    S_OO = Sigma[np.ix_(O, O)]
    S_UO = Sigma[np.ix_(U, O)]
    eps = 1e-6 * max(float(np.mean(np.diag(S_OO))), 1.0)
    return solve(S_OO + eps * np.eye(len(O)), S_UO.T, assume_a="pos").T


def gaussian_conditional_mean(Sigma, O, U, x_O):
    """E[x_U | x_O] for a zero-mean Gaussian = Sigma_UO Sigma_OO^-1 x_O (the regression view)."""
    return correction_matrix(Sigma, O, U) @ x_O


def sample_with_inpainting(velocity_fn, noise, x0_O, O, U, M, num_steps=20, threshold=0.3,
                           max_correction=1.0):
    """Euler sampling (t: 1 -> 0) with the production inpainting step.

    noise: [B, H*D] flat initial noise (also provides the fixed z_O).  velocity_fn(x, t) -> v.
    After each Euler step, if t_new > threshold: hard-set x[O] = (1-t)x0_O + t z_O and add
    M @ delta_O to x[U] unless max|delta_U| > max_correction (then skip propagation).
    """
    dt = -1.0 / num_steps
    x, t = noise.copy(), 1.0
    z_O = noise[:, O]
    n_skipped = 0
    while t >= -dt / 2:
        x = x + dt * velocity_fn(x, t)
        t_new = t + dt
        if x0_O is not None and t_new > threshold:
            desired = (1 - t_new) * x0_O + t_new * z_O
            delta_O = desired - x[:, O]
            x[:, O] = desired
            if M is not None:
                delta_U = delta_O @ M.T
                if np.max(np.abs(delta_U)) <= max_correction:
                    x[:, U] += delta_U
                else:
                    n_skipped += 1
        t = t_new
    return x, n_skipped


def interpolate_actions(actions: np.ndarray, target_steps: int) -> np.ndarray:
    """Cubic interp1d along time, per dim (identical to the wrapper)."""
    src = np.linspace(0, len(actions) - 1, len(actions))
    dst = np.linspace(0, len(actions) - 1, target_steps)
    return np.stack([interp1d(src, actions[:, d], kind="cubic")(dst) for d in range(actions.shape[1])], 1)


def compress(actions: np.ndarray, n_exec: int = 26, n_steps: int = 20, base_dims=slice(0, 3)) -> np.ndarray:
    """26 predicted actions -> 20 executed steps; base velocities scaled by 26/20 = 1.3."""
    out = interpolate_actions(actions[:n_exec], n_steps)
    out[:, base_dims] *= n_exec / n_steps
    return out


def gripper_variation_high(actions, n_check=26, grippers=(14, 22), thr=0.2) -> bool:
    a = actions[:n_check]
    return any(a[:, g].max() - a[:, g].min() > thr for g in grippers)


def boundary_jump(prev_chunk_tail: np.ndarray, new_chunk_head: np.ndarray) -> float:
    """Discontinuity between consecutive executed chunks (Module 21 metric)."""
    return float(np.linalg.norm(prev_chunk_tail - new_chunk_head))


def jerk(traj: np.ndarray, dt: float = 1 / 30) -> np.ndarray:
    return np.diff(traj, n=3, axis=0) / dt**3
