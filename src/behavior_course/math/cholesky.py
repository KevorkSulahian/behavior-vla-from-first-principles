"""Module 06 — Cholesky factorisation and correlated Gaussian sampling.

Teaching implementations (loops) + NumPy + PyTorch versions. The production counterpart is
PiBehavior.load_correlation_matrix / generate_correlated_noise in
historical/upstream/behavior-1k-solution/src/b1k/models/pi_behavior.py (claims C-CORR-003..005).

Production facts mirrored here (VERIFIED_CODE @ ca556f74):
  * shrinkage   Sigma_reg = beta * Sigma + (1 - beta) * I,  beta = 0.5
  * factor      L_reg = cholesky(Sigma_reg)
  * sample      eps_flat = z @ L_reg.T  with z ~ N(0, I)   (row-vector form of eps = L z)
"""

from __future__ import annotations

import math

import numpy as np


def cholesky_2x2_by_hand(a: float, b: float, c: float) -> np.ndarray:
    """Factor [[a, b], [b, c]] = L L^T with L = [[l11, 0], [l21, l22]].

    l11 = sqrt(a); l21 = b / l11; l22 = sqrt(c - l21^2).
    Requires a > 0 and a*c - b^2 > 0 (positive definite).
    """
    if a <= 0 or a * c - b * b <= 0:
        raise ValueError("matrix is not positive definite")
    l11 = math.sqrt(a)
    l21 = b / l11
    l22 = math.sqrt(c - l21 * l21)
    return np.array([[l11, 0.0], [l21, l22]])


def cholesky_manual(S: np.ndarray) -> np.ndarray:
    """Cholesky–Banachiewicz, row by row. O(n^3); fine for teaching sizes (<= ~100)."""
    S = np.asarray(S, dtype=float)
    n = S.shape[0]
    L = np.zeros_like(S)
    for i in range(n):
        for j in range(i + 1):
            s = sum(L[i, k] * L[j, k] for k in range(j))
            if i == j:
                v = S[i, i] - s
                if v <= 0:
                    raise ValueError(f"not positive definite (pivot {i} = {v:.3e})")
                L[i, j] = math.sqrt(v)
            else:
                L[i, j] = (S[i, j] - s) / L[j, j]
    return L


def shrink(Sigma: np.ndarray, beta: float) -> np.ndarray:
    """Sigma_reg = beta * Sigma + (1 - beta) * I.  beta=1 -> no shrinkage, beta=0 -> identity."""
    if not 0.0 <= beta <= 1.0:
        raise ValueError("beta must be in [0, 1]")
    Sigma = np.asarray(Sigma, dtype=float)
    return beta * Sigma + (1.0 - beta) * np.eye(Sigma.shape[0])


def sample_correlated_noise(
    L: np.ndarray, n: int, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Draw n samples eps ~ N(0, L L^T). Returns [n, D]. Uses the production row-vector form."""
    rng = rng or np.random.default_rng()
    z = rng.standard_normal((n, L.shape[0]))
    return z @ L.T


def sample_correlated_noise_torch(L, n: int, generator=None):
    """PyTorch twin of sample_correlated_noise. L: torch.Tensor [D, D]."""
    import torch

    z = torch.randn(n, L.shape[0], generator=generator, dtype=L.dtype)
    return z @ L.T


def correlated_chunk_noise(
    Sigma: np.ndarray, horizon: int, action_dim: int, n: int, beta: float = 0.5,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Production-shaped helper: shrink, factor, sample, reshape to [n, horizon, action_dim]."""
    if Sigma.shape != (horizon * action_dim, horizon * action_dim):
        raise ValueError(f"Sigma must be {(horizon * action_dim,) * 2}, got {Sigma.shape}")
    L = np.linalg.cholesky(shrink(Sigma, beta))
    return sample_correlated_noise(L, n, rng).reshape(n, horizon, action_dim)


def temporal_ar1_correlation(horizon: int, rho: float) -> np.ndarray:
    """Corr[i, j] = rho^|i-j| — a simple model of 'neighbouring timesteps move together'.

    Used to build SYNTHETIC 30-step chunks (Module 06 capstone, Module 17 Part 1).
    """
    idx = np.arange(horizon)
    return rho ** np.abs(idx[:, None] - idx[None, :])
