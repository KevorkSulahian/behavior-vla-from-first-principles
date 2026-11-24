"""Module 05 — probability, covariance, correlation, written to be read.

Every function here is a TEACHING implementation. Loops are intentional: they mirror
the hand computation in book/chapters/05-probability-covariance.qmd. Vectorised NumPy
equivalents are provided alongside so learners can check one against the other.

Status: TOY_ANALOGUE (pure math; the production counterpart is
historical/upstream/behavior-1k-solution/scripts/compute_norm_stats.py::aggregate_episode_stats,
which uses np.cov on standardised, flattened action chunks).
"""

from __future__ import annotations

import numpy as np


def mean_manual(x: list[float]) -> float:
    """Sum the values, divide by how many there are."""
    total = 0.0
    for v in x:
        total += v
    return total / len(x)


def covariance_manual(x: list[float], y: list[float], ddof: int = 0) -> float:
    """Average product of deviations from the mean.

    ddof=0 -> population covariance (divide by n). ddof=1 -> sample covariance (n-1),
    which is what np.cov uses by default.
    """
    if len(x) != len(y):
        raise ValueError("x and y must have the same length")
    mx, my = mean_manual(x), mean_manual(y)
    acc = 0.0
    for xi, yi in zip(x, y, strict=True):
        acc += (xi - mx) * (yi - my)
    return acc / (len(x) - ddof)


def variance_manual(x: list[float], ddof: int = 0) -> float:
    """Variance is covariance of a variable with itself."""
    return covariance_manual(x, x, ddof=ddof)


def correlation_manual(x: list[float], y: list[float]) -> float:
    """Covariance divided by the product of standard deviations. Unitless, in [-1, 1]."""
    sx = variance_manual(x) ** 0.5
    sy = variance_manual(y) ** 0.5
    if sx == 0 or sy == 0:
        raise ValueError("correlation undefined for a constant variable")
    return covariance_manual(x, y) / (sx * sy)


def covariance_matrix(samples: np.ndarray, ddof: int = 1) -> np.ndarray:
    """samples: [N, D] -> [D, D]. Equivalent to np.cov(samples, rowvar=False, ddof=ddof)."""
    samples = np.asarray(samples, dtype=float)
    centred = samples - samples.mean(axis=0, keepdims=True)
    return centred.T @ centred / (samples.shape[0] - ddof)


def covariance_to_correlation(cov: np.ndarray, const_tol: float = 1e-10) -> np.ndarray:
    """Divide each entry by sqrt(var_i * var_j).

    Constant dimensions (variance ~ 0) get an identity row/column. This mirrors the
    production treatment of padded / zero-variance action dims in compute_norm_stats.py
    (VERIFIED_CODE, claim C-CORR-002).
    """
    cov = np.asarray(cov, dtype=float)
    d = np.diag(cov).copy()
    const = d < const_tol
    d_safe = np.where(const, 1.0, d)
    corr = cov / np.sqrt(np.outer(d_safe, d_safe))
    corr[const, :] = 0.0
    corr[:, const] = 0.0
    np.fill_diagonal(corr, 1.0)
    return corr


def gaussian_pdf_2d(x: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Density of a 2-D Gaussian evaluated at points x: [..., 2]."""
    x = np.asarray(x, dtype=float)
    diff = x - mean
    inv = np.linalg.inv(cov)
    det = np.linalg.det(cov)
    expo = -0.5 * np.einsum("...i,ij,...j->...", diff, inv, diff)
    return np.exp(expo) / (2 * np.pi * np.sqrt(det))
