import numpy as np


def covariance_manual(x: list[float], y: list[float]) -> float:
    """Population covariance (divide by n)."""
    raise NotImplementedError  # TODO


def covariance_to_correlation(cov: np.ndarray) -> np.ndarray:
    """C_ij = S_ij / sqrt(S_ii S_jj); zero-variance dims -> identity row/col (like compute_norm_stats.py)."""
    raise NotImplementedError  # TODO
