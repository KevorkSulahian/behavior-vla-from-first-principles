"""Cholesky ladder E0-E6 (see book chapter 06)."""
import numpy as np

# E0: what is the shape of the production Cholesky factor?  (rows, cols)
PRODUCTION_L_SHAPE = None  # TODO


def l11(a: float) -> float:
    """E1: first diagonal term of the 2x2 Cholesky factor."""
    raise NotImplementedError  # TODO


def sample_correlated_noise(L: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """E2: return [n, D] samples with covariance L L^T, using the production row form z @ L.T."""
    raise NotImplementedError  # TODO


def recovers_target(target: np.ndarray, n: int = 100_000, atol: float = 0.02) -> bool:
    """E3: factor target, sample, and check the empirical covariance."""
    raise NotImplementedError  # TODO


# E4: this matrix is NOT positive definite. Fix it with shrinkage beta=0.5 and return the factor.
BROKEN = np.array([[1.0, 0.99, 0.0], [0.99, 1.0, 0.99], [0.0, 0.99, 1.0]])


def fixed_factor() -> np.ndarray:
    raise NotImplementedError  # TODO


def synthetic_chunk_adjacent_corr(rho: float = 0.95, beta: float = 0.5, n: int = 20_000) -> float:
    """E6: Sigma = AR1(30, rho) kron I_23; sample with beta shrinkage; return the empirical
    corr between step 0 and step 1 of dim 0. (Expect beta * rho.)"""
    raise NotImplementedError  # TODO
