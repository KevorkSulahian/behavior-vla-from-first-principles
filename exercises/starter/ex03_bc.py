import numpy as np


def fit_bc(Phi: np.ndarray, Y: np.ndarray, ridge: float = 1e-6) -> np.ndarray:
    """Ridge least squares: W = (Phi^T Phi + ridge I)^-1 Phi^T Y. Use np.linalg.solve."""
    raise NotImplementedError  # TODO
