import numpy as np


def fit_bc(Phi: np.ndarray, Y: np.ndarray, ridge: float = 1e-6) -> np.ndarray:
    return np.linalg.solve(Phi.T @ Phi + ridge * np.eye(Phi.shape[1]), Phi.T @ Y)
