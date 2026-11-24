import numpy as np


def invert_homogeneous_2d(T: np.ndarray) -> np.ndarray:
    """Inverse of [[R, t], [0, 1]] WITHOUT np.linalg.inv: [[R^T, -R^T t], [0, 1]]."""
    raise NotImplementedError  # TODO
