import numpy as np


def invert_homogeneous_2d(T: np.ndarray) -> np.ndarray:
    R, t = T[:2, :2], T[:2, 2]
    Ti = np.eye(3)
    Ti[:2, :2] = R.T
    Ti[:2, 2] = -R.T @ t
    return Ti
