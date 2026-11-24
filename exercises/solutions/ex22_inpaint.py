import numpy as np
from scipy.linalg import solve


def correction_matrix(Sigma, O, U):
    """Sigma_UO Sigma_OO^-1 via a PD solve with ridge 1e-6*max(mean diag,1)."""
    S_OO = Sigma[np.ix_(O, O)]; S_UO = Sigma[np.ix_(U, O)]
    eps = 1e-6 * max(float(np.mean(np.diag(S_OO))), 1.0)
    return solve(S_OO + eps * np.eye(len(O)), S_UO.T, assume_a='pos').T
