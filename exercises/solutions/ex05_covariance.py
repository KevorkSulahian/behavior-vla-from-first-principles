import numpy as np


def covariance_manual(x, y):
    mx, my = sum(x) / len(x), sum(y) / len(y)
    return sum((a - mx) * (b - my) for a, b in zip(x, y, strict=True)) / len(x)


def covariance_to_correlation(cov):
    cov = np.asarray(cov, float)
    d = np.diag(cov).copy()
    const = d < 1e-10
    d[const] = 1.0
    C = cov / np.sqrt(np.outer(d, d))
    C[const, :] = 0
    C[:, const] = 0
    np.fill_diagonal(C, 1.0)
    return C
