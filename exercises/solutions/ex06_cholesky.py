import numpy as np

from behavior_course.math.cholesky import correlated_chunk_noise, shrink, temporal_ar1_correlation

PRODUCTION_L_SHAPE = (960, 960)


def l11(a):
    return float(np.sqrt(a))


def sample_correlated_noise(L, n, rng):
    return rng.standard_normal((n, L.shape[0])) @ L.T


def recovers_target(target, n=100_000, atol=0.02):
    E = sample_correlated_noise(np.linalg.cholesky(target), n, np.random.default_rng(0))
    return bool(np.allclose(np.cov(E, rowvar=False), target, atol=atol))


BROKEN = np.array([[1.0, 0.99, 0.0], [0.99, 1.0, 0.99], [0.0, 0.99, 1.0]])


def fixed_factor():
    return np.linalg.cholesky(shrink(BROKEN, 0.5))


def synthetic_chunk_adjacent_corr(rho=0.95, beta=0.5, n=20_000):
    Sig = np.kron(temporal_ar1_correlation(30, rho), np.eye(23))
    eps = correlated_chunk_noise(Sig, 30, 23, n, beta=beta, rng=np.random.default_rng(0))
    return float(np.corrcoef(eps[:, 0, 0], eps[:, 1, 0])[0, 1])
