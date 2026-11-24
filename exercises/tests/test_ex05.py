import numpy as np
import pytest


def test_cov(ex):
    assert ex("ex05_covariance").covariance_manual([1, 2, 3], [2, 4, 6]) == pytest.approx(4 / 3)


def test_corr_with_constant(ex):
    X = np.random.default_rng(0).normal(size=(100, 3)); X[:, 2] = 1.0
    C = ex("ex05_covariance").covariance_to_correlation(np.cov(X, rowvar=False))
    assert np.allclose(np.diag(C), 1) and np.allclose(C[2, :2], 0)
    assert C[0, 1] == pytest.approx(np.corrcoef(X[:, 0], X[:, 1])[0, 1])
