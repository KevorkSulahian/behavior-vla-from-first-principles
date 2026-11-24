"""Module 05 — hand example from the lesson: x=[1,2,3], y=[2,4,6]."""
import numpy as np
import pytest

from behavior_course.math import stats as S


def test_hand_example_matches_lesson():
    x, y = [1, 2, 3], [2, 4, 6]
    assert S.mean_manual(x) == 2 and S.mean_manual(y) == 4
    # deviations (-1,0,1)·(-2,0,2) = 2+0+2 = 4 ; /3 population, /2 sample
    assert S.covariance_manual(x, y) == pytest.approx(4 / 3)
    assert S.covariance_manual(x, y, ddof=1) == pytest.approx(2.0)
    assert S.correlation_manual(x, y) == pytest.approx(1.0)


def test_matches_numpy():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 4))
    assert np.allclose(S.covariance_matrix(X), np.cov(X, rowvar=False))
    a, b = X[:, 0].tolist(), X[:, 1].tolist()
    assert S.correlation_manual(a, b) == pytest.approx(np.corrcoef(a, b)[0, 1])


def test_correlation_constant_dims_become_identity():
    X = np.random.default_rng(1).normal(size=(200, 3))
    X[:, 1] = 5.0
    C = S.covariance_to_correlation(np.cov(X, rowvar=False))
    assert np.allclose(np.diag(C), 1)
    assert np.allclose(C[1, [0, 2]], 0) and np.allclose(C[[0, 2], 1], 0)


def test_constant_variable_raises():
    with pytest.raises(ValueError):
        S.correlation_manual([1, 1, 1], [1, 2, 3])
