import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from behavior_course.math import cholesky as CH
from behavior_course.math.linalg import is_positive_definite


@settings(max_examples=40, deadline=None)
@given(n=st.integers(2, 8), beta=st.floats(0.01, 0.99), seed=st.integers(0, 10_000))
def test_shrunk_correlation_is_spd_and_factorisable(n, beta, seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(max(n - 1, 1), n))  # fewer samples than dims -> singular estimate
    C = np.corrcoef(X, rowvar=False) if X.shape[0] > 1 else np.ones((n, n))
    C = np.nan_to_num(C, nan=0.0)
    np.fill_diagonal(C, 1.0)
    S = CH.shrink(C, beta)
    assert np.allclose(S, S.T)
    # Exact property: lambda_min(S) >= 1 - beta (C has eigenvalues >= 0). Hypothesis originally found
    # beta = 1 - 1e-16, where this margin is below float precision -> we test beta <= 0.99 (numerics lesson).
    assert np.linalg.eigvalsh(S).min() >= (1 - beta) - 1e-9
    if True:
        assert is_positive_definite(S)
        L = np.linalg.cholesky(S)
        assert np.allclose(L @ L.T, S, atol=1e-8)
        assert np.allclose(np.triu(L, 1), 0)


@settings(max_examples=30, deadline=None)
@given(rho=st.floats(-0.95, 0.99), h=st.integers(2, 30))
def test_ar1_correlation_is_valid(rho, h):
    C = CH.temporal_ar1_correlation(h, rho)
    assert np.allclose(np.diag(C), 1) and np.allclose(C, C.T)
    assert np.linalg.eigvalsh(C).min() > -1e-9
