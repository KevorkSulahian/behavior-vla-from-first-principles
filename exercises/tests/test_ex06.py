import numpy as np
import pytest


def test_ladder(ex):
    m = ex("ex06_cholesky")
    assert m.PRODUCTION_L_SHAPE == (960, 960)
    assert m.l11(4.0) == 2.0
    L = np.linalg.cholesky([[1.0, 0.5], [0.5, 1.0]])
    assert m.sample_correlated_noise(L, 5, np.random.default_rng(0)).shape == (5, 2)
    assert m.recovers_target(np.array([[1.0, 0.8, 0.3], [0.8, 1.0, 0.5], [0.3, 0.5, 1.0]]))
    Lf = m.fixed_factor()
    assert np.allclose(np.triu(Lf, 1), 0)
    assert m.synthetic_chunk_adjacent_corr() == pytest.approx(0.475, abs=0.02)
