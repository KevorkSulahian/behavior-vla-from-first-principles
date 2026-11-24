import numpy as np


def test_q(ex):
    f = ex('ex11_fast').quantile_normalize
    assert np.allclose(f(np.array([-5, 0, 0.5, 5.0]), 0.0, 1.0), [-1, -1, 0, 1])
