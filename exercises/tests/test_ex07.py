import numpy as np


def test_grad(ex):
    g = ex('ex07_grad').numerical_grad(lambda x: (x ** 2).sum() + 3 * x[0], [1.0, -2.0])
    assert np.allclose(g, [5.0, -4.0], atol=1e-6)
