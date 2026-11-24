import numpy as np


def test_lookup(ex):
    E = np.arange(12.0).reshape(4, 3)
    assert np.allclose(ex('ex13_taskemb').lookup_via_onehot(E, 2), E[2])
