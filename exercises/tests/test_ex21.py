import numpy as np


def test_j(ex):
    c = [np.zeros((3, 2)), np.ones((3, 2))]
    assert np.isclose(ex('ex21_jump').boundary_jumps(c)[0], np.sqrt(2))
