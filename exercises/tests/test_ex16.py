import numpy as np


def test_fix(ex):
    s = np.zeros(23); s[14] = -1; a = np.ones((30, 23))
    o = ex('ex16_gripper').always_open_fix(s, a, 14)
    assert np.all(o[:, 14] == 1) and np.allclose(o[:, :14], 0)
    assert ex('ex16_gripper').always_open_fix(np.zeros(23), a, 14) is a
