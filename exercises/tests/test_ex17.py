import numpy as np


def test_sc(ex):
    r = np.random.default_rng(0); a = np.repeat(r.normal(size=(2000, 1)), 30, 1)
    e_w = ex('ex17_shortcut').shortcut_error(a, r.normal(size=(2000, 30)), 0.5)
    e_c = ex('ex17_shortcut').shortcut_error(a, np.repeat(r.normal(size=(2000, 1)), 30, 1), 0.5)
    assert e_w < 0.05 and e_c > 0.8
