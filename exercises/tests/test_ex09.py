import numpy as np

from behavior_course.attention.core import make_attn_mask


def test_mask(ex):
    m = ex('ex09_expert').prefix_suffix_mask(3, 2)
    ref = make_attn_mask(np.ones((1, 5), bool), np.array([0, 0, 0, 1, 0], bool))[0]
    assert np.array_equal(m, ref)
