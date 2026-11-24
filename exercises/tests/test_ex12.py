import numpy as np

from behavior_course.data import actions as A
from behavior_course.robotics.r1pro import DELTA_MASK


def test_chunks(ex):
    s, a = A.random_walk_demo(40, 23, np.random.default_rng(1))
    assert np.allclose(ex('ex12_chunks').make_delta_chunks(s, a, 30, DELTA_MASK), A.make_delta_chunks(s, a, 30))
