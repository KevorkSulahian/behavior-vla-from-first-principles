import numpy as np

from behavior_course.inpainting.correlated import compress as ref


def test_c(ex):
    a = np.random.default_rng(0).normal(size=(30, 23))
    assert np.allclose(ex('ex23_compress').compress(a), ref(a))
