import numpy as np

from behavior_course.robotics import imitation as IM


def test_fit_matches_reference(ex):
    X, Y = IM.collect_demos(10, np.random.default_rng(0))
    W = ex("ex03_bc").fit_bc(IM.features(X), Y)
    assert np.allclose(W, IM.LinearBCPolicy.fit(X, Y).W)
