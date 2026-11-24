import numpy as np

from behavior_course.robotics.frames import homogeneous_2d


def test_inverse(ex):
    T = homogeneous_2d(0.4, 1.0, -2.0)
    assert np.allclose(ex("ex02_frames").invert_homogeneous_2d(T) @ T, np.eye(3))
