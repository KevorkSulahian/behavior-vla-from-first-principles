import numpy as np

from behavior_course.robotics import frames as F


def test_transform_and_inverse_roundtrip():
    T = F.homogeneous_2d(np.pi / 2, 1.0, 2.0)
    p = np.array([[1.0, 0.0]])
    q = F.transform_points(T, p)
    assert np.allclose(q, [[1.0, 3.0]])  # rotate (1,0)->(0,1), then translate
    assert np.allclose(F.transform_points(F.invert_homogeneous_2d(T), q), p)
    assert np.allclose(F.invert_homogeneous_2d(T), np.linalg.inv(T))


def test_two_link_fk_and_jacobian_fd():
    q = np.array([0.3, 0.7])
    _, h = F.two_link_fk(*q)
    assert np.isclose(np.linalg.norm(h), np.sqrt(2 + 2 * np.cos(0.7)))
    J = F.two_link_jacobian(*q)
    eps = 1e-6
    Jfd = np.stack([(F.two_link_fk(*(q + eps * e))[1] - h) / eps for e in np.eye(2)], axis=1)
    assert np.allclose(J, Jfd, atol=1e-5)


def test_base_velocity_frame():
    assert np.allclose(F.base_velocity_to_world([1.0, 0.0], np.pi / 2), [0.0, 1.0])
