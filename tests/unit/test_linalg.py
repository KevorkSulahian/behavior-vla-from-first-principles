import numpy as np
import pytest

from behavior_course.math import linalg as LA


def test_matmul_manual_hand_example():
    A = [[1, 2], [3, 4]]
    B = [[5, 6], [7, 8]]
    assert LA.matmul_manual(A, B) == [[19, 22], [43, 50]]


def test_matmul_shape_error():
    with pytest.raises(ValueError):
        LA.matmul_manual([[1, 2, 3]], [[1, 2]])


def test_trace_matches_numpy():
    rng = np.random.default_rng(0)
    A, B = rng.normal(size=(2, 3)), rng.normal(size=(3, 4))
    C = A @ B
    for s in LA.matmul_trace(A, B):
        assert s["value"] == pytest.approx(C[s["i"], s["j"]])


def test_pd_checks():
    assert LA.is_positive_definite(np.array([[2.0, 1.0], [1.0, 2.0]]))
    assert not LA.is_positive_definite(np.array([[1.0, 2.0], [2.0, 1.0]]))  # eig -1
    assert not LA.is_positive_definite(np.array([[1.0, 2.0], [0.0, 1.0]]))  # not symmetric


def test_rotation_is_orthonormal():
    R = LA.rotation_2d(0.7)
    assert np.allclose(R.T @ R, np.eye(2)) and np.isclose(np.linalg.det(R), 1)
