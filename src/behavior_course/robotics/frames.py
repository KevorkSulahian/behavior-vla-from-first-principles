"""Module 02 — coordinate frames, homogeneous transforms, a 2-link planar arm.

Status: TOY_ANALOGUE. R1Pro's real kinematics live in OmniGibson; these toys build the
intuition for "joint positions vs velocities", "absolute vs delta", and "which frame?".
"""

from __future__ import annotations

import numpy as np

from behavior_course.math.linalg import rotation_2d


def homogeneous_2d(theta: float, tx: float, ty: float) -> np.ndarray:
    """3x3 matrix T = [[R, t], [0, 1]] mapping child-frame points into the parent frame."""
    T = np.eye(3)
    T[:2, :2] = rotation_2d(theta)
    T[:2, 2] = [tx, ty]
    return T


def transform_points(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """pts: [N, 2] in child frame -> [N, 2] in parent frame."""
    pts = np.atleast_2d(pts)
    h = np.hstack([pts, np.ones((pts.shape[0], 1))])
    return (h @ T.T)[:, :2]


def invert_homogeneous_2d(T: np.ndarray) -> np.ndarray:
    """Inverse of [[R, t],[0,1]] is [[R^T, -R^T t],[0,1]] — cheaper and exact vs np.linalg.inv."""
    R, t = T[:2, :2], T[:2, 2]
    Ti = np.eye(3)
    Ti[:2, :2] = R.T
    Ti[:2, 2] = -R.T @ t
    return Ti


def two_link_fk(q1: float, q2: float, l1: float = 1.0, l2: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Forward kinematics: returns (elbow_xy, hand_xy) in the base frame."""
    elbow = np.array([l1 * np.cos(q1), l1 * np.sin(q1)])
    hand = elbow + np.array([l2 * np.cos(q1 + q2), l2 * np.sin(q1 + q2)])
    return elbow, hand


def two_link_jacobian(q1: float, q2: float, l1: float = 1.0, l2: float = 1.0) -> np.ndarray:
    """d(hand_xy)/d(q1, q2). Maps joint velocities to hand velocity."""
    s1, c1 = np.sin(q1), np.cos(q1)
    s12, c12 = np.sin(q1 + q2), np.cos(q1 + q2)
    return np.array([[-l1 * s1 - l2 * s12, -l2 * s12], [l1 * c1 + l2 * c12, l2 * c12]])


def base_velocity_to_world(v_base: np.ndarray, yaw: float) -> np.ndarray:
    """A base-frame velocity command (vx, vy) expressed in the world frame.

    R1Pro's base actions are velocities (dims 0:3) — they are commands in the robot's own
    frame, which is why they are NOT delta-converted against a world pose.
    """
    return rotation_2d(yaw) @ np.asarray(v_base, dtype=float)
