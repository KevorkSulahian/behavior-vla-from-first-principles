"""Claim C-TOY-002: covariate shift in a 2-D BC toy."""
import numpy as np

from behavior_course.robotics import imitation as IM


def test_bc_tracks_expert_on_distribution_but_not_after_push():
    rng = np.random.default_rng(0)
    X, Y = IM.collect_demos(30, rng, y_noise=0.0)
    pi = IM.LinearBCPolicy.fit(X, Y)
    clean = IM.rollout(pi, [-0.8, 0.0])
    assert IM.final_distance(clean) < 0.1
    push = np.array([0.0, 0.4])
    pushed_bc = IM.rollout(pi, [-0.8, 0.0], push_at=5, push=push)
    pushed_expert = IM.rollout(IM.expert_action, [-0.8, 0.0], push_at=5, push=push)
    assert IM.final_distance(pushed_expert) < 0.1
    assert IM.final_distance(pushed_bc) > 0.3  # never learned to come back


def test_small_demo_noise_teaches_partial_recovery():
    rng = np.random.default_rng(0)
    pi = IM.LinearBCPolicy.fit(*IM.collect_demos(30, rng, y_noise=0.3))
    d = IM.final_distance(IM.rollout(pi, [-0.8, 0.0], push_at=5, push=np.array([0.0, 0.4])))
    assert d < 0.3
