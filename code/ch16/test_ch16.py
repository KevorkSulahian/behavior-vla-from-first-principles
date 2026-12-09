"""Tests for chapter 16 (minivla.ch16): closures, the closure table and the retry rule. None needs the LIBERO data."""
import numpy as np

from minivla.ch16 import closure_table, gripper_closures, gripper_opening, gripper_retry_rule


def _data():
    # two episodes of 8 frames; episode 0 grasps twice (the first one on nothing), episode 1 once
    close = np.array([0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0], dtype=float) * 2 - 1
    opening = np.array([.08, .01, .001, .08, .02, .02, .02, .08, .08, .08, .03, .03, .03, .03, .08, .08])
    state = np.zeros((16, 8))
    state[:, 6], state[:, 7] = opening / 2, -opening / 2
    action = np.zeros((16, 7))
    action[:, 6] = close
    return {"action": action, "state": state, "episode": np.repeat([0, 1], 8), "task": np.repeat([3, 5], 8),
            "frame": np.tile(np.arange(8), 2)}


def test_closures_are_found_with_their_tightest_opening():
    d = _data()
    assert np.allclose(gripper_opening(d)[:3], [.08, .01, .001])
    c = gripper_closures(d)
    assert [(x["episode"], x["first"], x["last"], x["number"]) for x in c] == [(0, 1, 2, 1), (0, 4, 6, 2), (1, 10, 13, 1)]
    assert np.isclose(c[0]["min_opening"], 0.001) and np.isclose(c[2]["min_opening"], 0.03)


def test_table_counts_closed_frames_per_task_and_stage():
    d = _data()
    stages = d["frame"] * 2 // 8                                    # two equal-time stages
    table = closure_table(d, stages, episodes=[0, 1], n_tasks=6)
    assert np.isclose(table[3, 0], 2 / 4) and np.isclose(table[3, 1], 3 / 4) and np.isclose(table[5, 0], 2 / 4)
    assert np.isnan(table[0]).all()                                 # tasks with no frames stay unknown


def test_rule_fires_only_when_closed_tightly_and_the_table_or_width_says_so():
    table = np.array([[0.0, 0.5]])
    chunk = np.ones((4, 7))
    out, fired = gripper_retry_rule(0, 0, 0.001, chunk, table, closed_below=0.0025)
    assert fired and (out[:, 6] == -1).all() and (chunk[:, 6] == 1).all()          # the input is not modified
    assert not gripper_retry_rule(0, 1, 0.001, chunk, table, 0.0025)[1]             # closing is normal in stage 1
    assert gripper_retry_rule(0, 1, 0.001, chunk, table, 0.0025, use_table=False)[1]
    assert not gripper_retry_rule(0, 0, 0.01, chunk, table, 0.0025)[1]              # holding something
