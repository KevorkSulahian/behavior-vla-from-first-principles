"""Claims C-ACT-001, C-ENV-003, C-STAGE-001."""
import numpy as np

from behavior_course.robotics import r1pro as R


def test_delta_mask_layout():
    m = R.DELTA_MASK
    assert len(m) == 23
    assert [i for i, b in enumerate(m) if b] == [3, 4, 5, *range(7, 14), *range(15, 22)]
    assert not any(m[i] for i in (0, 1, 2, 6, 14, 22))


def test_make_bool_mask_docstring_examples():
    # examples copied from openpi/src/openpi/transforms.py::make_bool_mask docstring
    assert R.make_bool_mask(2, -2, 2) == (True, True, False, False, True, True)
    assert R.make_bool_mask(2, 0, 2) == (True, True, True, True)


def test_action_table_groups_cover_23():
    rows = R.action_table()
    assert [r.index for r in rows] == list(range(23))
    assert rows[14].group == "left_gripper" and rows[22].group == "right_gripper"
    assert sum(r.fast_encoded for r in rows) == 22 and not rows[6].fast_encoded


def test_delta_roundtrip_same_state_for_whole_chunk():
    rng = np.random.default_rng(0)
    a, s = rng.normal(size=(30, 23)), rng.normal(size=23)
    d = R.to_delta(a, s)
    assert np.allclose(d[:, 7] , a[:, 7] - s[7]) and np.allclose(d[:, 0], a[:, 0])
    assert np.allclose(R.to_absolute(d, s), a)


def test_stage_counts():
    assert len(R.TASK_NUM_STAGES) == 50 and sum(R.TASK_NUM_STAGES) == 596
    assert min(R.TASK_NUM_STAGES) == 5 and max(R.TASK_NUM_STAGES) == 15


def test_gripper_normalisation():
    assert R.gripper_width_to_action(0.0) == -1.0
    assert R.gripper_width_to_action(0.1) == 1.0
