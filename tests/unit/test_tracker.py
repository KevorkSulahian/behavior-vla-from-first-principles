"""Module 14 regression cases named in the brief."""
import numpy as np

from behavior_course.system2.tracker import StageTracker, simplified_spoken_tracker, stage_label


def L(k):  # logits voting for stage k
    v = np.zeros(15); v[k] = 1.0
    return v


def run(task, preds, start=0):
    tr = StageTracker(task, current_stage=start)
    return [tr.update(L(p)) for p in preds], tr


def test_normal_advance():
    out, _ = run(2, [1, 0, 1])
    assert out == [0, 0, 1]


def test_noise_does_not_advance():
    out, _ = run(2, [1, 0, 3, 0, 5, 0])
    assert out[-1] == 0


def test_large_jump_is_ignored():
    out, _ = run(2, [9, 9, 9])  # cannot jump 0 -> 9
    assert out == [0, 0, 0]


def test_skip_advances_by_one_only():
    out, tr = run(2, [2, 2, 2])
    assert out[-1] == 1 and tr.events == [("skip", 0, 1)]


def test_rollback_needs_unanimity():
    out, _ = run(2, [2, 3, 2], start=3)
    assert out[-1] == 3
    out, _ = run(2, [2, 2, 2], start=3)
    assert out[-1] == 2


def test_no_rollback_at_final_stage():
    # task 0 has 5 stages: max stage 4. At stage 4 the whole voting block is skipped.
    out, _ = run(0, [3, 3, 3], start=4)
    assert out[-1] == 4


def test_history_reset_after_change():
    _, tr = run(2, [0, 1, 1])
    assert tr.current_stage == 1 and len(tr.history) == 0


def test_prediction_clipped_to_task_max():
    _, tr = run(0, [14, 14, 14], start=3)  # clipped to 4 = s+1 -> advance
    assert tr.current_stage == 4


def test_spoken_variant_differs_on_skip():
    assert simplified_spoken_tracker([2, 2, 2], 14)[-1] == 0


def test_stage_label_equal_split():
    # 900-frame episode, 5 stages -> 180 frames each; t=6.0s = frame 180 -> stage 1
    assert stage_label(5.99, 900, 5) == 0 and stage_label(6.0, 900, 5) == 1 and stage_label(1e9, 900, 5) == 4
