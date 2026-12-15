import json

import numpy as np
import pytest

from behavior_course.metrics import early_warning as EW


def _run(tmp_path, kind="geco"):
    """Two tasks x 2 episodes. Task 0 always succeeds with small residuals; task 1 always fails with large ones."""
    info = {"per_task": [{"task_id": t, "metrics": {"successes": [t == 0, t == 0]}} for t in (0, 1)]}
    calls = [[-1, 0.0, 1, [9.0, 0.0]]]  # warm-up call, ignored
    for e in range(4):
        big = 1.0 if e >= 2 else 0.0
        for j in range(3 if e < 2 else 5):  # failures run longer
            calls.append([e, 0.5 + big, 3, [80.0, 5.0 + big + 0.1 * j, 0.5 + big]])
    (tmp_path / "eval_info.json").write_text(json.dumps(info))
    (tmp_path / "ood_scores.json").write_text(json.dumps({"kind": kind, "calls": calls}))
    return EW.load_run(tmp_path)


def test_load_and_scores(tmp_path):
    r = _run(tmp_path)
    assert r.success.tolist() == [True, True, False, False] and r.task.tolist() == [0, 0, 1, 1]
    assert [len(c) for c in r.calls] == [3, 3, 5, 5]
    assert EW.call_score([80.0, 5.0, 0.5], k=1) == 5.0
    assert EW.call_score([80.0, 5.0, 0.5]) == 0.5 == EW.call_score([80.0, 5.0, 0.5], k=9)
    s = EW.episode_scores(r, k=1, horizon=2)
    assert s[0] == pytest.approx(5.05) and s[2] == pytest.approx(6.05)


def test_episode_index_and_split(tmp_path):
    r = _run(tmp_path)
    assert r.episode.tolist() == [0, 1, 0, 1]
    late = EW.split(r, 1)
    assert late.task.tolist() == [0, 1] and late.success.tolist() == [True, False]
    assert [len(c) for c in late.calls] == [3, 5] and late.episode.tolist() == [1, 1]
    assert len(EW.split(r, 0, 1)) == 2


def test_pooled_vs_stratified(tmp_path):
    r = _run(tmp_path)
    s = EW.episode_scores(r, k=None)
    assert EW.pooled_auroc(s, r.success) == 1.0
    auc, pairs = EW.stratified_auroc(s, r.success, r.task)
    assert pairs == 0 and np.isnan(auc)  # no task has both outcomes: nothing within-task to measure
    # within one stratum, the pair-weighted mean of per-stratum AUROCs
    auc, pairs = EW.stratified_auroc([1, 2, 3, 0, 5, 4], [1, 0, 1, 0, 1, 0], [0, 0, 0, 1, 1, 1])
    assert pairs == 4 and auc == pytest.approx((0.5 * 2 + 0.0 * 2) / 4)  # stratum 0: 2 vs (1, 3); stratum 1: (0, 4) vs 5


def test_task_prior_knows_only_the_task(tmp_path):
    r = _run(tmp_path)
    p = EW.task_prior([True, False, False, False], [0, 0, 1, 1], r.task)
    assert p.tolist() == [0.5, 0.5, 1.0, 1.0]
    assert EW.pooled_auroc(p, r.success) == 1.0


def test_moving_average_and_alarm(tmp_path):
    assert EW.moving_average([3, 6, 9, 0], 2).tolist() == [3, 4.5, 7.5, 4.5]
    r = _run(tmp_path)
    a = EW.alarm(r, k=None, keep=1.0)
    assert a["ok_kept"] == 1.0 and a["fail_caught_early"] == 1.0 and a["steps_saved"] == pytest.approx(0.8)


def test_paired_difference():
    d = EW.paired_difference([1, 1, 0, 0, 1, 0], [1, 0, 1, 1, 1, 1])
    assert (d["wins"], d["losses"], d["before"], d["after"]) == (3, 1, 3, 5)
    assert d["diff"] == pytest.approx(2 / 6) and d["p_mcnemar"] == pytest.approx(0.625)


def test_bootstrap_ci_brackets_estimate():
    rng = np.random.default_rng(1)
    x = rng.normal(size=200)
    lo, hi = EW.bootstrap_ci(np.mean, (x,), n_boot=500)
    assert lo < x.mean() < hi
