import json

import numpy as np

from behavior_course.metrics import geco as G


def test_auroc_basic_and_ties():
    assert G.auroc([0, 1], [2, 3]) == 1.0
    assert G.auroc([2, 3], [0, 1]) == 0.0
    assert G.auroc([1, 1], [1, 1]) == 0.5
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 1, 4000), rng.normal(1, 1, 4000)
    brute = (b[:400, None] > a[None, :400]).mean() + 0.5 * (b[:400, None] == a[None, :400]).mean()
    assert abs(G.auroc(a[:400], b[:400]) - brute) < 1e-12
    assert abs(G.auroc(a, b) - 0.760) < 0.02  # Φ(1/√2) for unit-variance normals one apart


def test_operating_point_targets_90pct_retention():
    neg = np.arange(100.0)
    op = G.operating_point(neg, np.arange(50.0, 150.0))
    assert abs(op["id_kept"] - 0.90) <= 0.01
    assert op["ood_flagged"] == ((np.arange(50.0, 150.0)) > op["threshold"]).mean()


def test_load_and_table(tmp_path):
    calls = [[-1, 9.0, 3]] + [[e, 10.0 * e + 0.01 * k, 3] for e in range(4) for k in range(30)]
    p = tmp_path / "ood_scores.json"
    p.write_text(json.dumps({"kind": "geco", "episode": 3, "calls": calls}))
    kind, eps = G.load_scores(p)
    assert kind == "geco" and len(eps) == 4 and all(len(e) == 30 for e in eps)
    t = G.detection_table(eps[:2], eps[2:], J=20, n_boot=50)
    assert t["auroc"] == 1.0 and t["n_id_calls"] == 40 and t["auroc_ci95"] == (1.0, 1.0)


def test_time_saved():
    # per episode, per planning call, the residuals of that call's refinement steps (App. D filters run inside a call)
    quiet, loud = np.zeros(10), np.array([0.0, 5.0, 5.0])
    eps = [[quiet, quiet, loud], [quiet] * 30]

    def flag(r):
        return next((i for i, v in enumerate(r) if v > 1), None)

    r = G.time_saved(eps, flag, exec_steps=10, T_total=300)
    assert abs(r["time_saved"] - (1 - 20 / 300) / 2) < 1e-12 and r["episodes_flagged"] == 0.5


def test_auroc_weighted_matches_unweighted_and_equal_weight():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=50), rng.normal(0.7, 1, size=60)
    assert abs(G.auroc_weighted(a, b, np.ones(50), np.ones(60)) - G.auroc(a, b)) < 1e-12
    # equal weight per episode: one long ID episode no longer dominates
    ids, oods = [np.zeros(100), np.full(1, 2.0)], [np.ones(1)]
    d = G.detection_table(ids, oods, J=1000, n_boot=20)
    assert abs(d["auroc"] - 100 / 101) < 1e-12 and abs(d["auroc_equal_weight"] - 0.5) < 1e-12


def test_calibrated_filters():
    r = np.array([3.0, 2.0, 1.0, 1.0, 1.0, 1.0])
    assert G.ma_stat(r, w=5) == 3.0  # the first window holds only r_1
    assert abs(G.ma_stat(np.array([1.0, 1, 1, 1, 1, 6]), w=5) - 2.0) < 1e-12
    c = G.lb_stat(r)
    # at the crossing scale the paper's bucket sum equals its capacity
    assert abs(np.clip(r - 0.5 * c, 0, None).sum() - 0.7 * c) < 1e-9
    # the scale is linear: doubling every residual doubles c*
    assert abs(G.lb_stat(2 * r) - 2 * c) < 1e-9
    # at the paper's own scale (c = 1) the bucket triggers iff c* >= 1
    small = np.full(10, 0.55)  # sum of excess 0.5 < 0.7: no trigger
    assert G.lb_stat(small) < 1.0 and G.lb_stat(np.full(10, 0.6)) >= 1.0  # excess 1.0 >= 0.7: trigger
    np.testing.assert_allclose(G.moving_average_over_calls([2, 4, 6, 8, 10, 12], w=5), [2, 3, 4, 5, 6, 8])


def test_filter_table_and_stop():
    ide = [np.zeros(12) for _ in range(10)]
    ood = [np.r_[np.zeros(3), np.ones(20)] for _ in range(10)]
    t = G.filter_table(ide, ood, J=20)
    assert t["id_episodes_wrongly_stopped"] == 0.0 and t["ood_episodes_stopped"] == 1.0
    assert abs(t["time_saved"] - (1 - 30 / 280)) < 1e-12
