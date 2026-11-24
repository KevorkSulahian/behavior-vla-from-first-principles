import numpy as np
import pytest

from behavior_course.data import actions as A
from behavior_course.flow import fast_toy as FT
from behavior_course.inpainting import correlated as IP
from behavior_course.metrics import scores as S


def test_per_timestamp_hand_example():
    # 4 demos, 1 joint, 3-step chunks (book Module 12 hand example)
    chunks = np.array([[0.1, 0.3, 0.6], [0.0, 0.1, 0.2], [0.2, 0.5, 0.9], [-0.1, -0.1, 0.1]])[..., None]
    mu, sd = A.per_timestamp_stats(chunks)
    assert np.allclose(mu[:, 0], [0.05, 0.2, 0.45])
    assert sd[0, 0] < sd[1, 0] < sd[2, 0]  # spread grows with horizon
    z = A.normalize(chunks, mu, sd)
    assert np.allclose(z.std(0), 1, atol=1e-4)


def test_delta_chunk_uses_chunk_start_state():
    s, a = A.random_walk_demo(40, 23, np.random.default_rng(0))
    ch = A.make_delta_chunks(s, a, 30)
    assert ch.shape == (11, 30, 23)
    assert np.allclose(ch[3, 10, 7], a[13, 7] - s[3, 7]) and np.allclose(ch[3, 10, 0], a[13, 0])


def test_fast_toy_roundtrip_and_compression():
    t = np.linspace(0, 1, 30)[:, None]
    chunk = np.hstack([np.sin(2 * t), 0.5 * t, np.cos(3 * t) * 0.3])
    c = FT.encode_coeffs(chunk)
    assert np.abs(FT.decode_coeffs(c) - chunk).max() < 0.1
    assert (c == 0).mean() > 0.6  # smooth signal -> mostly zero coefficients
    seq = FT.flatten(c)
    bpe = FT.ToyBPE(20).fit([seq] * 5)
    toks = bpe.encode(seq)
    assert FT.ToyBPE.decode(toks) == seq and len(toks) < len(seq)


def test_inpainting_regressions():
    rng = np.random.default_rng(0)
    H, D = 6, 2
    O, U = IP.index_sets(2, D, H, D)
    assert len(O) == 4 and len(U) == 8
    # identity covariance -> zero propagation
    M0 = IP.correction_matrix(np.eye(H * D), O, U)
    assert np.allclose(M0, 0)
    # strong positive correlation -> same-sign propagation
    from behavior_course.math.cholesky import temporal_ar1_correlation
    Sig = np.kron(temporal_ar1_correlation(H, 0.9), np.eye(D))
    M = IP.correction_matrix(Sig, O, U)
    dO = np.ones(4)
    assert np.all(M @ dO >= -1e-12) and (M @ dO).max() > 0.5
    assert np.allclose(M @ np.zeros(4), 0)
    # inpainting enforces the prefix exactly at the end of the active phase when v = 0
    noise = rng.standard_normal((1, H * D)); x0 = rng.standard_normal((1, 4))
    x, _ = IP.sample_with_inpainting(lambda x, t: np.zeros_like(x), noise, x0, O, U, M, num_steps=10, threshold=-1)
    assert np.allclose(x[:, O], x0, atol=1e-9)


def test_production_shapes_598x92():
    O, U = IP.index_sets(4, 23, 30, 23)
    assert (len(U), len(O)) == (598, 92)
    O2, U2 = IP.index_sets(4, 32, 30, 32)
    assert (len(U2), len(O2)) == (832, 128)


def test_compression_and_gripper_check():
    a = np.zeros((30, 23)); a[:, 0] = 1.0
    c = IP.compress(a)
    assert c.shape == (20, 23) and np.allclose(c[:, 0], 1.3)
    a[:26, 14] = np.linspace(-1, 1, 26)
    assert IP.gripper_variation_high(a)


def test_metrics_hand_example():
    eps = [{"task": "radio", "satisfied": 1, "total": 1}, {"task": "radio", "satisfied": 0, "total": 1},
           {"task": "popcorn", "satisfied": 2, "total": 4}, {"task": "popcorn", "satisfied": 4, "total": 4}]
    r = S.q_score(eps)
    assert r["per_task_q"] == {"radio": 0.5, "popcorn": 0.75}
    assert r["q_score"] == pytest.approx(0.625) and r["binary_success"] == pytest.approx(0.5)


def test_official_q_differs_from_documented():
    init = [[True, False, False, False]]
    fin = [[True, True, False, False]]
    assert S.episode_q_official(init, fin, success=False) == 0.25   # only NEWLY satisfied counts
    assert S.episode_q_documented(fin[0]) == 0.5
    # max over groundings, success overrides
    assert S.episode_q_official([[False, False], [False, False, False]], [[True, False], [True, True, False]], False) == pytest.approx(2 / 3)
    assert S.episode_q_official(init, fin, success=True) == 1.0


def test_official_parity_with_task_metric_source(upstream):
    import types

    from behavior_course.data.upstream_exec import load_function
    end_cb = load_function(upstream / "BEHAVIOR-1K/OmniGibson/omnigibson/metrics/task_metric.py", "end_callback", "TaskMetric")
    rng = np.random.default_rng(0)
    for _ in range(200):
        n_opt = int(rng.integers(1, 4))
        init = [list(rng.random(int(rng.integers(1, 6))) < 0.4) for _ in range(n_opt)]
        fin = [list(rng.random(len(o)) < 0.5) for o in init]
        succ = bool(rng.random() < 0.1)
        opts = [[types.SimpleNamespace(evaluate=(lambda v=v: v)) for v in o] for o in fin]
        me = types.SimpleNamespace(initial_predicate_states=init)
        env = types.SimpleNamespace(task=types.SimpleNamespace(success=succ, ground_goal_state_options=opts))
        end_cb(me, env)
        assert me.final_q_score == pytest.approx(S.episode_q_official(init, fin, succ))
