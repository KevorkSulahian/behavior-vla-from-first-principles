"""Pure-math checks for experiments/lerobot/variants.py (no LeRobot import needed)."""
import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("variants", ROOT / "experiments/lerobot/variants.py")
V = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V)


def _ar1_episodes(rng, n_ep=30, T=120, D=3, rho=0.95):
    eps = []
    for _ in range(n_ep):
        x = np.zeros((T, D))
        for t in range(1, T):
            x[t] = rho * x[t - 1] + np.sqrt(1 - rho**2) * rng.standard_normal(D)
        eps.append(x)
    return eps


def test_chunk_windows_stay_inside_episodes():
    rng = np.random.default_rng(0)
    eps = [np.arange(10)[:, None] + 1000 * i for i in range(5)]  # episode id encoded in value
    ch = V.chunk_windows(eps, horizon=4, n=200, rng=rng)
    assert ch.shape == (200, 4, 1)
    ep_id = ch[:, :, 0] // 1000
    assert (ep_id == ep_id[:, :1]).all()  # never crosses an episode boundary
    assert (np.diff(ch[:, :, 0], axis=1) == 1).all()


def test_chunk_correlation_time_major_layout():
    rng = np.random.default_rng(1)
    ch = V.chunk_windows(_ar1_episodes(rng), horizon=5, n=4000, rng=rng)
    C = V.chunk_correlation(ch)
    D = 3
    assert C.shape == (15, 15) and np.allclose(np.diag(C), 1)
    assert C[0, D] > 0.85            # same dim, adjacent time (index t*D + d)
    assert abs(C[0, 1]) < 0.1        # different dims, same time (independent here)


def test_shrunk_cholesky_reconstructs():
    rng = np.random.default_rng(2)
    C = V.chunk_correlation(V.chunk_windows(_ar1_episodes(rng), 5, 3000, rng))
    L = V.shrunk_cholesky(C, beta=0.5)
    assert np.allclose(L @ L.T, 0.5 * C + 0.5 * np.eye(len(C)), atol=1e-10)


def test_correlated_noise_covariance_and_padding():
    rng = np.random.default_rng(3)
    H, R, Dpad = 5, 3, 8
    C = V.chunk_correlation(V.chunk_windows(_ar1_episodes(rng), H, 3000, rng))
    L = V.shrunk_cholesky(C, 0.5)
    z = rng.standard_normal((40000, H, Dpad))
    out = V.correlated_noise(z, L, H, R)
    emp = np.cov(out[:, :, :R].reshape(len(z), -1), rowvar=False)
    assert np.abs(emp - L @ L.T).max() < 0.05
    assert np.array_equal(out[:, :, R:], z[:, :, R:])  # padded dims untouched


def test_compression_preserves_raw_displacement():
    mean, std = np.array([0.1, -0.2, 0.0]), np.array([0.5, 0.25, 1.0])
    raw = np.tile([0.3, 0.1, 1.0], (30, 1))           # constant velocity on dims 0-1, gripper on dim 2
    norm = (raw - mean) / std
    out_n = V.compress_normalized(norm, n_exec=26, n_steps=20, delta_dims=slice(0, 2), mean=mean, std=std)
    out_raw = out_n * std + mean
    assert out_raw.shape == (20, 3)
    assert np.allclose(out_raw[:, :2].sum(0), raw[:26, :2].sum(0))  # same total displacement
    assert np.allclose(out_raw[:, 2], 1.0)                          # gripper not scaled


# ------------------------------------------------------------------ B6 mixed-layer KV / B7 inpainting
import torch  # noqa: E402

from behavior_course.attention.core import KVMix  # noqa: E402
from behavior_course.inpainting.correlated import (  # noqa: E402
    correction_matrix,
    index_sets,
    sample_with_inpainting,
)


def test_kv_mix_identity_is_noop_and_matches_course_kvmix():
    torch.manual_seed(0)
    L, B, H, T, Dh = 4, 2, 3, 5, 8
    x = torch.randn(L, B, H, T, Dh)
    assert torch.equal(V.kv_mix(x, torch.eye(L), torch.zeros(L, H, Dh)), x)
    ref = KVMix(L, H, Dh)
    with torch.no_grad():
        ref.k_coeffs.copy_(torch.randn(L, L)); ref.k_bias.copy_(torch.randn(L, H, Dh))
    # course KVMix uses PiBehavior's layout [L, B, T, H, Dh]; DynamicCache is [L, B, H, T, Dh]
    k_ref, _ = ref(x.transpose(2, 3), x.transpose(2, 3))
    got = V.kv_mix(x, ref.k_coeffs.detach(), ref.k_bias.detach())
    assert torch.allclose(got, k_ref.transpose(2, 3), atol=1e-5)


def test_kv_mix_keeps_dtype():
    x = torch.randn(3, 1, 2, 4, 8, dtype=torch.bfloat16)
    assert V.kv_mix(x, torch.eye(3), torch.zeros(3, 2, 8)).dtype == torch.bfloat16


def _ar1_sigma(H, D, rho=0.9, beta=0.5):
    t = np.arange(H)
    C = np.kron(rho ** np.abs(t[:, None] - t[None]), np.eye(D))  # time-major [t*D + d]
    return beta * C + (1 - beta) * np.eye(H * D)


def test_inpaint_matrix_matches_course_and_is_zero_for_identity():
    H, D, keep = 6, 2, 2
    S = _ar1_sigma(H, D)
    O, U = index_sets(keep, D, H, D)
    assert np.allclose(V.inpaint_correction_matrix(S, keep * D), correction_matrix(S, O, U))
    assert np.allclose(V.inpaint_correction_matrix(np.eye(H * D), keep * D), 0)


def test_inpainting_loop_matches_course_numpy_sampler():
    """Same Euler loop + correction as behavior_course.inpainting.sample_with_inpainting (production port)."""
    H, D, keep, n = 6, 2, 2, 10
    S = _ar1_sigma(H, D)
    M = V.inpaint_correction_matrix(S, keep * D)
    O, U = index_sets(keep, D, H, D)
    rng = np.random.default_rng(0)
    noise = rng.standard_normal((3, H * D)); x0_O = 0.3 * rng.standard_normal((3, keep * D))
    vel = lambda x, t: 0.5 * x  # noqa: E731  (any deterministic field)
    ref, _ = sample_with_inpainting(vel, noise, x0_O, O, U, M, num_steps=n, threshold=0.3)
    x, t, dt = torch.tensor(noise), 1.0, -1.0 / n
    for _ in range(n):
        x = x + dt * vel(x, t); t_new = t + dt
        if t_new > 0.3:
            x, _ = V.inpaint_correct(x, t_new, torch.tensor(x0_O), torch.tensor(noise[:, :keep * D]), torch.tensor(M))
        t = t_new
    assert np.allclose(x.numpy(), ref, atol=1e-10)


def test_inpainting_pins_prefix_when_enforced_to_the_end():
    H, D, keep = 5, 1, 2
    M = torch.tensor(V.inpaint_correction_matrix(_ar1_sigma(H, D), keep * D))
    x0 = torch.tensor([[0.2, -0.1]], dtype=torch.float64); z = torch.zeros(1, keep * D, dtype=torch.float64)
    x, _ = V.inpaint_correct(torch.randn(1, H * D, dtype=torch.float64) * 0.1, 0.0, x0, z, M)
    assert torch.allclose(x[:, :keep], x0)  # at t=0 the pinned actions equal the previous chunk's plan


# ------------------------------------------------------------------ B9 gripper retry (LIBERO analogue)


def _drive(rule, cmds, gaps):
    out = []
    for c, g in zip(cmds, gaps, strict=False):
        rule.should_trigger(g)
        out.append(rule.after_action(c))
    return out


def test_gripper_retry_fires_on_empty_closure_and_opens_for_one_replan():
    r = V.GripperRetry(gap_thr=0.002, min_closed=3, open_steps=2, max_retries=5)
    over = _drive(r, [1, 1, 1, 1, 1, 1], [0.03, 0.001, 0.001, 0.001, 0.001, 0.001])
    assert over == [False, False, False, True, True, False] and r.retries == 1


def test_gripper_retry_ignores_a_held_object_and_open_gripper():
    r = V.GripperRetry(gap_thr=0.002, min_closed=3)
    assert not any(_drive(r, [1] * 20, [0.028] * 20))        # closed on an object: gap 2.8 cm
    r.reset()
    assert not any(_drive(r, [-1] * 20, [0.0005] * 20))      # gap small but gripper never commanded closed
    assert r.retries == 0


def test_gripper_retry_is_capped_per_episode():
    r = V.GripperRetry(gap_thr=0.002, min_closed=1, open_steps=1, max_retries=2)
    _drive(r, [1] * 50, [0.0] * 50)
    assert r.retries == 2
    r.reset()
    assert (r.retries, r.close_run, r.open_left) == (0, 0, 0)


# ------------------------------------------------------------------ B4 FAST auxiliary (data side)
import pytest  # noqa: E402

_fspec = importlib.util.spec_from_file_location("fast_tokenizer", ROOT / "experiments/lerobot/fast_tokenizer.py")
FT = importlib.util.module_from_spec(_fspec)
_fspec.loader.exec_module(FT)


def test_fast_quantile_normalize_maps_quantiles_to_unit_interval():
    q01, q99 = np.array([-2.0, 0.0]), np.array([2.0, 1.0])
    out = V.fast_quantile_normalize(np.array([[-2.0, 0.0], [2.0, 1.0], [0.0, 0.5], [9.0, -9.0]]), q01, q99)
    assert np.allclose(out, [[-1, -1], [1, 1], [0, 0], [1, -1]])  # last row is clipped


def test_fast_dct_is_frequency_major_and_invertible():
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.standard_normal((4, 50, 7)), axis=1) / 20
    q = FT.quantize(x, 1e6)
    assert q.shape == (4, 350)
    assert np.allclose(FT.dequantize(q, 1e6, 50, 7), x, atol=1e-5)
    # smooth signals put their energy in the first (low-frequency) symbols
    assert np.abs(q[:, :7]).mean() > 10 * np.abs(q[:, -70:]).mean()


def test_pad_and_shift_fast_tokens():
    ids, mask = V.pad_fast_tokens([[5, 6, 7], [8]], 4)
    assert ids.tolist() == [[5, 6, 7, 0], [8, 0, 0, 0]] and mask.sum(1).tolist() == [3, 1]
    ids_in, mask_in = V.shift_right(ids, mask)
    assert ids_in.tolist() == [[0, 5, 6, 7], [0, 8, 0, 0]] and mask_in.sum(1).tolist() == [4, 2]
    assert V.pad_fast_tokens([list(range(10))], 4)[0].tolist() == [[0, 1, 2, 3]]  # truncation


def test_fast_bpe_roundtrip_is_lossless_up_to_quantisation():
    pytest.importorskip("tokenizers")
    rng = np.random.default_rng(1)
    x = np.clip(np.cumsum(rng.standard_normal((300, 20, 3)), axis=1) / 15, -1, 1)
    tok = FT.FastTokenizer.fit(x, scale=10, vocab_size=300)
    ids = tok.encode(x[:20])
    assert np.mean([len(t) for t in ids]) < 60  # BPE compresses the 60 symbols
    assert np.allclose(tok.decode(ids), FT.dequantize(FT.quantize(x[:20], 10), 10, 20, 3))


# ------------------------------------------------------------------ B3 stage labels + voting tracker
from behavior_course.robotics.r1pro import TASK_NUM_STAGES  # noqa: E402
from behavior_course.system2.tracker import StageTracker  # noqa: E402


def test_stage_label_equal_time_split():
    assert V.stage_label(np.arange(10), 10, 5).tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    assert V.stage_label([0, 139, 500], 140, 5).tolist() == [0, 4, 4]  # clamped past the end


def test_voting_tracker_matches_course_port_of_upstream():
    """Same stage trajectory as behavior_course StageTracker (parity-tested against the original source)."""
    assert TASK_NUM_STAGES[0] == 5
    rng = np.random.default_rng(0)
    for _ in range(300):
        ref, new = StageTracker(task_id=0), V.VotingTracker(5)
        for _ in range(40):
            logits = rng.standard_normal(15)  # upstream head has 15 outputs; argmax may exceed the max stage
            near = min(ref.current_stage + rng.integers(-1, 3), 4)
            logits[max(near, 0)] += rng.uniform(0, 3)
            assert ref.update(logits) == new.update(logits)


def test_geco_scale_matches_eq8():
    g = np.array([0.0, 0.05, 0.1, 0.55, 1.0])
    c = V.geco_scale(g)
    assert np.allclose(c, [4.0, 4.0, 4.0, 4.0 * 0.45 / 0.9, 0.0])  # λ up to α0, then linear to 0 at γ = 1


def test_geco_target_vanishes_at_data_and_points_away_from_it():
    rng = np.random.default_rng(0)
    a, eps = rng.standard_normal(5), rng.standard_normal(5)
    assert np.allclose((eps - a) * V.geco_scale(1.0), 0)  # expert action = zero of the field
    g = 0.5
    x = g * a + (1 - g) * eps
    f = (eps - a) * V.geco_scale(g)
    assert np.linalg.norm(x - 0.05 * f - a) < np.linalg.norm(x - a)  # the update a <- a - η f moves toward the data


def test_geco_step_sizes_appendix_a3():
    eta = V.geco_step_sizes(30)
    assert len(eta) == 30 and eta[0] == 0.1 and eta[1:4] == [0.05] * 3
    assert eta[4:16] == [0.02] * 12 and eta[16:] == [0.01] * 14
    assert V.geco_step_sizes(10) == eta[:10]


def test_geco_tau_scales_with_sqrt_dims():
    assert abs(V.geco_tau(112) - 0.4) < 1e-12
    assert abs(V.geco_tau(350) - 0.4 * np.sqrt(350 / 112)) < 1e-12


def test_ood_filters():
    assert V.moving_average_flags([0.1] * 10) is None
    assert V.moving_average_flags([0.1, 0.1, 2.0, 2.0, 2.0]) == 2  # mean of the first three = 0.73 > 0.6
    assert V.leaky_bucket_flags([0.65] * 10) == 4  # 0.15 excess per call: 0.75 >= 0.7 at the 5th call
    assert V.leaky_bucket_flags([0.5] * 50) is None
    assert V.leaky_bucket_flags([1.3]) == 0
