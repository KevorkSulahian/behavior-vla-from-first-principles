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
