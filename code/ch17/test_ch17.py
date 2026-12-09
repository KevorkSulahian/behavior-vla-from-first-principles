"""Tests for chapter 17 (minivla.ch17): correlation, correlated noise, the shortcut share, the paired loop and the
observation-dependence probe. None needs the LIBERO data."""
import numpy as np
import torch

from minivla.ch09 import InstructionTokenizer, MiniVLA, MiniVLAConfig
from minivla.ch10 import ChunkSampler
from minivla.ch17 import (
    CorrelatedNoise,
    action_correlation,
    observation_dependence,
    shortcut_share,
    train_short,
)


def _sampler(n=40, horizon=4):
    rng = np.random.default_rng(0)
    action = np.cumsum(rng.normal(size=(n, 7)), 0).astype(np.float32)          # smooth, like real actions
    data = {"agent": rng.integers(0, 256, (n, 64, 64, 3), dtype=np.uint8),
            "wrist": rng.integers(0, 256, (n, 64, 64, 3), dtype=np.uint8),
            "state": rng.normal(size=(n, 8)).astype(np.float32), "action": action,
            "episode": np.repeat(np.arange(4), n // 4), "frame": np.tile(np.arange(n // 4), 4),
            "task": np.repeat([0, 1, 0, 1], n // 4), "meta": {"instructions": ["open it", "close it"]}}
    tok = InstructionTokenizer(data["meta"]["instructions"])
    return ChunkSampler(data, np.arange(4), horizon, tok), len(tok)


def test_correlated_noise_has_the_target_covariance():
    t = np.arange(8)
    corr = 0.9 ** np.abs(t[:, None] - t[None])
    noise = CorrelatedNoise(corr, 4, 2, beta=0.5)
    eps = noise(torch.randn(200_000, 4, 2)).reshape(-1, 8).numpy()
    assert np.allclose(np.cov(eps.T), 0.5 * corr + 0.5 * np.eye(8), atol=0.02)
    z = torch.randn(3, 4, 2)
    assert torch.allclose(CorrelatedNoise(corr, 4, 2, beta=0.0)(z), z)


def test_shortcut_share_limits():
    t = np.arange(16)
    corr = 0.95 ** np.abs(t[:, None] - t[None])
    assert np.isclose(shortcut_share(corr, corr + 1e-9 * np.eye(16), 0.5), 0.5, atol=1e-4)   # fully correlated
    white = shortcut_share(corr, np.eye(16), 0.5)
    assert white < shortcut_share(corr, 0.5 * corr + 0.5 * np.eye(16), 0.5) < 0.5
    assert shortcut_share(corr, np.eye(16), 0.01) < 1e-3 and shortcut_share(corr, np.eye(16), 0.999) > 0.99


def test_paired_loop_is_deterministic_and_probe_runs():
    sampler, vocab = _sampler()
    corr = action_correlation(sampler)
    assert corr.shape == (28, 28) and np.allclose(np.diag(corr), 1)
    cfg = MiniVLAConfig(vocab=vocab, horizon=4, n_layers=1)
    runs = []
    for _ in range(2):
        torch.manual_seed(0)
        runs.append(train_short(MiniVLA(cfg), sampler, steps=6, batch=4, seed=3, log_every=3, warmup=2))
    assert runs[0][1] == runs[1][1] and len(runs[0][1]) == 2
    dep = observation_dependence(runs[0][0], sampler, np.arange(8), 0.5)
    assert np.isfinite(dep) and dep >= 0
