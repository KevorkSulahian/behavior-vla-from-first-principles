"""Tests for chapter 23 (minivla.ch23): delta-action compression and the executor. None needs LIBERO or the data."""
import numpy as np
import torch

from minivla.ch09 import MiniVLA, MiniVLAConfig
from minivla.ch23 import MiniVLAExecutor, compress_actions


def test_compression_keeps_total_motion_and_gripper_events():
    rng = np.random.default_rng(0)
    a = rng.uniform(-0.3, 0.3, (10, 7))
    a[:, 6] = np.r_[[-1] * 4, [1] * 6]
    c = compress_actions(a, 8)
    assert c.shape == (8, 7) and np.allclose(c[:, :6].sum(0), a[:, :6].sum(0))
    assert set(np.unique(c[:, 6])) == {-1.0, 1.0} and c[0, 6] == -1 and c[-1, 6] == 1
    assert np.allclose(compress_actions(a, 10), a)
    assert np.abs(compress_actions(np.full((10, 7), 0.9), 5)).max() <= 1.0          # clipped


def _executor(**kw):
    torch.manual_seed(0)
    cfg = MiniVLAConfig(vocab=10, horizon=8, n_layers=1)
    model = MiniVLA(cfg)
    stats = {"mean": np.zeros(7, dtype=np.float32), "std": np.ones(7, dtype=np.float32)}
    ids, mask = torch.randint(1, 10, (3, 16)), torch.ones(3, 16, dtype=torch.bool)
    return MiniVLAExecutor(model, stats, ids, mask, execute=4, steps=2, **kw)


def test_executor_calls_once_per_execute_steps_and_is_reproducible():
    images, state = np.zeros((2, 64, 64, 3), np.uint8), np.r_[np.zeros(6), 0.04, -0.04].astype(np.float32)
    runs = []
    for _ in range(2):
        ex = _executor(rtc_delay=0, speedup=1.5)
        ex.reset(task=1, episode=3)
        runs.append(np.stack([ex.act(images, state) for _ in range(9)]))
        assert ex.calls == 3 and ex.planned == 6
    assert np.allclose(runs[0], runs[1]) and np.abs(runs[0]).max() <= 1


def test_retry_rule_reopens_a_gripper_closed_on_nothing():
    ex = _executor(closed_below=0.0025)
    ex.reset(0)
    ex._plan = lambda images, state: np.tile(np.r_[np.zeros(6), 1.0], (4, 1))   # the policy wants to stay closed
    closed = np.r_[np.zeros(6), 0.0005, -0.0005].astype(np.float32)
    assert ex.act(np.zeros((2, 64, 64, 3), np.uint8), closed)[6] == -1.0 and ex.retries == 1
