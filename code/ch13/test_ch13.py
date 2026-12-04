"""Tests for chapter 13 (minivla.ch13): the task-id variant of MiniVLA and the instruction probe."""
import numpy as np
import torch

from minivla.ch09 import InstructionTokenizer, MiniVLA, MiniVLAConfig
from minivla.ch10 import ChunkSampler
from minivla.ch13 import MiniVLATaskID, chunk_error_given_instruction


def test_task_id_prefix_is_shorter_and_runs():
    cfg = MiniVLAConfig(vocab=10, horizon=4)
    model = MiniVLATaskID(cfg, n_tasks=10)
    images = torch.zeros(2, 2, 64, 64, 3, dtype=torch.uint8)
    prefix, mask = model.embed_prefix(images, torch.tensor([3, 7]), None, torch.zeros(2, 8))
    assert prefix.shape == (2, 128 + 1 + 1, cfg.d_vlm) and mask.all()
    assert model(prefix, mask, torch.randn(2, 4, 7), torch.rand(2)).shape == (2, 4, 7)


def test_probe_returns_one_score_per_frame():
    rng = np.random.default_rng(0)
    n = 24
    data = {"agent": rng.integers(0, 256, (n, 64, 64, 3), dtype=np.uint8),
            "wrist": rng.integers(0, 256, (n, 64, 64, 3), dtype=np.uint8),
            "state": rng.normal(size=(n, 8)).astype(np.float32), "action": rng.normal(size=(n, 7)).astype(np.float32),
            "episode": np.repeat(np.arange(4), 6), "frame": np.tile(np.arange(6), 4), "task": np.repeat([0, 1, 0, 1], 6),
            "meta": {"instructions": ["put the bowl on the plate", "turn on the stove"]}}
    tok = InstructionTokenizer(data["meta"]["instructions"])
    sampler = ChunkSampler(data, np.arange(4), 4, tok)
    model = MiniVLA(MiniVLAConfig(vocab=len(tok), horizon=4, n_layers=1))
    err, grip = chunk_error_given_instruction(model, sampler, np.arange(n))
    blank, _ = chunk_error_given_instruction(model, sampler, np.arange(n), blank=True)
    assert err.shape == grip.shape == blank.shape == (n,) and np.isfinite(err).all()
