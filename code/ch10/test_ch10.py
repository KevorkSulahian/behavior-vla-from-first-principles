"""Tests for chapter 10 (minivla.ch10): the flow-matching loss and sampler, the episode split and chunk sampler, and a
few training steps. They use a small synthetic dataset in the cache's layout, so they run without the LIBERO data."""
import numpy as np
import torch

from minivla.ch09 import MiniVLAConfig
from minivla.ch10 import (
    ChunkSampler,
    InstructionTokenizer,
    episode_tasks,
    flow_matching_loss,
    sample_actions,
    split_episodes,
    train_minivla,
)


def synthetic_data(episodes=20, length=12, tasks=2, seed=0):
    rng = np.random.default_rng(seed)
    n = episodes * length
    return {"agent": rng.integers(0, 256, (n, 64, 64, 3), dtype=np.uint8),
            "wrist": rng.integers(0, 256, (n, 64, 64, 3), dtype=np.uint8),
            "state": rng.normal(size=(n, 8)).astype(np.float32),
            "action": np.repeat(np.arange(n, dtype=np.float32)[:, None], 7, axis=1),   # action = global frame index
            "episode": np.repeat(np.arange(episodes), length).astype(np.int32),
            "frame": np.tile(np.arange(length), episodes).astype(np.int32),
            "task": np.repeat(np.arange(episodes) % tasks, length).astype(np.int32),
            "meta": {"instructions": ["put the bowl on the plate", "turn on the stove"]}}


class ExactField(torch.nn.Module):
    """A 'model' that knows the answer: its velocity is noise - target for the given noise and target."""

    def __init__(self, noise, target):
        super().__init__()
        self.noise, self.target, self.cfg = noise, target, MiniVLAConfig(horizon=3, action_dim=2)

    def forward(self, prefix, prefix_mask, x_t, t):
        return self.noise - self.target

    def prefix_cache(self, prefix, prefix_mask):
        return None

    def velocity(self, cache, prefix_mask, x, t):
        return self.noise - self.target


def test_loss_is_zero_for_the_exact_field_and_sampler_lands_on_target():
    noise, target = torch.randn(4, 3, 2), torch.randn(4, 3, 2)
    model = ExactField(noise, target)
    assert flow_matching_loss(model, None, None, target, noise=noise).item() == 0.0
    for steps in (1, 4, 10):
        assert torch.allclose(sample_actions(model, torch.zeros(4, 1, 1), None, steps, noise=noise), target, atol=1e-6)


def test_split_is_disjoint_and_stratified():
    tasks = np.repeat(np.arange(10), 43)
    train, val = split_episodes(tasks)
    assert len(np.intersect1d(train, val)) == 0 and len(train) + len(val) == len(tasks)
    assert all((tasks[val] == k).sum() == 4 for k in range(10))   # 10% of 43, rounded


def test_chunks_stay_inside_their_episode_and_use_train_statistics():
    data = synthetic_data()
    tok = InstructionTokenizer(data["meta"]["instructions"])
    assert episode_tasks(data).tolist() == [i % 2 for i in range(20)]
    s = ChunkSampler(data, np.arange(10), horizon=5, tokenizer=tok)
    last_of_episode_0 = 11
    b = s.batch(np.array([9]))
    raw = s.denormalise(b["actions"].numpy())[0, :, 0]
    assert np.allclose(raw, [9, 10, 11, 11, 11], atol=1e-4)            # repeats the last action past the end
    assert np.isclose(s.stats["mean"][0], np.arange(120).mean())        # training episodes only (frames 0..119)
    assert b["images"].shape == (1, 2, 64, 64, 3) and b["text_ids"].shape == (1, 16)
    assert last_of_episode_0 == s.end[0]


def test_a_few_training_steps_run():
    model, (train, val), history = train_minivla(synthetic_data(), steps=4, batch_size=4, warmup=2, eval_every=4,
                                                 eval_frames=4, log=lambda *_: None, n_layers=1, horizon=4)
    assert len(history["loss"]) == 4 and np.isfinite(history["loss"]).all()
    assert set(history["evals"][0]) >= {"fm_loss", "zero_baseline", "steps_1", "steps_10"}
