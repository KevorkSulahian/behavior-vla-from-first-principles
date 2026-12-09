"""Tests for chapter 14 (minivla.ch14): stage labels, the stage head, the voting tracker, the forward filter and the
stage-conditioned MiniVLA. None of them needs the LIBERO data."""
import numpy as np
import torch

from behavior_course.system2.tracker import StageTracker, stage_label
from minivla.ch09 import InstructionTokenizer, MiniVLA, MiniVLAConfig
from minivla.ch10 import ChunkSampler
from minivla.ch14 import (
    MiniVLAStage,
    VotingTracker,
    fit_stage_head,
    forward_filter,
    prefix_features,
    stage_labels,
)


def test_stage_labels_match_the_pinned_rule():
    lengths = [7, 10, 13]
    data = {"episode": np.repeat(np.arange(3), lengths), "frame": np.concatenate([np.arange(n) for n in lengths])}
    for n_stages in (2, 4, 5):
        expected = [stage_label(f / 30.0, n, n_stages) for n in lengths for f in range(n)]
        assert stage_labels(data, n_stages).tolist() == expected


def test_voting_tracker_matches_the_ported_original():
    rng = np.random.default_rng(0)
    for _ in range(200):
        reference = StageTracker(2)                       # task 2 has 15 stages
        ours = VotingTracker(reference.max_stage + 1)
        for p in rng.integers(0, 15, 40):
            assert ours.update(p) == reference.update(np.eye(15)[p])


def test_forward_filter_follows_confident_evidence_and_never_jumps():
    true = np.repeat(np.arange(4), 5)
    assert forward_filter(np.eye(4)[true], stay=0.8).tolist() == true.tolist()
    probs = np.eye(4)[[0, 0, 3, 3, 3]] * 0.9 + 0.025                # evidence two stages ahead
    est = forward_filter(probs, stay=0.8)
    assert np.diff(est).min() >= 0 and est[2] <= 1


def test_stage_head_learns_a_separable_problem():
    x = torch.randn(400, 5)
    y = (x[:, 0] > 0).long() + 2 * (x[:, 1] > 0).long()
    head, losses = fit_stage_head(x, y, 4, steps=300)
    assert losses[-1] < losses[0] / 3 and (head(x).argmax(1) == y).float().mean() > 0.95


def test_features_and_stage_prefix_shapes():
    rng = np.random.default_rng(0)
    n = 12
    data = {"agent": rng.integers(0, 256, (n, 64, 64, 3), dtype=np.uint8),
            "wrist": rng.integers(0, 256, (n, 64, 64, 3), dtype=np.uint8),
            "state": rng.normal(size=(n, 8)).astype(np.float32), "action": rng.normal(size=(n, 7)).astype(np.float32),
            "episode": np.repeat(np.arange(2), 6), "frame": np.tile(np.arange(6), 2), "task": np.repeat([0, 1], 6),
            "meta": {"instructions": ["put the bowl on the plate", "turn on the stove"]}}
    tok = InstructionTokenizer(data["meta"]["instructions"])
    cfg = MiniVLAConfig(vocab=len(tok), horizon=4, n_layers=1)
    sampler = ChunkSampler(data, np.arange(2), 4, tok)
    assert prefix_features(MiniVLA(cfg), sampler, np.arange(n), batch=5).shape == (n, 2 * cfg.d_vlm)
    model = MiniVLAStage(cfg, n_tasks=2, n_stages=4)
    b = sampler.batch(np.arange(3))
    prefix, mask = model.embed_prefix(b["images"], b["text_ids"], b["text_mask"], b["state"],
                                      torch.tensor([0, 1, 1]), torch.tensor([0, 3, 2]))
    plain, plain_mask = MiniVLA.embed_prefix(model, b["images"], b["text_ids"], b["text_mask"], b["state"])
    assert prefix.shape[1] == plain.shape[1] + 1 and mask[:, -2].all()
    assert torch.equal(prefix[:, -1], plain[:, -1])                       # the state token stays last
    assert model(prefix, mask, torch.randn(3, 4, 7), torch.rand(3)).shape == (3, 4, 7)
