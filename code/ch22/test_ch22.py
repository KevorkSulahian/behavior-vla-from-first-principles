"""Tests for chapter 22 (minivla.ch22): the correction matrix and the inpainting sampler. None needs the data."""
import numpy as np
import torch

from minivla.ch09 import MiniVLA, MiniVLAConfig
from minivla.ch22 import inpainting_matrix, sample_actions_inpaint


def test_matrix_is_the_gaussian_regression():
    t = np.arange(6)
    S = np.kron(0.8 ** np.abs(t[:, None] - t[None]), np.eye(2))      # 6 steps x 2 dims, time-major
    M = inpainting_matrix(S, 2, 2)
    assert M.shape == (8, 4)
    assert np.allclose(M, S[4:, :4] @ np.linalg.inv(S[:4, :4]), atol=1e-5)
    assert np.allclose(inpainting_matrix(np.eye(12), 2, 2), 0)


def _model():
    torch.manual_seed(0)
    model = MiniVLA(MiniVLAConfig(vocab=10, horizon=6, n_layers=1)).eval()
    images = torch.randint(0, 256, (2, 2, 64, 64, 3), dtype=torch.uint8)
    prefix, pmask = model.embed_prefix(images, torch.randint(1, 10, (2, 16)), torch.ones(2, 16, dtype=torch.bool),
                                       torch.randn(2, 8))
    return model, prefix, pmask


def test_pinned_steps_hit_their_targets_without_release_and_propagation_moves_free_steps():
    model, prefix, pmask = _model()
    noise, known = torch.randn(2, 6, 7), torch.full((2, 2, 7), 2.0)
    pinned = sample_actions_inpaint(model, prefix, pmask, known, noise, steps=5, release=-1.0)
    assert torch.allclose(pinned[:, :2], known, atol=1e-5)
    t = np.arange(6)
    S = np.kron(0.9 ** np.abs(t[:, None] - t[None]), np.eye(7))
    propagated = sample_actions_inpaint(model, prefix, pmask, known, noise, M=inpainting_matrix(S, 2, 7), steps=5,
                                        release=-1.0, cap=100.0)
    assert torch.allclose(propagated[:, :2], known, atol=1e-5)
    assert not torch.allclose(propagated[:, 2:], pinned[:, 2:])
