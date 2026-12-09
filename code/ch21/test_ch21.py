"""Tests for chapter 21 (minivla.ch21): RTC's soft mask and the guided sampler. None needs the LIBERO data."""
import numpy as np
import torch

from minivla.ch09 import MiniVLA, MiniVLAConfig
from minivla.ch10 import sample_actions
from minivla.ch21 import rtc_weights, sample_actions_rtc


def test_weights_match_the_paper_layout():
    w = rtc_weights(30, 26, 2)
    assert w[:2].tolist() == [1.0, 1.0] and (w[4:] == 0).all() and 0 < w[3] < w[2] < 1
    w = rtc_weights(16, 8, 0)
    assert (np.diff(w[:9]) <= 0).all() and (w[8:] == 0).all()


def _model():
    torch.manual_seed(0)
    model = MiniVLA(MiniVLAConfig(vocab=10, horizon=6, n_layers=1)).eval()
    for block in model.blocks:                                 # open the zero-initialised gates (chapter 09)
        torch.nn.init.normal_(block.act.attn_norm.modulation.weight, std=0.3)
    images = torch.randint(0, 256, (2, 2, 64, 64, 3), dtype=torch.uint8)
    prefix, pmask = model.embed_prefix(images, torch.randint(1, 10, (2, 16)), torch.ones(2, 16, dtype=torch.bool),
                                       torch.randn(2, 8))
    return model, prefix.detach(), pmask


def test_zero_weights_reduce_to_plain_sampling_and_guidance_pulls_toward_target():
    model, prefix, pmask = _model()
    noise = torch.randn(2, 6, 7)
    plain = sample_actions(model, prefix, pmask, 5, noise=noise)
    target = torch.full((2, 6, 7), 3.0)
    unguided = sample_actions_rtc(model, prefix, pmask, target, np.zeros(6), 5, noise=noise)
    assert torch.allclose(unguided, plain, atol=1e-5)
    guided = sample_actions_rtc(model, prefix, pmask, target, rtc_weights(6, 3, 1), 5, noise=noise)
    assert (guided[:, 0] - 3).abs().mean() < (plain[:, 0] - 3).abs().mean()
