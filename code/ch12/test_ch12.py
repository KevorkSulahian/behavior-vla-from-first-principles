"""Tests for chapter 12 (minivla.ch12): the valid-step mask and the masked flow-matching loss."""
import numpy as np
import torch

from minivla.ch12 import masked_flow_matching_loss, valid_steps


class Field(torch.nn.Module):
    """Returns a fixed velocity, so the per-step errors are known."""

    def __init__(self, velocity):
        super().__init__()
        self.v = velocity

    def forward(self, prefix, prefix_mask, x_t, t):
        return self.v


def test_valid_steps_stop_at_the_episode_end():
    data = {"episode": np.array([0, 0, 0, 1, 1, 1, 1])}
    v = valid_steps(data, np.array([1, 3, 5]), 3).numpy()
    assert v.tolist() == [[True, True, False], [True, True, True], [True, True, False]]


def test_masked_loss_ignores_padded_steps():
    actions = torch.zeros(1, 4, 2)
    noise = torch.zeros(1, 4, 2)
    velocity = torch.tensor([[[1.0, 1.0], [1.0, 1.0], [5.0, 5.0], [5.0, 5.0]]])   # wrong by 1 on real steps, 5 on padded
    valid = torch.tensor([[True, True, False, False]])
    t = torch.full((1,), 0.5)
    masked = masked_flow_matching_loss(Field(velocity), None, None, actions, valid, noise=noise, t=t)
    full = masked_flow_matching_loss(Field(velocity), None, None, actions, torch.ones(1, 4, dtype=torch.bool), noise=noise, t=t)
    assert masked.item() == 1.0 and full.item() == (1 + 1 + 25 + 25) / 4
