import torch

from behavior_course.flow import fm


def test_loss(ex):
    torch.manual_seed(0); m = fm.VelocityMLP(3); a, n, t = torch.randn(8, 3), torch.randn(8, 3), torch.rand(8)
    assert torch.allclose(ex('ex10_fm').fm_loss(m, a, n, t), fm.fm_loss(m, a, n, t))
