import torch


def test_mix(ex):
    c = torch.randn(4, 2, 3, 1, 5)
    assert torch.equal(ex('ex18_kvmix').kv_mix(torch.eye(4), torch.zeros(4, 1, 5), c), c)
