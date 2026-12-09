"""Tests for chapter 15 (minivla.ch15): reachability, the isolated and leaking prefix masks, and the joint loss. None
of them needs the LIBERO data."""
import numpy as np
import torch

from minivla.ch09 import MiniVLAConfig
from minivla.ch15 import MiniVLAStageHead, reachable, stage_head_loss


def test_reachable_follows_paths_and_keeps_the_residual():
    chain = np.zeros((3, 3), dtype=bool)
    chain[1, 0] = chain[2, 1] = True                      # 2 reads 1, 1 reads 0
    assert not reachable(chain, 1)[2, 0] and reachable(chain, 2)[2, 0]
    assert reachable(chain, 1).diagonal().all() and not reachable(chain, 5)[0, 2]


def _head_logits(model, stage):
    torch.manual_seed(1)
    images = torch.randint(0, 256, (2, 2, 64, 64, 3), dtype=torch.uint8)
    words, mask = torch.randint(1, 10, (2, 16)), torch.ones(2, 16, dtype=torch.bool)
    mask[1, 8:] = False
    prefix, pmask = model.embed_prefix(images, words, mask, torch.randn(2, 8), torch.tensor([1, 4]), stage)
    return model.predict_stage(prefix, pmask), prefix, pmask


def test_block_mask_isolates_the_head_exactly_and_no_mask_leaks():
    cfg = MiniVLAConfig(vocab=10, horizon=4, n_layers=2)
    for isolate in (True, False):
        torch.manual_seed(0)
        model = MiniVLAStageHead(cfg, isolate=isolate).eval()
        a, prefix, pmask = _head_logits(model, torch.tensor([0, 1]))
        b, _, _ = _head_logits(model, torch.tensor([3, 2]))
        assert torch.equal(a, b) == isolate
        P = pmask.shape[1]
        assert reachable(model._masks(pmask, 0)[0][0].numpy(), 2)[: P - 2, P - 2].any() == (not isolate)


def test_actions_still_see_the_stage_and_loss_runs():
    cfg = MiniVLAConfig(vocab=10, horizon=4, n_layers=1)
    model = MiniVLAStageHead(cfg, isolate=True)
    _, prefix, pmask = _head_logits(model, torch.tensor([0, 1]))
    mask, _ = model._masks(pmask, 4)
    P = pmask.shape[1]
    assert mask[:, P:, P - 2].all()                       # the action tokens read the stage token
    total, fm, ce, acc = stage_head_loss(model, prefix, pmask, torch.randn(2, 4, 7), torch.tensor([0, 1]))
    total.backward()
    assert torch.isfinite(total) and model.stage_head.weight.grad.abs().sum() > 0 and 0 <= acc <= 1
