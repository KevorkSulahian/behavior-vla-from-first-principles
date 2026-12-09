"""Tests for chapter 19 (minivla.ch19): the multi-sample loss, the paired hook and the variance probe. None needs
the LIBERO data."""
import numpy as np
import torch

from minivla.ch09 import MiniVLA, MiniVLAConfig
from minivla.ch10 import flow_matching_loss
from minivla.ch19 import gradient_variance, multi_sample_flow_loss, multi_sample_loss_hook


def _model_and_batch(B=3):
    cfg = MiniVLAConfig(vocab=10, horizon=4, n_layers=2)
    torch.manual_seed(0)
    model = MiniVLA(cfg)
    for block in model.blocks:                                 # open the zero-initialised gates (chapter 09)
        torch.nn.init.normal_(block.act.attn_norm.modulation.weight, std=0.1)
    b = {"images": torch.randint(0, 256, (B, 2, 64, 64, 3), dtype=torch.uint8),
         "text_ids": torch.randint(1, 10, (B, 16)), "text_mask": torch.ones(B, 16, dtype=torch.bool),
         "state": torch.randn(B, 8), "actions": torch.randn(B, 4, 7)}
    return model, b


def test_one_sample_equals_the_ordinary_loss_and_k_samples_average():
    model, b = _model_and_batch()
    prefix, pmask = model.embed_prefix(b["images"], b["text_ids"], b["text_mask"], b["state"])
    eps, t = torch.randn(3, 3, 4, 7), torch.rand(3, 3)
    one = multi_sample_flow_loss(model, prefix, pmask, b["actions"], eps[:1], t[:1])
    assert torch.allclose(one, flow_matching_loss(model, prefix, pmask, b["actions"], noise=eps[0], t=t[0]), atol=1e-6)
    each = [flow_matching_loss(model, prefix, pmask, b["actions"], noise=eps[k], t=t[k]) for k in range(3)]
    assert torch.allclose(multi_sample_flow_loss(model, prefix, pmask, b["actions"], eps, t),
                          torch.stack(each).mean(), atol=1e-5)


def test_hook_shares_its_first_draw_and_variance_falls():
    model, b = _model_and_batch()
    eps, t = torch.randn(3, 4, 7), torch.rand(3)
    assert torch.allclose(multi_sample_loss_hook(1)(model, b, eps, t),
                          multi_sample_flow_loss(model, *model.embed_prefix(b["images"], b["text_ids"], b["text_mask"],
                                                                            b["state"]), b["actions"], eps[None], t[None]))
    v1 = gradient_variance(model, b, 1, draws=12)
    v8 = gradient_variance(model, b, 8, draws=12)
    assert set(v1) == {"action stream", "VLM and embeddings"}
    assert all(np.isfinite(v) for v in v1.values()) and v8["action stream"] < v1["action stream"]
