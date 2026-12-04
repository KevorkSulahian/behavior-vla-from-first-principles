"""Tests for MiniVLA as built in chapter 09 (minivla.ch09). They use random inputs, so they run without the data."""
import pytest
import torch

from minivla.ch09 import (
    AdaRMSNorm,
    InstructionTokenizer,
    MiniVLA,
    MiniVLAConfig,
    PatchEmbedding,
    default_data_root,
    load_libero_goal,
    make_attn_mask,
)


@pytest.fixture
def setup():
    torch.manual_seed(0)
    tok = InstructionTokenizer(["put the bowl on the plate", "turn on the stove"])
    cfg = MiniVLAConfig(vocab=len(tok))
    model = MiniVLA(cfg).double()
    images = torch.randint(0, 256, (2, 2, 64, 64, 3), dtype=torch.uint8)
    ids, mask = tok.encode(["put the bowl on the plate", "turn on the stove"])
    prefix, pmask = model.embed_prefix(images, ids, mask, torch.randn(2, 8))
    noisy, t = torch.randn(2, cfg.horizon, cfg.action_dim, dtype=torch.float64), torch.rand(2, dtype=torch.float64)
    return model, cfg, images, ids, mask, prefix, pmask, noisy, t


def open_gates(model):
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, AdaRMSNorm):
                m.modulation.weight.normal_(0, 0.1)


def test_tokenizer_pads_with_zero():
    tok = InstructionTokenizer(["a b c", "a d"], max_len=5)
    ids, mask = tok.encode(["a d"])
    assert len(tok) == 5 and ids.tolist() == [[1, 4, 0, 0, 0]] and mask.tolist() == [[True, True, False, False, False]]


def test_patch_tokens():
    emb = PatchEmbedding(64, 8, 16, cameras=2)
    assert emb(torch.zeros(3, 2, 64, 64, 3, dtype=torch.uint8)).shape == (3, 128, 16)


def test_mask_blocks_and_padding():
    mask = make_attn_mask(torch.tensor([[True, True, False, True, True]]), torch.tensor([0, 0, 0, 1, 0]))[0]
    assert not mask[:3, 3:].any()            # the prefix cannot see the action block
    assert mask[3:, [0, 1, 3, 4]].all()      # actions see the real prefix tokens and each other
    assert not mask[[0, 1, 3, 4], 2].any()   # nobody reads the padding token
    assert mask.diagonal().all()             # every token attends to itself (no all -inf rows)


def test_fresh_model_ignores_the_image(setup):
    model, cfg, images, ids, mask, prefix, pmask, noisy, t = setup
    changed = images.clone()
    changed[:, 0] = 255 - changed[:, 0]
    prefix2, _ = model.embed_prefix(changed, ids, mask, torch.randn(2, 8))
    assert torch.equal(model(prefix, pmask, noisy, t), model(prefix2, pmask, noisy, t))


def test_cache_equals_joint_and_prefix_ignores_actions(setup):
    model, cfg, images, ids, mask, prefix, pmask, noisy, t = setup
    open_gates(model)
    joint = model(prefix, pmask, noisy, t)
    assert torch.isfinite(joint).all()
    assert torch.allclose(model.velocity(model.prefix_cache(prefix, pmask), pmask, noisy, t), joint)
    changed = images.clone()
    changed[:, 0, :8, :8] = 255 - changed[:, 0, :8, :8]
    prefix2, _ = model.embed_prefix(changed, ids, mask, torch.randn(2, 8))
    assert not torch.allclose(model(prefix2, pmask, noisy, t), joint)


@pytest.mark.skipif(not default_data_root().exists(), reason="LIBERO-Goal cache not prepared")
def test_libero_cache_layout():
    data = load_libero_goal()
    n = len(data["action"])
    assert data["agent"].shape == (n, 64, 64, 3) and data["state"].shape == (n, 8) and data["action"].shape == (n, 7)
    assert len(data["meta"]["instructions"]) == 10 and set(data["task"]) == set(range(10))
