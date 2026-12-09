"""Tests for chapter 20 (minivla.ch20): FAST token tables, the FAST prefix and the joint loss. None needs the data."""
import numpy as np
import torch

from minivla.ch09 import MiniVLAConfig
from minivla.ch11 import FASTTokenizer
from minivla.ch20 import MiniVLAFAST, fast_aux_loss, fast_token_table


def _model():
    torch.manual_seed(0)
    return MiniVLAFAST(MiniVLAConfig(vocab=10, horizon=4, n_layers=2), fast_vocab=40)


def _prefix(model, B=2):
    images = torch.randint(0, 256, (B, 2, 64, 64, 3), dtype=torch.uint8)
    ids, mask = torch.randint(1, 10, (B, 16)), torch.ones(B, 16, dtype=torch.bool)
    return model.embed_prefix(images, ids, mask, torch.randn(B, 8))


def test_token_table_pads_and_truncates():
    rng = np.random.default_rng(0)
    chunks = np.cumsum(rng.normal(size=(60, 4, 7)), 1)
    tok = FASTTokenizer(4, 7, vocab_size=300).fit(chunks)
    table, truncated = fast_token_table(tok, chunks[:5], max_tokens=6)
    assert table.shape == (5, 6) and ((table >= -1) & (table < 300)).all()
    full = [len(tok.encode(c)) for c in chunks[:5]]
    assert np.isclose(truncated, np.mean([n > 6 for n in full]))


def test_actions_cannot_see_fast_tokens_and_predictions_are_causal():
    model = _model().eval()
    prefix, pmask = _prefix(model)
    tokens = torch.tensor([[1, 2, 3, -1], [4, 5, 6, 7]])
    with torch.no_grad():
        cache, logits = model.prefix_with_fast(prefix, pmask, tokens)
        alone = model.prefix_cache(prefix, pmask)
        other = tokens.clone()
        other[:, 1] = 30
        _, logits2 = model.prefix_with_fast(prefix, pmask, other)
    assert all(torch.allclose(a[0], b[0], atol=1e-5) and torch.allclose(a[1], b[1], atol=1e-5)
               for a, b in zip(cache, alone, strict=True))
    assert logits.shape == (2, 4, 40) and torch.equal(logits[:, :2], logits2[:, :2])
    assert not torch.equal(logits[:, 2], logits2[:, 2])


def test_loss_parts_and_weight():
    model = _model()
    prefix, pmask = _prefix(model)
    tokens = torch.tensor([[1, 2, 3, -1], [4, 5, 6, 7]])
    a, eps, t = torch.randn(2, 4, 7), torch.randn(2, 4, 7), torch.rand(2)
    total, flow, ce, acc = fast_aux_loss(model, prefix, pmask, a, tokens, eps, t, weight=0.5)
    assert torch.isclose(total, flow + 0.5 * ce) and ce > 0 and 0 <= acc <= 1
    total.backward()
    assert model.fast_head.weight.grad.abs().sum() > 0
