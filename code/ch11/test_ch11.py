"""Tests for the FAST tokenizer built in chapter 11 (minivla.ch11). Synthetic chunks, so no data is needed."""
import numpy as np
import scipy.fft as fft

from minivla.ch11 import BytePairEncoder, FASTTokenizer, dct_matrix


def smooth_chunks(n, horizon=16, dim=7, seed=0):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, horizon)[None, :, None]
    return np.tanh(rng.normal(size=(n, 1, dim)) * t + rng.normal(size=(n, 1, dim)) * 0.3)


def test_dct_matrix_is_scipys_orthonormal_dct():
    C = dct_matrix(16)
    x = np.random.default_rng(1).normal(size=(16, 4))
    assert np.allclose(C @ x, fft.dct(x, axis=0, norm="ortho")) and np.allclose(C.T @ C, np.eye(16))


def test_bpe_round_trip_and_first_merge():
    seqs = [[0, 0, 0, 0, 3, 1], [0, 0, 0, 0, 2, 1], [0, 0, 5, 0, 0]]
    bpe = BytePairEncoder(8).fit(seqs)
    assert next(iter(bpe.merges)) == (bpe.base[0], bpe.base[0])
    for s in seqs + [[5, 0, 0, 0, 0, 0, 3]]:
        assert bpe.decode(bpe.encode(s)) == s


def test_tokenizer_compresses_and_round_trips():
    chunks = smooth_chunks(300)
    tok = FASTTokenizer(16, 7, scale=10, vocab_size=256).fit(chunks)
    held = smooth_chunks(50, seed=1)
    lengths = [len(tok.encode(c)) for c in held]
    assert np.mean(lengths) < 112 / 2
    worst = max(np.abs(tok.decode(tok.encode(c)) - c).max() for c in held)
    assert worst < 0.15                      # rounding at scale 10 on a [-1, 1] scale


def test_decode_accepts_any_length():
    tok = FASTTokenizer(16, 7, vocab_size=64).fit(smooth_chunks(50))
    assert tok.decode([]).shape == (16, 7)
    assert tok.decode(tok.encode(smooth_chunks(1)[0]) * 5).shape == (16, 7)
