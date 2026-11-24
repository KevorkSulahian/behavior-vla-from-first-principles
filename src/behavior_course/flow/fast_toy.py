"""Module 11 — a TOY FAST-style action tokenizer: DCT -> scale & round -> byte-pair merges.

TOY_ANALOGUE. The production tokenizer is the trained `UniversalActionProcessor` shipped inside
each checkpoint (assets/.../fast_tokenizer, vocab 1024; C-FAST-001). This toy only teaches the
three ideas: (1) DCT concentrates a smooth chunk's energy in few coefficients, (2) quantisation
makes them integers, mostly 0, (3) BPE merges frequent integer patterns into single tokens.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.fft import dct, idct


def encode_coeffs(chunk: np.ndarray, scale: float = 10.0) -> np.ndarray:
    """chunk [H, D] in [-1, 1] -> integer DCT coefficients [D, H] (per-dim DCT along time)."""
    return np.round(dct(chunk, axis=0, norm="ortho").T * scale).astype(int)


def decode_coeffs(coeffs: np.ndarray, scale: float = 10.0) -> np.ndarray:
    return idct(coeffs.T / scale, axis=0, norm="ortho")


def flatten(coeffs: np.ndarray) -> list[int]:
    """Low-frequency-first interleave across dims (like FAST)."""
    return [int(x) for x in coeffs.T.flatten()]


class ToyBPE:
    def __init__(self, n_merges: int = 50):
        self.n_merges, self.merges = n_merges, []

    def fit(self, seqs: list[list[int]]):
        seqs = [[(x,) for x in s] for s in seqs]
        for _ in range(self.n_merges):
            pairs = Counter(p for s in seqs for p in zip(s, s[1:], strict=False))
            if not pairs:
                break
            (a, b), _ = pairs.most_common(1)[0]
            self.merges.append((a, b))
            seqs = [self._merge(s, a, b) for s in seqs]
        return self

    @staticmethod
    def _merge(s, a, b):
        out, i = [], 0
        while i < len(s):
            if i + 1 < len(s) and s[i] == a and s[i + 1] == b:
                out.append(a + b); i += 2
            else:
                out.append(s[i]); i += 1
        return out

    def encode(self, seq: list[int]) -> list[tuple]:
        s = [(x,) for x in seq]
        for a, b in self.merges:
            s = self._merge(s, a, b)
        return s

    @staticmethod
    def decode(tokens: list[tuple]) -> list[int]:
        return [x for t in tokens for x in t]
