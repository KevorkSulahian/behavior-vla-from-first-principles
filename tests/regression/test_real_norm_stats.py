"""VERIFIED_CHECKPOINT facts from checkpoint_2 norm_stats.json (claims C-CORR-001/005/006, C-ACT-002)."""
import numpy as np

from behavior_course.math.cholesky import shrink

REAL = [i for i in range(960) if i % 32 < 23]
PAD = [i for i in range(960) if i % 32 >= 23]


def test_matrix_is_960_padded_not_690(real_corr):
    S = real_corr["Sigma"]
    assert S.shape == (960, 960)
    assert np.allclose(S[np.ix_(PAD, PAD)], np.eye(len(PAD)), atol=1e-5)
    assert np.abs(S[np.ix_(PAD, REAL)]).max() == 0.0


def test_dim6_constant_so_nontrivial_is_660(real_corr):
    S = real_corr["Sigma"]
    const = [i for i in REAL if np.abs(np.delete(S[i], i)).max() < 1e-8]
    assert sorted({i % 32 for i in const}) == [6] and len(const) == 30
    assert np.array(real_corr["stats"]["std"])[6] == 0.0


def test_unshrunk_nearly_singular_shrunk_well_conditioned(real_corr):
    Sr = real_corr["Sigma"][np.ix_(REAL, REAL)]
    assert np.linalg.eigvalsh(Sr).min() < 1e-5
    assert np.linalg.eigvalsh(shrink(Sr, 0.5)).min() >= 0.5 - 1e-9


def test_strong_temporal_correlation(real_corr):
    S = real_corr["Sigma"]
    for d, lo in [(0, 0.98), (7, 0.9), (14, 0.99), (22, 0.99)]:
        assert S[d, 32 + d] > lo
