"""Module 06 + claims C-CORR-003/004."""
import numpy as np
import pytest
import torch

from behavior_course.math import cholesky as CH


def test_2x2_by_hand():
    # [[4, 2], [2, 3]] -> l11=2, l21=1, l22=sqrt(2)
    L = CH.cholesky_2x2_by_hand(4, 2, 3)
    assert np.allclose(L, [[2, 0], [1, np.sqrt(2)]])
    assert np.allclose(L @ L.T, [[4, 2], [2, 3]])


def test_manual_matches_numpy():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(6, 6))
    S = A @ A.T + 6 * np.eye(6)
    assert np.allclose(CH.cholesky_manual(S), np.linalg.cholesky(S))


def test_non_spd_raises():
    with pytest.raises(ValueError):
        CH.cholesky_manual(np.array([[1.0, 2.0], [2.0, 1.0]]))
    with pytest.raises(ValueError):
        CH.cholesky_2x2_by_hand(1, 2, 1)


def test_beta_endpoints():
    S = CH.temporal_ar1_correlation(5, 0.9)
    assert np.allclose(CH.shrink(S, 0.0), np.eye(5))  # beta=0 -> identity
    assert np.allclose(CH.shrink(S, 1.0), S)


def test_empirical_covariance_recovers_target():
    target = np.array([[1.0, 0.8, 0.3], [0.8, 1.0, 0.5], [0.3, 0.5, 1.0]])
    L = np.linalg.cholesky(target)
    eps = CH.sample_correlated_noise(L, 200_000, np.random.default_rng(0))
    assert np.allclose(np.cov(eps, rowvar=False), target, atol=0.01)


def test_torch_twin_matches_distribution():
    target = np.array([[1.0, 0.9], [0.9, 1.0]])
    L = torch.tensor(np.linalg.cholesky(target))
    g = torch.Generator().manual_seed(0)
    eps = CH.sample_correlated_noise_torch(L, 100_000, g).numpy()
    assert np.allclose(np.cov(eps, rowvar=False), target, atol=0.02)


def test_production_shape_30x23():
    Sig = np.kron(CH.temporal_ar1_correlation(30, 0.95), np.eye(23))  # SYNTHETIC
    eps = CH.correlated_chunk_noise(Sig, 30, 23, n=4, beta=0.5, rng=np.random.default_rng(0))
    assert eps.shape == (4, 30, 23) and np.isfinite(eps).all()
