"""SYNTHETIC conditional action-chunk task used by Modules 17, 19, 22 experiments.

An 'observation' c in R^2 determines a smooth 30-step, D-dim chunk; a small smooth AR(1)
residual makes the target distribution non-degenerate. Chunks are standardised per (t, d)
(== per-timestamp normalisation), and their empirical correlation is the analogue of the
production 690x690 matrix.
"""

from __future__ import annotations

import math

import numpy as np
import torch

H, D = 30, 2


def clean_chunk(c: torch.Tensor) -> torch.Tensor:
    """c [B, 2] -> deterministic part [B, H, D]."""
    t = torch.linspace(0, 1, H, device=c.device)[None, :]
    d0 = c[:, :1] * t + 0.5 * torch.sin(3 * t + c[:, 1:2])
    d1 = c[:, 1:2] * t**2 - 0.3 * c[:, :1] * torch.cos(2 * t)
    return torch.stack([d0, d1], -1)


def residual(B: int, rho: float = 0.995, sd: float = 0.15, device="cpu") -> torch.Tensor:
    x = torch.empty(B, H, D, device=device)
    x[:, 0] = torch.randn(B, D, device=device)
    s = math.sqrt(1 - rho**2)
    for t in range(1, H):
        x[:, t] = rho * x[:, t - 1] + s * torch.randn(B, D, device=device)
    return sd * x


class ChunkTask:
    def __init__(self, device="cpu", n_stats: int = 20000, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        self.device = device
        c = torch.randn(n_stats, 2, generator=g)
        torch.manual_seed(seed)
        a = (clean_chunk(c) + residual(n_stats)).reshape(n_stats, -1)
        self.mu, self.sd = a.mean(0).to(device), a.std(0).to(device)
        z = ((a.to(device) - self.mu) / self.sd).cpu().numpy()
        self.corr = np.corrcoef(z, rowvar=False)  # [60, 60] empirical correlation

    def sample(self, B):
        c = torch.randn(B, 2, device=self.device)
        a = (clean_chunk(c) + residual(B, device=self.device)).reshape(B, -1)
        return (a - self.mu) / self.sd, c

    def target_mean(self, c):
        return (clean_chunk(c).reshape(c.shape[0], -1) - self.mu) / self.sd

    def noise_L(self, beta: float | None) -> torch.Tensor:
        """None -> independent noise (identity). beta -> chol(beta*C + (1-beta) I)."""
        n = self.corr.shape[0]
        if beta is None:
            return torch.eye(n, device=self.device)
        S = beta * self.corr + (1 - beta) * np.eye(n)
        S = S + 1e-6 * np.eye(n) if beta == 1.0 else S
        return torch.tensor(np.linalg.cholesky(S), dtype=torch.float32, device=self.device)
