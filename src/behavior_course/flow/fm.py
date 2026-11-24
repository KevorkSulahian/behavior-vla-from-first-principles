"""Modules 10, 17, 19 — flow matching from first principles, correlated noise, multi-sample FM.

Convention = PiBehavior's (C-FLOW-001):  t=1 is NOISE, t=0 is DATA.
    x_t = t * eps + (1 - t) * a          target velocity  u = eps - a   (dx/dt)
Sampling integrates from t=1 to t=0 with dt = -1/num_steps:  x <- x + dt * v(x, t).
Training time t ~ Beta(1.5, 1) * 0.999 + 0.001 (C-FLOW-002).  (Lipman et al. use the opposite
direction; the two are identical after t -> 1-t and u -> -u.)
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

# ---------------------------------------------------------------- scalar hand example


def interpolate(a, eps, t):
    return t * eps + (1 - t) * a


def target_velocity(a, eps):
    return eps - a


def euler_sample(velocity_fn, x1, num_steps: int = 20, cond=None):
    """Integrate dx/dt = v from t=1 to t=0. Returns the trajectory [num_steps+1, ...]."""
    dt = -1.0 / num_steps
    x, t = x1, 1.0
    traj = [x]
    for _ in range(num_steps):
        x = x + dt * velocity_fn(x, t, cond)
        t = t + dt
        traj.append(x)
    return traj


def sample_time(n: int) -> torch.Tensor:
    """PiBehavior training-time distribution: Beta(1.5, 1) * 0.999 + 0.001 (mass toward t=1).
    Uses torch's global RNG (seed with torch.manual_seed)."""
    d = torch.distributions.Beta(torch.tensor(1.5), torch.tensor(1.0))
    return d.sample((n,)) * 0.999 + 0.001


# ---------------------------------------------------------------- small velocity network


def sincos(t: torch.Tensor, dim: int = 16, min_period: float = 4e-3, max_period: float = 4.0):
    """Sine-cosine time embedding with openpi's period range (posemb_sincos)."""
    frac = torch.linspace(0, 1, dim // 2, device=t.device)
    period = min_period * (max_period / min_period) ** frac
    ang = t[:, None] * (2 * math.pi / period[None])
    return torch.cat([ang.sin(), ang.cos()], -1)


class VelocityMLP(nn.Module):
    def __init__(self, x_dim: int, cond_dim: int = 0, hidden: int = 128, t_dim: int = 16):
        super().__init__()
        self.t_dim = t_dim
        self.net = nn.Sequential(nn.Linear(x_dim + cond_dim + t_dim, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, x_dim))

    def forward(self, x, t, cond=None):
        if not torch.is_tensor(t) or t.ndim == 0:
            t = torch.full((x.shape[0],), float(t), device=x.device)
        parts = [x, sincos(t, self.t_dim)] + ([cond] if cond is not None else [])
        return self.net(torch.cat(parts, -1))


def fm_loss(model, a, noise, t, cond=None):
    x_t = t[:, None] * noise + (1 - t[:, None]) * a
    return ((model(x_t, t, cond) - (noise - a)) ** 2).mean()


def train_fm(model, data_fn, noise_fn, steps=2000, batch=256, lr=2e-3, seed=0, num_flow_samples=1, log_every=0):
    """Generic trainer. data_fn(batch) -> (a, cond). noise_fn(n) -> eps.
    num_flow_samples > 1 reuses the same (a, cond) with K fresh (t, eps) pairs (Module 19)."""
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist = []
    for s in range(steps):
        a, cond = data_fn(batch)
        loss = 0.0
        for _ in range(num_flow_samples):
            loss = loss + fm_loss(model, a, noise_fn(a.shape[0]), sample_time(a.shape[0]), cond)
        loss = loss / num_flow_samples
        opt.zero_grad(); loss.backward(); opt.step()
        hist.append(float(loss.detach()))
        if log_every and s % log_every == 0:
            print(s, hist[-1])
    return hist


@torch.no_grad()
def sample(model, x1, num_steps=20, cond=None):
    return euler_sample(lambda x, t, c: model(x, t, c), x1, num_steps, cond)[-1]


# ---------------------------------------------------------------- 2-D toy data


def two_moons(n: int, rng: np.random.Generator, noise: float = 0.05) -> np.ndarray:
    k = rng.integers(0, 2, n)
    th = rng.uniform(0, np.pi, n)
    x = np.where(k == 0, np.cos(th), 1 - np.cos(th))
    y = np.where(k == 0, np.sin(th), 0.5 - np.sin(th))
    return np.stack([x, y], 1) + noise * rng.standard_normal((n, 2))


# ---------------------------------------------------------------- Module 17: the smoothing shortcut


def ar1_chunk(n: int, horizon: int, rho: float, rng: np.random.Generator) -> np.ndarray:
    """Stationary AR(1) action signals with unit variance and adjacent correlation rho."""
    x = np.empty((n, horizon))
    x[:, 0] = rng.standard_normal(n)
    for t in range(1, horizon):
        x[:, t] = rho * x[:, t - 1] + math.sqrt(1 - rho**2) * rng.standard_normal(n)
    return x


def shortcut_estimate(x_t: np.ndarray, t: float) -> np.ndarray:
    """The 'cheat' a denoiser can learn WITHOUT looking at the observation: low-pass the noisy
    chunk (independent noise is high-frequency, a smooth signal is low-frequency) and undo the
    (1-t) scaling. Here: replace every element with the chunk mean."""
    return np.repeat(x_t.mean(axis=1, keepdims=True), x_t.shape[1], axis=1) / max(1 - t, 1e-6)


def shortcut_mse(rho: float, t: float, correlated_noise: bool, n: int = 4000, horizon: int = 30, seed: int = 0) -> dict:
    """How much the smoothing shortcut recovers the clean signal, from x_t alone.

    Returns MSE of the trivial guess (0), and of the shortcut. If noise shares the action's
    correlation structure, smoothing no longer separates signal from noise -> shortcut fails.
    """
    rng = np.random.default_rng(seed)
    a = ar1_chunk(n, horizon, rho, rng)
    eps = ar1_chunk(n, horizon, rho, rng) if correlated_noise else rng.standard_normal((n, horizon))
    x_t = interpolate(a, eps, t)
    est = shortcut_estimate(x_t, t)
    # optimal linear shrinkage of the shortcut toward 0 (what a trained net would learn)
    c = float((est * a).sum() / max((est * est).sum(), 1e-12))
    return {"mse_zero": float((a**2).mean()), "mse_shortcut": float(((c * est - a) ** 2).mean())}


def correlated_noise_fn(L: torch.Tensor):
    """noise_fn for train_fm drawing eps = z L^T (production row form)."""
    return lambda n: torch.randn(n, L.shape[0]) @ L.T


# ---------------------------------------------------------------- Module 19: gradient variance


def grad_variance(model, a, cond, K: int, noise_fn, reps: int = 30, seed: int = 0) -> float:
    """Variance (trace) of the minibatch gradient when averaging K (t, eps) draws per sample."""
    torch.manual_seed(seed)
    grads = []
    for _ in range(reps):
        model.zero_grad()
        loss = sum(fm_loss(model, a, noise_fn(a.shape[0]), sample_time(a.shape[0]), cond) for _ in range(K)) / K
        loss.backward()
        grads.append(torch.cat([p.grad.flatten() for p in model.parameters()]).clone())
    G = torch.stack(grads)
    return float(G.var(0).sum())
