"""Core GeCO + PiBehavior primitives for MiniVLA (H1: Correlated GeCO, H2: Residual-Modulated Execution)."""
from __future__ import annotations

import numpy as np
import torch

from minivla.ch23 import compress_actions

GECO_LAMBDA = 4.0
GECO_ALPHA0 = 0.1
GECO_TAU = 0.4  # exact paper threshold for 16 * 7 = 112 dims


def geco_scale(gamma: torch.Tensor, lam: float = GECO_LAMBDA, alpha0: float = GECO_ALPHA0) -> torch.Tensor:
    """c(gamma) from GeCO Eq. 8: lam for gamma <= alpha0, linear to 0 at gamma = 1."""
    lin = lam * (1.0 - gamma) / (1.0 - alpha0)
    return torch.where(gamma > alpha0, lin, torch.full_like(gamma, lam))


def geco_step_sizes(k_max: int = 10, schedule: str = "e") -> list[float]:
    """App. E geometric step sizes (0.25 -> 0.02 over 10 steps) or App. A.3 schedule."""
    if schedule == "e":
        first, last, n = 0.25, 0.02, 10
        eta = [first * (last / first) ** (k / max(1, n - 1)) for k in range(n)]
        return eta[:k_max] + [last] * max(0, k_max - len(eta))
    if schedule.startswith("geom:"):
        first, last, n = schedule.split(":")[1:]
        first, last, n = float(first), float(last), int(n)
        eta = [first * (last / first) ** (k / max(1, n - 1)) for k in range(n)]
        return eta[:k_max] + [last] * max(0, k_max - len(eta))
    eta = [0.1] + [0.05] * 3 + [0.02] * 12 + [0.01] * 14
    return eta[:k_max] + [0.01] * max(0, k_max - len(eta))


def geco_loss(
    model: torch.nn.Module,
    prefix: torch.Tensor,
    prefix_mask: torch.Tensor,
    actions: torch.Tensor,
    noise: torch.Tensor,
    gamma: torch.Tensor,
    lam: float = GECO_LAMBDA,
    alpha0: float = GECO_ALPHA0,
) -> torch.Tensor:
    """Time-unconditional GeCO training loss: x = gamma * a + (1 - gamma) * eps, target = (eps - a) * c(gamma)."""
    g = gamma[:, None, None].to(actions.dtype)
    x = g * actions + (1.0 - g) * noise
    target = (noise - actions) * geco_scale(g, lam, alpha0)
    t_zero = torch.zeros(len(actions), device=actions.device, dtype=actions.dtype)
    pred = model(prefix, prefix_mask, x, t_zero)
    return (pred - target).square().mean()


@torch.no_grad()
def sample_geco(
    model: torch.nn.Module,
    prefix: torch.Tensor,
    prefix_mask: torch.Tensor,
    k_max: int = 10,
    tau: float = GECO_TAU,
    schedule: str = "e",
    noise: torch.Tensor | None = None,
    noise_fn=None,
    starts: int = 1,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor]:
    """Optimize action chunk from noise using GeCO's time-unconditional field (t = 0).

    Returns (best_chunk [B, H, A], best_final_norm [B], steps_used, step_norms [B, k+1]).
    When starts > 1, runs multiple independent starts and keeps the lowest-residual chunk per batch item.
    """
    cfg = model.cfg
    eta = geco_step_sizes(k_max, schedule)
    cache = model.prefix_cache(prefix, prefix_mask)
    B = len(prefix)
    t_zero = torch.zeros(B, device=prefix.device, dtype=prefix.dtype)

    best_x = None
    best_r = None
    best_k = 0
    best_hist = None

    for s_idx in range(starts):
        if noise is not None and s_idx == 0:
            x = noise.to(prefix.device, prefix.dtype)
        else:
            z = torch.randn((B, cfg.horizon, cfg.action_dim), generator=generator).to(prefix.device, prefix.dtype)
            x = noise_fn(z) if noise_fn is not None else z
        hist = []
        k = 0
        while True:
            f = model.velocity(cache, prefix_mask, x, t_zero)
            r = f.float().flatten(1).norm(dim=1)
            hist.append(r)
            if k >= k_max or bool((r < tau).all()):
                break
            x = x - eta[k] * f
            k += 1
        hist_t = torch.stack(hist, dim=1)
        if best_x is None:
            best_x, best_r, best_k, best_hist = x.clone(), r.clone(), k, hist_t
        else:
            better = r < best_r
            best_x[better] = x[better]
            best_r[better] = r[better]
            if bool(better.any()):
                best_k = max(best_k, k)

    return best_x, best_r, best_k, best_hist


class GeCOExecutor:
    """Closed-loop LIBERO executor for MiniVLA-GeCO with residual logging and H2 adaptive control."""

    def __init__(
        self,
        model: torch.nn.Module,
        stats: dict,
        text_ids: torch.Tensor,
        text_mask: torch.Tensor,
        execute: int = 8,
        k_max: int = 10,
        tau: float = GECO_TAU,
        schedule: str = "e",
        speedup: float = 1.0,
        adaptive_speed: bool = False,
        adaptive_replan: bool = False,
        replan_starts: int = 4,
        r_threshold: float | None = None,
        recover_lift: bool = False,
        lift_ticks: int = 4,
        lift_cooldown: int = 3,
        closed_below: float | None = None,
        noise_fn=None,
        device: str = "cpu",
        seed: int = 0,
    ):
        self.model = model.eval()
        self.stats = stats
        self.text_ids = text_ids
        self.text_mask = text_mask
        self.execute = execute
        self.k_max = k_max
        self.tau = tau
        self.schedule = schedule
        self.speedup = speedup
        self.adaptive_speed = adaptive_speed
        self.adaptive_replan = adaptive_replan
        self.replan_starts = replan_starts
        self.r_threshold = r_threshold
        self.recover_lift = recover_lift
        self.lift_ticks = lift_ticks
        self.lift_cooldown = lift_cooldown
        self.closed_below = closed_below
        self.noise_fn = noise_fn
        self.device = device
        self.seed = seed
        self.reset(0)

    def reset(self, task: int, episode: int = 0) -> None:
        self.task = task
        self.queue: list[np.ndarray] = []
        self.calls = 0
        self.retries = 0
        self.slow_calls = 0
        self.replan_calls = 0
        self.lift_calls = 0
        self._last_lift_call = -999
        self.residuals: list[float] = []
        self.steps_per_call: list[int] = []
        self.gen = torch.Generator().manual_seed(self.seed * 100_003 + task * 1_009 + episode)

    @torch.no_grad()
    def _plan(self, images: np.ndarray, state: np.ndarray) -> tuple[np.ndarray, float]:
        imgs = torch.as_tensor(np.asarray(images)[None], device=self.device)
        st = torch.as_tensor(np.asarray(state, dtype=np.float32)[None], device=self.device)
        prefix, pmask = self.model.embed_prefix(
            imgs,
            self.text_ids[self.task][None].to(self.device),
            self.text_mask[self.task][None].to(self.device),
            st,
        )
        chunk, r, k_used, _ = sample_geco(
            self.model, prefix, pmask, k_max=self.k_max, tau=self.tau,
            schedule=self.schedule, noise_fn=self.noise_fn, starts=1, generator=self.gen,
        )
        res = float(r[0].item())

        # H2b: if residual spikes above ID threshold, run extra starts and keep lowest-residual chunk
        if self.adaptive_replan and self.r_threshold is not None and res > self.r_threshold:
            self.replan_calls += 1
            chunk2, r2, k2, _ = sample_geco(
                self.model, prefix, pmask, k_max=self.k_max + 5, tau=self.tau,
                schedule=self.schedule, noise_fn=self.noise_fn,
                starts=self.replan_starts, generator=self.gen,
            )
            if float(r2[0].item()) < res:
                chunk, res, k_used = chunk2, float(r2[0].item()), k2

        self.residuals.append(res)
        self.steps_per_call.append(int(k_used))
        raw = chunk[0].float().cpu().numpy() * self.stats["std"] + self.stats["mean"]
        return raw, res

    def act(self, images: np.ndarray, state: np.ndarray) -> np.ndarray:
        if not self.queue:
            raw, res = self._plan(images, state)
            self.calls += 1
            # H2c: physical recovery — on high-confidence residual spike, lift + reopen gripper for a fresh approach
            if (
                self.recover_lift
                and self.r_threshold is not None
                and res > self.r_threshold
                and (self.calls - self._last_lift_call) >= self.lift_cooldown
            ):
                self.lift_calls += 1
                self._last_lift_call = self.calls
                retreat = np.array([0.0, 0.0, 0.4, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
                self.queue = [retreat.copy() for _ in range(self.lift_ticks)]
                return np.clip(self.queue.pop(0), -1.0, 1.0)
            # H2a: adaptive speed — compress when confident, execute 1.0x when uncertain
            use_speedup = self.speedup
            if self.adaptive_speed and self.r_threshold is not None and res > self.r_threshold:
                use_speedup = 1.0
                self.slow_calls += 1
            planned_len = min(self.model.cfg.horizon, int(round(self.execute * use_speedup)))
            planned = raw[:planned_len]
            if planned_len != self.execute:
                planned = compress_actions(planned, self.execute)
            if self.closed_below is not None and state[6] - state[7] < self.closed_below and planned[0, 6] > 0:
                planned = planned.copy()
                planned[:, 6] = -1.0
                self.retries += 1
            self.queue = list(planned)
        return np.clip(self.queue.pop(0), -1.0, 1.0)
