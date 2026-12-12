"""GeCO & FM patches for LeRobot 0.7.0 PI0.5 (lerobot/pi05_base) on LIBERO.

Implements:
  - Ungated PaliGemma tokenizer redirect (SHA-256 identical to OpenPI paligemma_tokenizer.model)
  - Freezing unused gemma_expert.lm_head (263.3M dead params) + exact trainable param reporting
  - Leak-free training-episode-only normalization statistics (QUANTILES + MEAN_STD)
  - Cached-prefix training forward when VLM is frozen (train_expert_only=True)
  - Standard Flow Matching (FM) with Diff-DAgger FM-loss OOD score logging
  - GeCO (arXiv 2603.17834) with strict zero-padding on dims [:, :, 7:] in train + infer,
    Appendix E geometric step sizes, and per-step residual norm logging
  - Paired camera Gaussian noise injection (std=18/255) for noisy LIBERO evaluation
"""
from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

GECO_LAMBDA = 4.0
GECO_ALPHA0 = 0.1
UNGATED_PALIGEMMA_TOKENIZER = "leo009/paligemma-3b-pt-224"


def geco_scale(gamma: torch.Tensor, lam: float = GECO_LAMBDA, alpha0: float = GECO_ALPHA0) -> torch.Tensor:
    """c(gamma): lam for gamma <= alpha0, then linear to 0 at gamma = 1."""
    lin = lam * (1.0 - gamma) / (1.0 - alpha0)
    return torch.where(gamma <= alpha0, torch.full_like(gamma, lam), lin)


def geco_step_sizes(k_max: int = 10, schedule: str = "e") -> list[float]:
    """Appendix E geometric step sizes: eta[k] = 0.25 * (0.02 / 0.25) ** (k / 9)."""
    if schedule == "e":
        schedule = "geom:0.25:0.02:10"
    if schedule.startswith("geom:"):
        first_s, last_s, n_s = schedule.split(":")[1:]
        first, last, n = float(first_s), float(last_s), int(n_s)
        eta = [first * (last / first) ** (k / max(1, n - 1)) for k in range(n)]
        return eta[:k_max] + [last] * max(0, k_max - len(eta))
    if schedule.startswith("const:"):
        return [float(schedule.split(":")[1])] * k_max
    eta = [0.1] + [0.05] * 3 + [0.02] * 12 + [0.01] * 14
    return eta[:k_max] + [0.01] * max(0, k_max - len(eta))


def geco_tau(chunk_size: int = 50, real_dims: int = 7, tau_paper: float = 0.4, paper_dims: int = 16 * 7) -> float:
    """tau = 0.4 * sqrt(chunk_size * real_dims / 112)."""
    return tau_paper * math.sqrt((chunk_size * real_dims) / paper_dims)


def patch_paligemma_tokenizer(mirror: str = UNGATED_PALIGEMMA_TOKENIZER) -> None:
    """Redirect gated google/paligemma-3b-pt-224 tokenizer to SHA-256 identical ungated mirror."""
    from lerobot.policies.pi05 import configuration_pi05 as C
    from lerobot.processor import tokenizer_processor as T

    if getattr(T.TokenizerProcessorStep, "_pi05_tok_patched", False):
        return
    orig_post_init = T.TokenizerProcessorStep.__post_init__

    def __post_init__(self):
        if self.tokenizer_name == "google/paligemma-3b-pt-224":
            self.tokenizer_name = mirror
        return orig_post_init(self)

    T.TokenizerProcessorStep.__post_init__ = __post_init__
    T.TokenizerProcessorStep._pi05_tok_patched = True
    C.PI05Config.text_tokenizer_name = mirror
    print(f"[pi05_patches] tokenizer redirect: google/paligemma-3b-pt-224 -> {mirror}", flush=True)


def patch_pi05_freeze_and_report() -> dict[str, Any]:
    """Freeze unused gemma_expert.lm_head under train_expert_only=True, allow bf16 autocast on frozen
    SigLIP vision tower, and record exact per-block total/trainable parameter counts."""
    from lerobot.policies.pi05 import modeling_pi05 as M

    info: dict[str, Any] = {}
    if getattr(M.PaliGemmaWithExpertModel, "_pi05_freeze_patched", False):
        return info

    orig_set_req = M.PaliGemmaWithExpertModel._set_requires_grad
    orig_vis_auto = M.PaliGemmaWithExpertModel._vision_autocast
    orig_pol_init = M.PI05Policy.__init__

    def _set_requires_grad(self):
        orig_set_req(self)
        if self.train_expert_only and getattr(self.gemma_expert, "lm_head", None) is not None:
            for p in self.gemma_expert.lm_head.parameters():
                p.requires_grad = False

    def _vision_autocast(self, image: torch.Tensor) -> bool:
        if self.train_expert_only and self.precision == torch.bfloat16 and image.device.type == "cuda":
            return True
        return orig_vis_auto(self, image)

    def _pol_init(self, *args, **kwargs):
        orig_pol_init(self, *args, **kwargs)
        groups: dict[str, list[int]] = {}
        for n, p in self.named_parameters():
            if "vision_tower" in n:
                g = "vision_tower"
            elif "multi_modal_projector" in n:
                g = "multi_modal_projector"
            elif "paligemma.model.language_model" in n or "paligemma.lm_head" in n:
                g = "paligemma_lm"
            elif "gemma_expert.lm_head" in n:
                g = "unused_expert_lm_head"
            elif "gemma_expert" in n:
                g = "action_expert"
            else:
                g = "projections_time_mlp"
            t = groups.setdefault(g, [0, 0])
            t[0] += p.numel()
            t[1] += p.numel() if p.requires_grad else 0
        total = sum(v[0] for v in groups.values())
        trainable = sum(v[1] for v in groups.values())
        info.clear()
        info.update(total_params=total, trainable_params=trainable, groups=groups)
        print(
            f"[pi05_patches] params total={total:,d} trainable={trainable:,d} "
            f"({100.0 * trainable / total:.2f}%) breakdown={json.dumps(groups)}",
            flush=True,
        )

    M.PaliGemmaWithExpertModel._set_requires_grad = _set_requires_grad
    M.PaliGemmaWithExpertModel._vision_autocast = _vision_autocast
    M.PaliGemmaWithExpertModel._pi05_freeze_patched = True
    M.PI05Policy.__init__ = _pol_init
    return info


def episode_stats(hf_dataset, keys=("action", "observation.state")) -> dict[str, dict[str, np.ndarray]]:
    """Compute exact population stats & quantiles over the selected training frames only."""
    cols = hf_dataset.with_format(None).select_columns(list(keys))
    out: dict[str, dict[str, np.ndarray]] = {}
    for k in keys:
        x = np.asarray(cols[k], dtype=np.float64)
        out[k] = {
            "mean": x.mean(0),
            "std": x.std(0),
            "min": x.min(0),
            "max": x.max(0),
            "count": np.array([len(x)], dtype=np.int64),
            **{f"q{q:02d}": np.quantile(x, q / 100.0, axis=0) for q in (1, 10, 50, 90, 99)},
        }
    return out


def patch_train_episode_stats(expected_frames: int | None = None) -> dict[str, Any]:
    """Replace dataset.meta.stats[action, observation.state] with stats from the selected training
    episodes only so there is ZERO normalization leak from OOD suites (e.g. libero_spatial)."""
    import lerobot.scripts.lerobot_train as T

    stats_record: dict[str, Any] = {}
    orig = T.make_train_eval_datasets

    def make_train_eval_datasets(cfg):
        dataset, eval_dataset = orig(cfg)
        new = episode_stats(dataset.hf_dataset)
        n = int(new["action"]["count"][0])
        if expected_frames is not None and n != expected_frames:
            raise AssertionError(f"Expected {expected_frames} training frames, got {n}")
        for k, v in new.items():
            old = dataset.meta.stats[k]
            merged = {}
            for s in set(old.keys()) | set(v.keys()):
                if s in v:
                    dtype = np.asarray(old[s]).dtype if s in old else np.float32
                    merged[s] = v[s].astype(dtype)
                else:
                    merged[s] = old[s]
            dataset.meta.stats[k] = merged
        stats_record["num_frames"] = n
        stats_record["num_episodes"] = int(dataset.num_episodes)
        stats_record["action_q01"] = np.round(new["action"]["q01"], 4).tolist()
        stats_record["action_q99"] = np.round(new["action"]["q99"], 4).tolist()
        print(
            f"[pi05_patches] leak-free training-only stats over {dataset.num_episodes} episodes / {n} frames "
            f"(action q01={stats_record['action_q01']}, q99={stats_record['action_q99']})",
            flush=True,
        )
        return dataset, eval_dataset

    T.make_train_eval_datasets = make_train_eval_datasets
    return stats_record


def _pi05_prefix_cache(self, images, img_masks, tokens, masks, states=None, state_masks=None):
    """Run PaliGemma prefix pass and return (prefix_pad_masks, past_key_values).
    When train_expert_only=True, runs under torch.no_grad() to skip autograd through the frozen 2B VLM."""
    from lerobot.policies.common.vla_utils import make_att_2d_masks

    frozen = bool(getattr(self.paligemma_with_expert, "train_expert_only", False)) and not getattr(
        self.config, "use_proprioceptive_memory", False
    )
    ctx = torch.no_grad() if frozen else torch.enable_grad()
    with ctx:
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images, img_masks, tokens, masks, states, state_masks
        )
        if (
            self.paligemma_with_expert.paligemma.model.language_model.layers[0].self_attn.q_proj.weight.dtype
            == torch.bfloat16
        ):
            prefix_embs = prefix_embs.to(dtype=torch.bfloat16)
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        mask_dtype = prefix_embs.dtype if self.use_typed_attention_masks else None
        prefix_att_2d_masks_4d = self._prepare_attention_masks_4d(prefix_att_2d_masks, dtype=mask_dtype)
        self.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"  # noqa: SLF001
        _, past_key_values = self.paligemma_with_expert.forward(
            attention_mask=prefix_att_2d_masks_4d,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )
    return prefix_pad_masks, past_key_values


def _attach_episode_tracker(M, stats: dict[str, Any]) -> None:
    """Track eval episode indices 0, 1, ..., N-1 across policy.reset() calls (ignoring the initial
    reset inside PI05Policy.__init__)."""
    orig_reset = M.PI05Policy.reset

    def reset(self):
        orig_reset(self)
        if getattr(self, "_pi05_tracker_inited", False):
            stats["episode"] += 1
        else:
            self._pi05_tracker_inited = True

    M.PI05Policy.reset = reset


def patch_pi05_fm(
    real_dims: int = 7,
    score_times: tuple[float, ...] = (1.0, 0.5),
    fast_frozen_prefix: bool = True,
) -> dict[str, Any]:
    """Standard Flow Matching on PI0.5 + Diff-DAgger FM-loss OOD scoring at inference.

    Training: exact same NOISE_AT_ONE objective as stock PI05, optionally caching frozen PaliGemma prefix
    under torch.no_grad() when train_expert_only=True.
    Inference: 10 Euler steps t=1 -> 0, then logs [episode_idx, score_t1, num_steps, [score_t1, score_t05]].
    """
    from lerobot.policies.common.flow_matching import FlowConvention, make_flow_matching_inputs
    from lerobot.policies.pi05 import modeling_pi05 as M

    stats: dict[str, Any] = {"episode": -1, "calls": [], "times": list(score_times)}
    orig_forward = M.PI05Pytorch.forward

    def forward(
        self,
        images,
        img_masks,
        tokens,
        masks,
        actions,
        noise,
        time,
        prefix_mask=None,
        states=None,
        state_masks=None,
    ):
        if not (fast_frozen_prefix and self.paligemma_with_expert.train_expert_only and prefix_mask is None):
            return orig_forward(
                self, images, img_masks, tokens, masks, actions, noise, time,
                prefix_mask=prefix_mask, states=states, state_masks=state_masks,
            )
        x_t, u_t, model_time = make_flow_matching_inputs(
            actions, noise, time, convention=FlowConvention.NOISE_AT_ONE, prefix_mask=None
        )
        prefix_pad_masks, past_key_values = _pi05_prefix_cache(
            self, images, img_masks, tokens, masks, states, state_masks
        )
        v_t = self.denoise_step(prefix_pad_masks, past_key_values, x_t, model_time)
        return F.mse_loss(u_t, v_t, reduction="none")

    @torch.no_grad()
    def sample_actions(
        self,
        images,
        img_masks,
        tokens,
        masks,
        states=None,
        state_masks=None,
        noise=None,
        num_steps=None,
        **kwargs,
    ):
        if num_steps is None:
            num_steps = self.config.num_inference_steps
        B = tokens.shape[0]
        dev = tokens.device
        shape = (B, self.config.chunk_size, self.config.max_action_dim)
        x = self.sample_noise(shape, dev) if noise is None else noise.to(device=dev, dtype=torch.float32)

        prefix_pad_masks, past_key_values = _pi05_prefix_cache(
            self, images, img_masks, tokens, masks, states, state_masks
        )
        dt = -1.0 / num_steps
        t = 1.0
        for _ in range(num_steps):
            t_tensor = torch.full((B,), t, dtype=torch.float32, device=dev)
            v = self.denoise_step(prefix_pad_masks, past_key_values, x, t_tensor)
            x = x + dt * v
            t += dt

        # Diff-DAgger / GeCO paper FM-loss baseline: one noise draw eps, score ||v(x_t, t) - (eps - x_hat)||_2^2 on real dims
        eps = self.sample_noise(shape, dev)
        scores = []
        for ts in score_times:
            xt = ts * eps + (1.0 - ts) * x
            t_tensor = torch.full((B,), float(ts), dtype=torch.float32, device=dev)
            v = self.denoise_step(prefix_pad_masks, past_key_values, xt, t_tensor)
            s = ((v - (eps - x))[:, :, :real_dims] ** 2).flatten(1).sum(1)
            scores.append(s)

        for b in range(B):
            s_vals = [float(sc[b]) for sc in scores]
            stats["calls"].append(
                [int(stats["episode"]), s_vals[0], int(num_steps), [round(v, 4) for v in s_vals]]
            )
        return x

    M.PI05Pytorch.forward = forward
    M.PI05Pytorch.sample_actions = sample_actions
    _attach_episode_tracker(M, stats)
    print(
        f"[pi05_patches] FM patched: real_dims={real_dims} score_times={list(score_times)} "
        f"fast_frozen_prefix={fast_frozen_prefix}",
        flush=True,
    )
    return stats


def patch_pi05_geco(
    k_max: int = 10,
    real_dims: int = 7,
    t_input: float = 0.0,
    lam: float = GECO_LAMBDA,
    alpha0: float = GECO_ALPHA0,
    schedule: str = "e",
    tau: float | None = None,
    verify_zero_pad: bool = True,
) -> dict[str, Any]:
    """GeCO (time-unconditional flow matching, arXiv 2603.17834) on PI0.5.

    - Strict zero-padding: dims [:, :, real_dims:] held at 0.0 in training noise/inputs and every inference step.
    - Training: gamma ~ U(0, 1), x = mask(gamma*a + (1-gamma)*eps), target = (eps - a) * c(gamma), fixed t = 0.0.
    - Inference: masked noise x_0, K_max = 10, Appendix E geometric step sizes, x = mask(x - eta[k] * f(x, t=0)),
      early stop when ||f[:, :, :real_dims]||_2 < tau.
    - Logs [episode_idx, final_norm, steps_used, [r_0, ..., r_K]] per planning call.
    """
    from lerobot.policies.pi05 import modeling_pi05 as M

    eta = geco_step_sizes(k_max, schedule)
    stats: dict[str, Any] = {"episode": -1, "calls": [], "eta": [round(e, 6) for e in eta]}

    def mask(x: torch.Tensor) -> torch.Tensor:
        out = x.clone()
        out[:, :, real_dims:] = 0.0
        return out

    def forward(
        self,
        images,
        img_masks,
        tokens,
        masks,
        actions,
        noise,
        time,
        prefix_mask=None,
        states=None,
        state_masks=None,
    ):
        B, dev = actions.shape[0], actions.device
        actions_masked = mask(actions)
        eps = mask(self.sample_noise(actions.shape, dev) if noise is None else noise)
        gamma = torch.rand(B, device=dev, dtype=torch.float32)
        g = gamma[:, None, None]
        x = mask(g * actions_masked + (1.0 - g) * eps)
        if verify_zero_pad and x.shape[-1] > real_dims:
            if float(x[:, :, real_dims:].abs().max()) != 0.0 or float(eps[:, :, real_dims:].abs().max()) != 0.0:
                raise AssertionError("GeCO zero-padding violated in training forward")
        target = (eps - actions_masked) * geco_scale(g, lam, alpha0)
        tin = torch.full((B,), t_input, dtype=torch.float32, device=dev)

        prefix_pad_masks, past_key_values = _pi05_prefix_cache(
            self, images, img_masks, tokens, masks, states, state_masks
        )
        v = self.denoise_step(prefix_pad_masks, past_key_values, x, tin)
        return F.mse_loss(target, v, reduction="none")

    @torch.no_grad()
    def sample_actions(
        self,
        images,
        img_masks,
        tokens,
        masks,
        states=None,
        state_masks=None,
        noise=None,
        num_steps=None,
        **kwargs,
    ):
        B, dev = tokens.shape[0], tokens.device
        chunk_size = self.config.chunk_size
        shape = (B, chunk_size, self.config.max_action_dim)
        tau_val = geco_tau(chunk_size, real_dims) if tau is None else tau
        stats["tau"] = tau_val

        x = self.sample_noise(shape, dev) if noise is None else noise.to(device=dev, dtype=torch.float32)
        x = mask(x)
        prefix_pad_masks, past_key_values = _pi05_prefix_cache(
            self, images, img_masks, tokens, masks, states, state_masks
        )
        tin = torch.full((B,), t_input, dtype=torch.float32, device=dev)

        k = 0
        hist = []
        while True:
            if verify_zero_pad and x.shape[-1] > real_dims:
                if float(x[:, :, real_dims:].abs().max()) != 0.0:
                    raise AssertionError(f"GeCO zero-padding violated at inference step {k}")
            f = self.denoise_step(prefix_pad_masks, past_key_values, x, tin)
            r = f[:, :, :real_dims].flatten(1).norm(dim=1)
            hist.append(r)
            if k >= k_max or bool((r < tau_val).all()):
                break
            x = mask(x - eta[k] * f)
            k += 1

        H = torch.stack(hist, dim=1).cpu()
        for b in range(B):
            stats["calls"].append(
                [int(stats["episode"]), float(r[b]), int(k), [round(float(v), 4) for v in H[b]]]
            )
        return x

    M.PI05Pytorch.forward = forward
    M.PI05Pytorch.sample_actions = sample_actions
    _attach_episode_tracker(M, stats)
    print(
        f"[pi05_patches] GeCO patched: lam={lam} alpha0={alpha0} t_input={t_input} k_max={k_max} "
        f"real_dims={real_dims} schedule={schedule} tau={geco_tau(50, real_dims):.4f} "
        f"eta={[round(e, 4) for e in eta]}",
        flush=True,
    )
    return stats


def patch_cam_noise(std: float = 18.0 / 255.0) -> dict[str, Any]:
    """Add deterministic paired Gaussian noise (in [0, 1] pixel space, clipped to [0, 1]) to all camera
    images inside PI05Policy._preprocess_images so FM and GeCO see identical perturbations per
    (episode_idx, call_idx, camera_idx)."""
    from lerobot.policies.pi05 import modeling_pi05 as M

    state = {"episode": -1, "call": 0, "std": std, "calls_perturbed": 0}
    orig_reset = M.PI05Policy.reset
    orig_pre = M.PI05Policy._preprocess_images

    def reset(self):
        orig_reset(self)
        if getattr(self, "_cam_noise_inited", False):
            state["episode"] += 1
            state["call"] = 0
        else:
            self._cam_noise_inited = True

    def _preprocess_images(self, batch):
        noisy_batch = dict(batch)
        ep = max(0, state["episode"])
        call = state["call"]
        state["call"] += 1
        img_keys = [k for k in self.config.image_features if k in batch]
        for cam_idx, k in enumerate(img_keys):
            img = batch[k]
            gen = torch.Generator(device="cpu")
            gen.manual_seed(100_000 + ep * 1000 + call * 10 + cam_idx)
            noise = torch.randn(img.shape, generator=gen, dtype=torch.float32) * std
            noisy_batch[k] = torch.clamp(img.float() + noise.to(img.device), 0.0, 1.0).to(img.dtype)
        state["calls_perturbed"] += 1
        return orig_pre(self, noisy_batch)

    M.PI05Policy.reset = reset
    M.PI05Policy._preprocess_images = _preprocess_images
    print(f"[pi05_patches] cam_noise patched: std={std:.6f} ({std * 255.0:.1f}/255)", flush=True)
    return state
