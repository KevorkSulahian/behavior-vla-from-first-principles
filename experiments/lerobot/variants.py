"""PiBehavior-lite: PiBehavior's additions ported onto SmolVLA (LeRobot 0.7.0) as opt-in patches. Phase 2, Part B.

These are ported mechanisms, NOT the authors' training runs. Each patch changes one thing and is documented
against the PiBehavior source it mirrors. Reference implementations here:

  B1 correlated noise       patch_correlated_noise(L)       train + infer. eps = L z on the real action dims
  B2 task-id prompts        patch_task_id_prompts(mapping)  train + infer. "pick up the bowl..." -> "task 17"
  B5 multi-sample FM        patch_multisample(K)            train. One prefix (VLM) pass, K action-expert passes
  B8 action compression     patch_compression(...)          infer. Execute n_exec predicted actions in n_steps
  C2 vision-only training   see train_variant.py

Specified as challenge exercises (book chapter 38): B3 stage head + tracker, B4 FAST aux loss, B6 mixed-layer KV,
B7 inpainting (LeRobot's RTC does not support select_action, which LIBERO eval uses), B9 gripper rule.

Pure numpy/torch helpers (no LeRobot import) are unit-tested in tests/unit/test_lerobot_variants.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

# ------------------------------------------------------------------ pure helpers (tested)


def chunk_windows(episodes: list[np.ndarray], horizon: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """Sample n action chunks [horizon, D] that stay inside one episode (PiBehavior computes Σ the same way)."""
    lens = np.array([len(e) for e in episodes])
    ok = np.flatnonzero(lens >= horizon)
    if not len(ok):
        raise ValueError("no episode is long enough for the horizon")
    w = (lens[ok] - horizon + 1).astype(float)
    ep = rng.choice(ok, size=n, p=w / w.sum())
    out = np.empty((n, horizon, episodes[0].shape[1]))
    for i, e in enumerate(ep):
        s = rng.integers(0, lens[e] - horizon + 1)
        out[i] = episodes[e][s:s + horizon]
    return out


def chunk_correlation(chunks: np.ndarray) -> np.ndarray:
    """Correlation of flattened TIME-MAJOR chunks [t*D + d] (same layout as PiBehavior's 960x960 matrix)."""
    X = chunks.reshape(len(chunks), -1)
    C = np.corrcoef(X, rowvar=False)
    C[~np.isfinite(C)] = 0.0  # constant dims
    np.fill_diagonal(C, 1.0)
    return C


def shrunk_cholesky(C: np.ndarray, beta: float = 0.5) -> np.ndarray:
    """L with L Lᵀ = βC + (1-β)I. PiBehavior uses β = 0.5 (claims C-CORR-*)."""
    S = beta * C + (1.0 - beta) * np.eye(len(C))
    return np.linalg.cholesky(S)


def correlated_noise(z: np.ndarray, L: np.ndarray, horizon: int, real_dims: int) -> np.ndarray:
    """z: [B, horizon, Dpad] iid normal. Returns z with the real dims replaced by L·z (time-major)."""
    B = z.shape[0]
    zr = z[:, :, :real_dims].reshape(B, horizon * real_dims)
    out = z.copy()
    out[:, :, :real_dims] = (zr @ L.T).reshape(B, horizon, real_dims)
    return out


def compress_normalized(chunk: np.ndarray, n_exec: int, n_steps: int, delta_dims: slice, mean: np.ndarray,
                        std: np.ndarray) -> np.ndarray:
    """Resample the first n_exec NORMALISED actions to n_steps. Delta dims are scaled by s = n_exec/n_steps in RAW
    units, so the commanded displacement is preserved: raw' = s·raw  ⇔  n' = s·n + (s-1)·mean/std."""
    a = chunk[:n_exec]
    src = np.linspace(0.0, 1.0, n_exec)
    dst = np.linspace(0.0, 1.0, n_steps)
    try:
        from scipy.interpolate import interp1d
        out = np.stack([interp1d(src, a[:, d], kind="cubic")(dst) for d in range(a.shape[1])], 1)
    except ImportError:  # pragma: no cover
        out = np.stack([np.interp(dst, src, a[:, d]) for d in range(a.shape[1])], 1)
    s = n_exec / n_steps
    d = delta_dims
    out[:, d] = s * out[:, d] + (s - 1.0) * (mean[d] / std[d])
    return out


# ------------------------------------------------------------------ LeRobot patches


def _vla():
    from lerobot.policies.smolvla import modeling_smolvla as S
    return S


def patch_correlated_noise(L_path: str | Path):
    """B1. Replace SmolVLA's iid noise with correlated noise on the real action dims, in training AND inference."""
    import torch
    S = _vla()
    blob = torch.load(L_path)
    L, horizon, real = blob["L"].float(), int(blob["horizon"]), int(blob["real_dims"])

    def sample_noise(self, shape, device):
        z = torch.randn(shape, device=device, dtype=torch.float32)
        B, H, D = shape
        assert H == horizon, f"chunk_size {H} != horizon {horizon} used to build L"
        zr = z[:, :, :real].reshape(B, H * real)
        z = z.clone()
        z[:, :, :real] = (zr @ L.to(device).T).reshape(B, H, real)
        return z

    S.VLAFlowMatching.sample_noise = sample_noise
    print(f"[variants] B1 correlated noise: L {tuple(L.shape)} (beta={blob.get('beta')})", flush=True)


def patch_task_id_prompts(mapping_path: str | Path):
    """B2. Replace each language instruction with an opaque id ("task 17"), like PiBehavior's task embeddings.
    Same mapping at train and eval time. Unknown instructions raise (silent fallback would leak language back in)."""
    from lerobot.processor import tokenizer_processor as T
    mapping = json.loads(Path(mapping_path).read_text())
    orig = T.TokenizerProcessorStep.get_task

    def get_task(self, transition):
        tasks = orig(self, transition)
        if tasks is None:
            return None
        try:
            return [mapping[t.strip()] for t in tasks]
        except KeyError as e:
            raise KeyError(f"instruction not in task-id mapping: {e}") from None

    T.TokenizerProcessorStep.get_task = get_task
    print(f"[variants] B2 task-id prompts: {len(mapping)} instructions -> ids", flush=True)


def patch_multisample(K: int):
    """B5. One prefix (VLM) pass, K noise/time draws through the action expert, loss averaged over draws.
    Mirrors PiBehavior's multi-sample flow matching (num_flow_samples=15). Prefix gradients still flow (the state
    projection is trainable), so the prefix graph is shared by all K expert passes."""
    import torch
    import torch.nn.functional as F
    from lerobot.policies.common.flow_matching import FlowConvention, make_flow_matching_inputs
    S = _vla()

    def forward(self, images, img_masks, lang_tokens, lang_masks, state, actions, noise=None, time=None):
        prefix_embs, prefix_pad, prefix_att = self.embed_prefix(images, img_masks, lang_tokens, lang_masks, state=state)
        att2d = S.make_att_2d_masks(prefix_pad, prefix_att)
        pos = torch.cumsum(prefix_pad, dim=1) - 1
        _, pkv = self.vlm_with_expert.forward(attention_mask=att2d, position_ids=pos, past_key_values=None,
                                              inputs_embeds=[prefix_embs, None], use_cache=True)
        losses = []
        for k in range(K):
            n = noise if (noise is not None and k == 0) else self.sample_noise(actions.shape, actions.device)
            t = time if (time is not None and k == 0) else self.sample_time(actions.shape[0], actions.device)
            x_t, u_t, _ = make_flow_matching_inputs(actions, n, t, convention=FlowConvention.NOISE_AT_ONE)
            v_t = self.denoise_step(prefix_pad, pkv, x_t, t)
            losses.append(F.mse_loss(u_t, v_t, reduction="none"))
        return torch.stack(losses).mean(0)

    S.VLAFlowMatching.forward = forward
    print(f"[variants] B5 multi-sample flow matching: K={K}", flush=True)


def patch_compression(n_exec: int, n_steps: int, stats_path: str | Path, delta_dims=slice(0, 6)):
    """B8. Execute the first n_exec predicted actions in n_steps env steps (PiBehavior: 26 -> 20)."""
    import torch
    S = _vla()
    st = json.loads(Path(stats_path).read_text())["action"]
    mean, std = np.asarray(st["mean"], float), np.asarray(st["std"], float)
    real = len(mean)

    def select_action(self, batch, *, noise=None, **kw):
        self.eval()
        batch = self._prepare_batch(batch)
        self._queues = S.populate_queues(self._queues, batch, exclude_keys=[S.ACTION])
        if len(self._queues[S.ACTION]) == 0:
            actions = self._get_action_chunk(batch, noise=noise)  # [B, chunk, D] normalised
            a = actions.detach().float().cpu().numpy()
            out = np.stack([compress_normalized(a[b, :, :real], n_exec, n_steps, delta_dims, mean, std)
                            for b in range(a.shape[0])])
            comp = torch.as_tensor(out, dtype=actions.dtype, device=actions.device)
            self._queues[S.ACTION].extend(comp.transpose(0, 1))
        return self._queues[S.ACTION].popleft()

    S.SmolVLAPolicy.select_action = select_action
    print(f"[variants] B8 compression: {n_exec} actions -> {n_steps} steps (delta dims scaled)", flush=True)
