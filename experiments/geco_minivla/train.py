"""Train paired MiniVLA-GeCO models: white noise (beta=0) vs PiBehavior correlated noise (beta=0.5).

Usage:
  .venv/bin/python experiments/geco_minivla/train.py --steps 50 --variants white corr   # smoke check
  .venv/bin/python experiments/geco_minivla/train.py --steps 20000 --seed 0             # full paired run (~25 min each)
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from experiments.geco_minivla.core import geco_loss, sample_geco
from minivla.ch09 import InstructionTokenizer, MiniVLA, MiniVLAConfig, default_data_root, load_libero_goal
from minivla.ch10 import ChunkSampler, episode_tasks, split_episodes
from minivla.ch17 import CorrelatedNoise, action_correlation

ROOT = Path(__file__).resolve().parents[2]


@torch.no_grad()
def eval_geco_offline(model, sampler, idx, noise_fn=None, device="cpu", seed=0):
    model.eval()
    b = sampler.batch(np.asarray(idx), device)
    prefix, pmask = model.embed_prefix(b["images"], b["text_ids"], b["text_mask"], b["state"])
    target = b["actions"]
    gen = torch.Generator().manual_seed(seed)
    z = torch.randn(target.shape, generator=gen).to(device, target.dtype)
    eps = noise_fn(z) if noise_fn is not None else z
    gamma = torch.rand(len(target), generator=gen).to(device, target.dtype)
    loss = geco_loss(model, prefix, pmask, target, eps, gamma).item()
    x_hat, r, k_used, _ = sample_geco(model, prefix, pmask, k_max=10, schedule="e", noise=eps)
    mse = (x_hat - target).square().mean().item()
    model.train()
    return {
        "geco_loss": round(loss, 5),
        "sample_mse": round(mse, 5),
        "mean_residual": round(float(r.mean().item()), 4),
        "p90_residual": round(float(torch.quantile(r, 0.90).item()), 4),
        "steps_used": int(k_used),
    }


def train_one(
    data: dict,
    beta: float,
    steps: int,
    batch_size: int,
    lr: float,
    warmup: int,
    seed: int,
    device: str,
    eval_every: int,
):
    tokenizer = InstructionTokenizer(data["meta"]["instructions"])
    cfg = MiniVLAConfig(vocab=len(tokenizer))
    train_eps, val_eps = split_episodes(episode_tasks(data), seed=seed)
    train = ChunkSampler(data, train_eps, cfg.horizon, tokenizer)
    val = ChunkSampler(data, val_eps, cfg.horizon, tokenizer, stats=train.stats)
    val_idx = np.sort(np.random.default_rng(seed + 1).choice(val.index, min(512, len(val.index)), replace=False))

    corr = action_correlation(train) if beta > 0 else None
    noise_fn = CorrelatedNoise(corr, cfg.horizon, cfg.action_dim, beta=beta) if beta > 0 else None

    torch.manual_seed(seed)
    model = MiniVLA(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps))
    )
    autocast = torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda"))
    rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed)

    history = {"loss": [], "evals": []}
    start = time.time()
    for step in range(1, steps + 1):
        b = train.sample(batch_size, rng, device)
        z = torch.randn(b["actions"].shape, generator=gen).to(device, b["actions"].dtype)
        eps = noise_fn(z) if noise_fn is not None else z
        gamma = torch.rand(len(b["actions"]), generator=gen).to(device, b["actions"].dtype)
        with autocast:
            prefix, pmask = model.embed_prefix(b["images"], b["text_ids"], b["text_mask"], b["state"])
            loss = geco_loss(model, prefix, pmask, b["actions"], eps, gamma)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        history["loss"].append(float(loss.item()))
        if step % eval_every == 0 or step == steps:
            ev = eval_geco_offline(model, val, val_idx, noise_fn=noise_fn, device=device, seed=seed)
            history["evals"].append({"step": step, **ev})
            print(
                f"[beta={beta}] step {step:5d}/{steps}: train {np.mean(history['loss'][-eval_every:]):.3f} | "
                f"val loss {ev['geco_loss']:.3f}, mse {ev['sample_mse']:.3f}, "
                f"res {ev['mean_residual']:.3f} (p90 {ev['p90_residual']:.3f}), {time.time() - start:.0f}s",
                flush=True,
            )
    return model, train.stats, corr, history, (time.time() - start) / 60.0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--variants", nargs="+", default=["white", "corr"], choices=["white", "corr"])
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--steps", type=int, default=20_000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    if not default_data_root().exists():
        raise SystemExit("LIBERO-Goal cache missing; run python3 code/data/prepare_libero_goal.py")
    data = load_libero_goal()
    data = {k: (v if k == "meta" else np.asarray(v)) for k, v in data.items()}

    ckpt_dir = ROOT / "data/minivla/checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir = ROOT / "artifacts/geco_minivla"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {"seed": a.seed, "steps": a.steps, "batch": a.batch, "variants": {}}
    suffix = f"_{a.tag}" if a.tag else ""
    for name in a.variants:
        beta = 0.0 if name == "white" else a.beta
        model, stats, corr, history, minutes = train_one(
            data, beta=beta, steps=a.steps, batch_size=a.batch, lr=a.lr,
            warmup=min(a.warmup, max(1, a.steps // 10)), seed=a.seed,
            device=a.device, eval_every=max(1, a.steps // 10),
        )
        ckpt_path = ckpt_dir / f"geco_{name}_s{a.seed}{suffix}.pt"
        torch.save(
            {
                "model": model.state_dict(),
                "config": dataclasses.asdict(model.cfg),
                "action_stats": {k: v.tolist() for k, v in stats.items()},
                "action_correlation": corr.tolist() if corr is not None else None,
                "beta": beta,
                "instructions": data["meta"]["instructions"],
                "steps": a.steps,
                "seed": a.seed,
            },
            ckpt_path,
        )
        summary["variants"][name] = {
            "beta": beta,
            "minutes": round(minutes, 2),
            "checkpoint": ckpt_path.name,
            "final_eval": history["evals"][-1],
            "evals": history["evals"],
        }
        print(f"Saved {ckpt_path} ({minutes:.1f} min)", flush=True)

    out_path = out_dir / f"train_s{a.seed}{suffix}.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
