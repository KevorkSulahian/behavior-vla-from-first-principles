"""Chapter 19 as one script: multi-sample flow matching on MiniVLA.

1. Cost: milliseconds per training step (forward + backward, batch 64) for K = 1..15 flow samples per frame.
2. Gradient variance on the chapter 10 checkpoint, for a fixed batch and for fresh batches, split into the action
   stream and the rest; fits Var = a / K + b and the compute-optimal K* = sqrt(a / b * c_enc / c_head).
3. Paired 3,000-step runs with K = 1, 4 and 15, two seeds (same batches and first draw within a seed).
Writes artifacts/minivla/ch19_multisample.json, which the chapter reads.

  python3 code/ch19/multi_sample.py        # about 20 minutes on a laptop GPU
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from minivla.ch09 import (
    InstructionTokenizer,
    MiniVLA,
    MiniVLAConfig,
    default_data_root,
    load_libero_goal,
)
from minivla.ch10 import (
    ChunkSampler,
    episode_tasks,
    sample_actions,
    sample_flow_time,
    split_episodes,
)
from minivla.ch17 import train_short
from minivla.ch19 import gradient_variance, multi_sample_flow_loss, multi_sample_loss_hook

ROOT = Path(__file__).resolve().parents[2]
KS = (1, 2, 4, 8, 15)


@torch.no_grad()
def held_out_error(model, sampler, idx, steps, device, batch=512):
    gen, errs = torch.Generator().manual_seed(123), []
    for s in range(0, len(idx), batch):
        b = sampler.batch(idx[s:s + batch], device)
        prefix, pmask = model.embed_prefix(b["images"], b["text_ids"], b["text_mask"], b["state"])
        noise = torch.randn(b["actions"].shape, generator=gen).to(device)
        errs.append((sample_actions(model, prefix, pmask, steps, noise=noise) - b["actions"]).square().mean((1, 2))
                    .float().cpu())
    return float(torch.cat(errs).mean())


def step_time(model, sampler, K, device, reps=30):
    """Milliseconds of compute per training step (forward + backward) at batch 64 in bfloat16, on one batch already
    on the device, so data loading is not timed."""
    b = sampler.batch(np.sort(np.random.default_rng(0).choice(sampler.index, 64)), device)
    autocast = torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda"))
    times = []
    for i in range(reps + 5):
        eps = torch.randn((K, *b["actions"].shape), device=device)
        t = sample_flow_time(K * 64, device).reshape(K, 64)
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
        start = time.perf_counter()
        with autocast:
            prefix, pmask = model.embed_prefix(b["images"], b["text_ids"], b["text_mask"], b["state"])
            loss = multi_sample_flow_loss(model, prefix, pmask, b["actions"], eps, t)
        loss.backward()
        model.zero_grad(set_to_none=True)
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
        if i >= 5:                                                  # warm-up excluded
            times.append(1000 * (time.perf_counter() - start))
    return float(np.median(times))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint", default=str(ROOT / "data/minivla/checkpoints/minivla_ch10.pt"))
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=str(ROOT / "artifacts/minivla/ch19_multisample.json"))
    ap.add_argument("--timing-only", action="store_true", help="re-measure the cost and update it in --out")
    a = ap.parse_args()
    if not default_data_root().exists():
        raise SystemExit("LIBERO-Goal cache not found: run python3 code/data/prepare_libero_goal.py first")
    data = load_libero_goal()
    data = {k: (v if k == "meta" else np.asarray(v)) for k, v in data.items()}
    tokenizer = InstructionTokenizer(data["meta"]["instructions"])
    ckpt = torch.load(a.checkpoint, map_location=a.device)
    cfg = MiniVLAConfig(**ckpt["config"])
    train_eps, val_eps = split_episodes(episode_tasks(data))
    train = ChunkSampler(data, train_eps, cfg.horizon, tokenizer)
    val = ChunkSampler(data, val_eps, cfg.horizon, tokenizer, stats=train.stats)
    trained = MiniVLA(cfg).to(a.device)
    trained.load_state_dict(ckpt["model"])
    out = {"K": list(KS), "steps": a.steps, "seeds": a.seeds}

    # 1. cost (one untimed pass over every K first, so no K pays for the GPU's warm-up)
    for K in KS:
        step_time(trained, train, K, a.device, reps=5)
    out["ms_per_step"] = [step_time(trained, train, K, a.device) for K in KS]
    c_head, c_enc = np.polyfit(KS, out["ms_per_step"], 1)
    out["cost_fit"] = {"c_enc_ms": float(c_enc), "c_head_ms": float(c_head)}
    print("ms per step:", [round(x, 1) for x in out["ms_per_step"]], f"(fit: {c_enc:.1f} + K x {c_head:.1f})")
    if a.timing_only:
        saved = json.loads(Path(a.out).read_text())
        saved.update(ms_per_step=out["ms_per_step"], cost_fit=out["cost_fit"])
        Path(a.out).write_text(json.dumps(saved, separators=(",", ":")))
        print("updated the cost in", a.out)
        return

    # 2. gradient variance (float32, on the trained policy)
    trained.train()
    rng = np.random.default_rng(0)
    fixed = train.batch(np.sort(rng.choice(train.index, 64)), a.device)
    out["grad_var_fixed_batch"] = {}
    out["grad_var_fresh_batches"] = {}
    for K in KS:
        out["grad_var_fixed_batch"][K] = gradient_variance(trained, fixed, K, draws=40)
        # fresh batches: a new batch and new draws for every gradient
        grads = {"action stream": [], "VLM and embeddings": []}
        names = [n for n, p in trained.named_parameters()]
        is_action = [(".act." in n) or n.startswith(("action_", "time_mlp")) for n in names]
        gen = torch.Generator().manual_seed(K)
        for _ in range(40):
            b = train.batch(np.sort(rng.choice(train.index, 64)), a.device)
            eps = torch.randn((K, *b["actions"].shape), generator=gen).to(a.device)
            t = sample_flow_time(K * 64).reshape(K, 64).to(a.device)
            trained.zero_grad(set_to_none=True)
            prefix, pmask = trained.embed_prefix(b["images"], b["text_ids"], b["text_mask"], b["state"])
            multi_sample_flow_loss(trained, prefix, pmask, b["actions"], eps, t).backward()
            g = [p.grad.flatten() if p.grad is not None else torch.zeros(p.numel(), device=p.device)
                 for p in trained.parameters()]
            grads["action stream"].append(torch.cat([x for x, f in zip(g, is_action, strict=True) if f]).cpu())
            grads["VLM and embeddings"].append(torch.cat([x for x, f in zip(g, is_action, strict=True) if not f]).cpu())
        out["grad_var_fresh_batches"][K] = {k: float(torch.stack(v).var(0).sum()) for k, v in grads.items()}
        print(f"K={K:2d}: fixed batch {out['grad_var_fixed_batch'][K]}, fresh batches {out['grad_var_fresh_batches'][K]}")
    trained.zero_grad(set_to_none=True)

    # 3. paired training
    out["runs"] = []
    for seed in a.seeds:
        for K in (1, 4, 15):
            start = time.time()
            torch.manual_seed(seed)
            model, history = train_short(MiniVLA(cfg), train, steps=a.steps, seed=seed, device=a.device,
                                         loss=multi_sample_loss_hook(K, seed))
            run = {"seed": seed, "K": K, "loss": [round(v, 4) for v in history], "seconds": time.time() - start,
                   "error_1_step": held_out_error(model, val, val.index, 1, a.device),
                   "error_10_steps": held_out_error(model, val, val.index, 10, a.device)}
            out["runs"].append(run)
            print(f"seed {seed} K={K:2d}: held-out error {run['error_1_step']:.3f} (1 step), "
                  f"{run['error_10_steps']:.3f} (10 steps), {run['seconds']:.0f} s")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, separators=(",", ":")))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
