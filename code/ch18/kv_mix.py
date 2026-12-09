"""Chapter 18 as one script: does MiniVLA use a learned mixture of its VLM layers?

Trains MiniVLA and MiniVLAKVMix (identity-initialised mixer over the four VLM layers' keys and values) for 3,000 steps
each, two seeds, paired (same batches, noise and flow times within a seed), and records the held-out chunk error and
the learned mixing coefficients. Writes artifacts/minivla/ch18_kvmix.json, which the chapter reads.

  python3 code/ch18/kv_mix.py        # about 7 minutes on a laptop GPU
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
from minivla.ch10 import ChunkSampler, episode_tasks, sample_actions, split_episodes
from minivla.ch17 import train_short
from minivla.ch18 import MiniVLAKVMix

ROOT = Path(__file__).resolve().parents[2]


@torch.no_grad()
def held_out_error(model, sampler, idx, steps, device, batch=512):
    """Mean squared error (normalised units) of one sampled chunk per held-out frame, from fixed noise."""
    gen, errs = torch.Generator().manual_seed(123), []
    for s in range(0, len(idx), batch):
        b = sampler.batch(idx[s:s + batch], device)
        prefix, pmask = model.embed_prefix(b["images"], b["text_ids"], b["text_mask"], b["state"])
        noise = torch.randn(b["actions"].shape, generator=gen).to(device)
        errs.append((sample_actions(model, prefix, pmask, steps, noise=noise) - b["actions"]).square().mean((1, 2))
                    .float().cpu())
    return torch.cat(errs).numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=str(ROOT / "artifacts/minivla/ch18_kvmix.json"))
    a = ap.parse_args()
    if not default_data_root().exists():
        raise SystemExit("LIBERO-Goal cache not found: run python3 code/data/prepare_libero_goal.py first")
    data = load_libero_goal()
    data = {k: (v if k == "meta" else np.asarray(v)) for k, v in data.items()}
    tokenizer = InstructionTokenizer(data["meta"]["instructions"])
    cfg = MiniVLAConfig(vocab=len(tokenizer))
    train_eps, val_eps = split_episodes(episode_tasks(data))
    train = ChunkSampler(data, train_eps, cfg.horizon, tokenizer)
    val = ChunkSampler(data, val_eps, cfg.horizon, tokenizer, stats=train.stats)

    out = {"steps": a.steps, "seeds": a.seeds, "frames": int(len(val.index)), "runs": []}
    for seed in a.seeds:
        for name, cls in (("plain (layer l reads layer l)", MiniVLA), ("with the mixer", MiniVLAKVMix)):
            start = time.time()
            torch.manual_seed(seed)
            model, history = train_short(cls(cfg), train, steps=a.steps, seed=seed, device=a.device)
            err1 = held_out_error(model, val, val.index, 1, a.device)
            err10 = held_out_error(model, val, val.index, 10, a.device)
            run = {"seed": seed, "model": name, "loss": [round(v, 4) for v in history],
                   "error_1_step": float(err1.mean()), "error_10_steps": float(err10.mean())}
            if cls is MiniVLAKVMix:
                run["k_coeffs"] = model.kv_mix.k_coeffs.detach().float().cpu().numpy().round(4).tolist()
                run["v_coeffs"] = model.kv_mix.v_coeffs.detach().float().cpu().numpy().round(4).tolist()
                run["bias_norm"] = {k: model.kv_mix.state_dict()[k].float().flatten(1).norm(dim=1).cpu().round(
                    decimals=4).tolist() for k in ("k_bias", "v_bias")}
            out["runs"].append(run)
            print(f"seed {seed} {name:30s}: held-out error {err1.mean():.3f} (1 step), {err10.mean():.3f} (10 steps), "
                  f"{time.time() - start:.0f} s")
            if cls is MiniVLAKVMix:
                print("  K coefficients\n", np.array(run["k_coeffs"]).round(2), "\n  V coefficients\n",
                      np.array(run["v_coeffs"]).round(2))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, separators=(",", ":")))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
