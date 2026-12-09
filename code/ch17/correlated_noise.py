"""Chapter 17 as one script: correlated flow-matching noise for MiniVLA on LIBERO-Goal.

Estimates the 112 x 112 correlation of the normalised training chunks, computes the observation-free shortcut it
leaves under white, beta = 0.5 and fully correlated noise, then trains MiniVLA for 3,000 steps with white noise and
with PiBehavior's beta = 0.5 noise, two seeds each; within a seed the two runs share batches, base noise draws and
flow times. Held-out evaluation: chunk error with 1 and 10 Euler steps (each model sampled from its own noise) and how
much the velocity field reads the observation. Writes artifacts/minivla/ch17_correlated.json, which the chapter reads.

  python3 code/ch17/correlated_noise.py        # about 10 minutes on a laptop GPU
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
from minivla.ch17 import (
    CorrelatedNoise,
    action_correlation,
    observation_dependence,
    shortcut_share,
    train_short,
)

ROOT = Path(__file__).resolve().parents[2]
FLOW_TIMES = (0.1, 0.3, 0.5, 0.7, 0.9)


@torch.no_grad()
def held_out_errors(model, sampler, idx, noise, steps, device, batch=512):
    """Mean squared error (normalised units) of one sampled chunk per held-out frame, from fixed base draws."""
    gen, errs = torch.Generator().manual_seed(123), []
    for s in range(0, len(idx), batch):
        b = sampler.batch(idx[s:s + batch], device)
        prefix, pmask = model.embed_prefix(b["images"], b["text_ids"], b["text_mask"], b["state"])
        z = torch.randn(b["actions"].shape, generator=gen)
        eps = (noise(z) if noise is not None else z).to(device)
        errs.append((sample_actions(model, prefix, pmask, steps, noise=eps) - b["actions"]).square().mean((1, 2))
                    .float().cpu())
    return torch.cat(errs).numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=str(ROOT / "artifacts/minivla/ch17_correlated.json"))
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

    corr = action_correlation(train)
    H, A = cfg.horizon, cfg.action_dim
    eye = np.eye(H * A)
    out = {"steps": a.steps, "seeds": a.seeds, "beta": a.beta, "frames": int(len(val.index)),
           "lag_correlation": [[float(corr[d, A * k + d]) for k in range(H)] for d in range(A)],
           "eigenvalues": np.linalg.eigvalsh(corr)[::-1].round(5).tolist(),
           "shortcut": {"t": list(FLOW_TIMES),
                        "white noise": [shortcut_share(corr, eye, t) for t in FLOW_TIMES],
                        f"beta = {a.beta}": [shortcut_share(corr, a.beta * corr + (1 - a.beta) * eye, t)
                                             for t in FLOW_TIMES],
                        "beta = 1": [shortcut_share(corr, corr + 1e-6 * eye, t) for t in FLOW_TIMES]},
           "runs": []}
    print("shortcut share at t = 0.5:", {k: round(v[2], 3) for k, v in out["shortcut"].items() if k != "t"})

    arms = {"white noise": None, f"beta = {a.beta}": CorrelatedNoise(corr, H, A, a.beta)}
    probe = np.sort(np.random.default_rng(1).choice(val.index, 512, replace=False))
    for seed in a.seeds:
        for name, noise in arms.items():
            start = time.time()
            torch.manual_seed(seed)
            model, history = train_short(MiniVLA(cfg), train, steps=a.steps, seed=seed, device=a.device, noise=noise)
            err1 = held_out_errors(model, val, val.index, noise, 1, a.device)
            err10 = held_out_errors(model, val, val.index, noise, 10, a.device)
            dep = [observation_dependence(model, val, probe, t, noise=noise, device=a.device) for t in FLOW_TIMES]
            out["runs"].append({"seed": seed, "noise": name, "loss": [round(v, 4) for v in history],
                                "error_1_step": float(err1.mean()), "error_10_steps": float(err10.mean()),
                                "error_10_steps_per_frame": err10.round(4).tolist(),
                                "observation_dependence": dep})
            print(f"seed {seed} {name:12s}: error 1 step {err1.mean():.3f}, 10 steps {err10.mean():.3f}, "
                  f"observation dependence {[round(x, 2) for x in dep]}, {time.time() - start:.0f} s")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, separators=(",", ":")))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
