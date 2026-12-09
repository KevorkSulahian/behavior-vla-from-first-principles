"""Chapter 10 as one script: train MiniVLA on LIBERO-Goal with flow matching and save what the chapter shows.

Uses `minivla.ch10.train_minivla` (the chapter's training loop) on the cache written by
code/data/prepare_libero_goal.py, then evaluates the final model on held-out episodes with 1, 2, 5 and 10 Euler steps
and samples example chunks. Writes:

  data/minivla/checkpoints/minivla_ch10.pt   the model, its config, the action statistics (not in git)
  artifacts/minivla/ch10_train.json          loss curve, evaluations, example chunks (read by the chapter)

  python3 code/ch10/train_minivla.py                       # 20,000 steps, batch 64, GPU if available (~20 min)
  python3 code/ch10/train_minivla.py --steps 500 --device cpu
"""
import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import torch

from minivla.ch09 import default_data_root, load_libero_goal
from minivla.ch10 import evaluate_chunks, sample_actions, train_minivla

ROOT = Path(__file__).resolve().parents[2]


def example_chunks(model, val, device, n_samples=5, seed=0):
    """The rule-picked held-out examples: the first three validation episodes, at 10%, 40% and 70% of the way through.
    Returns, per example, the demonstration, the 1-step chunk and 10-step samples, in original action units, one list
    per action dimension."""
    ep = np.asarray(val.data["episode"])
    episodes = np.unique(ep[val.index])[:3]
    out = []
    for e, frac in zip(episodes, (0.1, 0.4, 0.7), strict=True):
        frames = np.flatnonzero(ep == e)
        i = frames[int(frac * (len(frames) - 1))]
        b = val.batch(np.array([i]), device)
        with torch.no_grad():
            prefix, pmask = model.embed_prefix(b["images"], b["text_ids"], b["text_mask"], b["state"])
            torch.manual_seed(seed)
            one = sample_actions(model, prefix, pmask, 1)
            ten = [sample_actions(model, prefix, pmask, 10) for _ in range(n_samples)]
        def to_units(x):
            return val.denormalise(x[0].float().cpu().numpy()).T.round(4).tolist()

        task = int(np.asarray(val.data["task"])[i])
        out.append({"episode": int(e), "frame": int(i), "progress": frac,
                    "instruction": val.data["meta"]["instructions"][task],
                    "demo": to_units(b["actions"]), "one_step": to_units(one),
                    "ten_step_samples": [to_units(s) for s in ten]})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--steps", type=int, default=20_000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "artifacts/minivla/ch10_train.json"))
    ap.add_argument("--checkpoint", default=str(ROOT / "data/minivla/checkpoints/minivla_ch10.pt"))
    a = ap.parse_args()
    if not default_data_root().exists():
        raise SystemExit("LIBERO-Goal cache not found: run python3 code/data/prepare_libero_goal.py first")
    data = load_libero_goal()
    data = {k: (v if k == "meta" else np.asarray(v)) for k, v in data.items()}    # into memory: faster sampling
    start = time.time()
    model, (train, val), history = train_minivla(data, steps=a.steps, batch_size=a.batch, lr=a.lr, device=a.device,
                                                 eval_every=max(1, a.steps // 20), seed=a.seed,
                                                 log=lambda line: print(line, flush=True))
    minutes = (time.time() - start) / 60
    val_idx = np.sort(np.random.default_rng(a.seed + 1).choice(val.index, min(512, len(val.index)), replace=False))
    final = evaluate_chunks(model, val, val_idx, steps_list=(1, 2, 5, 10), device=a.device)
    ckpt = Path(a.checkpoint)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": dataclasses.asdict(model.cfg),
                "action_stats": {k: v.tolist() for k, v in train.stats.items()},
                "instructions": data["meta"]["instructions"], "steps": a.steps, "seed": a.seed}, ckpt)
    ep = np.asarray(data["episode"])
    result = {"steps": a.steps, "batch_size": a.batch, "lr": a.lr, "device": a.device, "seed": a.seed,
              "minutes": minutes, "parameters": sum(p.numel() for p in model.parameters()),
              "train_episodes": int(len(np.unique(ep[train.index]))), "val_episodes": int(len(np.unique(ep[val.index]))),
              "config": dataclasses.asdict(model.cfg),
              "loss": [round(x, 5) for x in history["loss"]], "evals": history["evals"], "final_eval": final,
              "examples": example_chunks(model, val, a.device)}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result))
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB) and {ckpt}; {minutes:.1f} min")


if __name__ == "__main__":
    main()
