"""Chapter 13 as one script: does the trained MiniVLA read its instruction?

Loads the checkpoint from chapter 10 and scores its one-step chunk on every held-out LIBERO-Goal frame three times:
with the correct instruction, with another task's instruction (a different task drawn at random for each frame), and
with no instruction (every word position marked as padding). Writes artifacts/minivla/ch13_instruction.json, which the
chapter reads.

  python3 code/ch13/instruction_probe.py
"""
import argparse
import json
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
from minivla.ch10 import ChunkSampler, episode_tasks, split_episodes
from minivla.ch13 import chunk_error_given_instruction

ROOT = Path(__file__).resolve().parents[2]


def load_policy(path, device):
    ckpt = torch.load(path, map_location=device)
    model = MiniVLA(MiniVLAConfig(**ckpt["config"])).to(device).eval()
    model.load_state_dict(ckpt["model"])
    return model


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint", default=str(ROOT / "data/minivla/checkpoints/minivla_ch10.pt"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=str(ROOT / "artifacts/minivla/ch13_instruction.json"))
    a = ap.parse_args()
    if not default_data_root().exists():
        raise SystemExit("LIBERO-Goal cache not found: run python3 code/data/prepare_libero_goal.py first")
    data = load_libero_goal()
    data = {k: (v if k == "meta" else np.asarray(v)) for k, v in data.items()}
    tokenizer = InstructionTokenizer(data["meta"]["instructions"])
    train_eps, val_eps = split_episodes(episode_tasks(data))
    model = load_policy(a.checkpoint, a.device)
    train = ChunkSampler(data, train_eps, model.cfg.horizon, tokenizer)
    val = ChunkSampler(data, val_eps, model.cfg.horizon, tokenizer, stats=train.stats)
    idx = val.index
    own = data["task"][idx]
    other = (own + 1 + np.random.default_rng(0).integers(0, 9, len(idx))) % 10       # a different task, at random
    progress = data["frame"][idx] / np.bincount(data["episode"])[data["episode"][idx]]
    bins = np.linspace(0, 1, 6)
    which = np.digitize(progress, bins[1:-1])
    conditions = {"correct instruction": dict(), "another task's instruction": dict(tasks=other),
                  "no instruction": dict(blank=True)}
    out = {"checkpoint": Path(a.checkpoint).name, "frames": int(len(idx)), "episodes": int(len(val_eps)),
           "progress_bins": [f"{int(100 * bins[k])}-{int(100 * bins[k + 1])}%" for k in range(5)], "conditions": {}}
    for name, kwargs in conditions.items():
        err, grip = chunk_error_given_instruction(model, val, idx, device=a.device, **kwargs)
        out["conditions"][name] = {"error": float(err.mean()), "gripper": float(grip.mean()),
                                   "error_by_progress": [float(err[which == k].mean()) for k in range(5)]}
        print(f"{name:28s} error {err.mean():.3f}, gripper agreement {grip.mean():.1%}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
