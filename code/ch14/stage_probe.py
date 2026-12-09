"""Chapter 14 as one script: can a linear stage head read the task's stage from the trained MiniVLA?

Labels every LIBERO-Goal frame with PiBehavior's equal-time stages, extracts the chapter 10 policy's frozen VLM
features, and fits two linear stage heads on the training episodes: one on the arm state alone, one on the policy's
features. Writes artifacts/minivla/ch14_stage.json, which the chapter reads: accuracies, confusion matrices, the error
rate by distance to a stage boundary, and the feature head's stage probabilities on every held-out frame (the chapter
runs the tracker and the filter on them).

  python3 code/ch14/stage_probe.py
"""
import argparse
import json
from itertools import pairwise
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
from minivla.ch14 import fit_stage_head, prefix_features, stage_labels

ROOT = Path(__file__).resolve().parents[2]
DISTANCE_BINS = [0, 3, 6, 10, 20, 1000]          # frames from the nearest stage boundary


def load_policy(path, device):
    ckpt = torch.load(path, map_location=device)
    model = MiniVLA(MiniVLAConfig(**ckpt["config"])).to(device).eval()
    model.load_state_dict(ckpt["model"])
    return model


def boundary_distance(data, n_stages):
    """Frames from every frame to the nearest equal-time stage boundary of its episode."""
    ep, frame = np.asarray(data["episode"]), np.asarray(data["frame"])
    length = np.bincount(ep)[ep]
    cuts = np.ceil(np.arange(1, n_stages)[None] * length[:, None] / n_stages)   # first frame of stages 1..S-1
    return np.abs(frame[:, None] - cuts).min(1)


def report(head, x, y, train_rows, val_rows, n_stages):
    with torch.no_grad():
        probs = head(torch.as_tensor(x, dtype=torch.float32)).softmax(-1).numpy()
    pred = probs.argmax(1)
    wrong = (pred != y) & val_rows
    confusion = np.zeros((n_stages, n_stages))
    np.add.at(confusion, (y[val_rows], pred[val_rows]), 1)
    return probs, {"train_accuracy": float((pred == y)[train_rows].mean()),
                   "val_accuracy": float((pred == y)[val_rows].mean()),
                   "neighbour_share_of_errors": float((np.abs(pred - y) == 1)[wrong].mean()),
                   "confusion": (confusion / confusion.sum(1, keepdims=True)).round(4).tolist()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint", default=str(ROOT / "data/minivla/checkpoints/minivla_ch10.pt"))
    ap.add_argument("--stages", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=str(ROOT / "artifacts/minivla/ch14_stage.json"))
    a = ap.parse_args()
    if not default_data_root().exists():
        raise SystemExit("LIBERO-Goal cache not found: run python3 code/data/prepare_libero_goal.py first")
    data = load_libero_goal()
    data = {k: (v if k == "meta" else np.asarray(v)) for k, v in data.items()}
    S, ep = a.stages, data["episode"]
    tokenizer = InstructionTokenizer(data["meta"]["instructions"])
    train_eps, val_eps = split_episodes(episode_tasks(data))
    model = load_policy(a.checkpoint, a.device)
    sampler = ChunkSampler(data, train_eps, model.cfg.horizon, tokenizer)
    y = stage_labels(data, S)
    train_rows, val_rows = np.isin(ep, train_eps), np.isin(ep, val_eps)

    features = prefix_features(model, sampler, np.arange(len(ep)), a.device).numpy()
    inputs = {"arm state only": np.array(data["state"], dtype=np.float32), "MiniVLA features": features}
    out = {"checkpoint": Path(a.checkpoint).name, "n_stages": S, "frames": int(val_rows.sum()),
           "episodes": int(len(val_eps)), "train_frames": int(train_rows.sum()), "heads": {}}
    for name, x in inputs.items():
        head, losses = fit_stage_head(x[train_rows], y[train_rows], S)
        probs, metrics = report(head, x, y, train_rows, val_rows, S)
        out["heads"][name] = {"dims": int(x.shape[1]), "loss": [round(v, 4) for v in losses], **metrics}
        print(f"{name:18s} held-out accuracy {metrics['val_accuracy']:.3f}, "
              f"neighbour share of errors {metrics['neighbour_share_of_errors']:.2f}")

    dist, wrong = boundary_distance(data, S), probs.argmax(1) != y        # probs: the feature head (last in loop)
    which = np.digitize(dist, DISTANCE_BINS[1:-1])
    out["error_by_boundary_distance"] = {
        "bins": [f"{lo}-{hi - 1}" if hi < 1000 else f"{lo}+" for lo, hi in pairwise(DISTANCE_BINS)],
        "error": [float(wrong[val_rows & (which == k)].mean()) for k in range(len(DISTANCE_BINS) - 1)],
        "frames": [int((val_rows & (which == k)).sum()) for k in range(len(DISTANCE_BINS) - 1)]}
    out["train_episode_length_median"] = float(np.median(np.bincount(ep)[train_eps]))
    out["val_episodes"] = [{"episode": int(e), "task": int(data["task"][ep == e][0]), "stage": y[ep == e].tolist(),
                            "probs": probs[ep == e].round(3).tolist()} for e in val_eps]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, separators=(",", ":")))
    print("wrote", a.out, f"({Path(a.out).stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
