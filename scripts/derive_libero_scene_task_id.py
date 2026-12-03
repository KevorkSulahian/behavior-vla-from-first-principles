#!/usr/bin/env python3
"""Does the first camera frame identify the task? Per LIBERO suite, leave-one-out nearest-neighbour task
identification from each training demonstration's first frame (chapter 37).

  envs/lerobot/.venv/bin/python scripts/derive_libero_scene_task_id.py   # needs HuggingFaceVLA/libero in the HF cache

A policy without language input sees only the scene. If the first frame alone picks the right task, a language-free
policy can in principle tell the tasks apart; if it is at chance (1 in 10), only the instruction can. Frames are
compared as normalised edge maps (as in scripts/derive_libero_scene_overlap.py), downsampled to 64x64.
Writes artifacts/tables/libero_scene_task_id.json.
"""
import glob
import io
import json
from pathlib import Path

import numpy as np
import pyarrow.dataset as ds
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = Path.home() / ".cache/huggingface/lerobot/HuggingFaceVLA/libero"
OUT = ROOT / "artifacts/tables/libero_scene_task_id.json"


def feature(img: Image.Image) -> np.ndarray:
    x = np.asarray(img.convert("L").resize((64, 64), Image.BILINEAR), dtype=np.float32)
    gy, gx = np.gradient(x)
    g = np.hypot(gx, gy)
    return ((g - g.mean()) / (g.std() + 1e-6)).ravel()


def main():
    split = json.loads((ROOT / "artifacts/tables/libero_split_audit.json").read_text())["episodes"]
    meta = {e["episode"]: e for e in split}
    t = ds.dataset(sorted(glob.glob(str(DATA / "data/*/*.parquet"))), format="parquet").to_table(
        columns=["observation.images.image", "episode_index"], filter=ds.field("frame_index") == 0).to_pandas()
    feats = {int(e): feature(Image.open(io.BytesIO(b["bytes"]))) for e, b in
             zip(t.episode_index, t["observation.images.image"], strict=True)}
    out = {}
    for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        eps = [e for e in feats if meta[e]["suite"] == suite]
        X = np.stack([feats[e] for e in eps])
        y = np.array([meta[e]["task"] for e in eps])
        d = ((X[:, None] - X[None]) ** 2).mean(-1)
        np.fill_diagonal(d, np.inf)
        pred = y[d.argmin(1)]
        tasks = sorted(set(y))
        out[suite] = dict(n_demos=len(eps), n_tasks=len(tasks), accuracy=round(float((pred == y).mean()), 4),
                          chance=round(1 / len(tasks), 4),
                          per_task={k: round(float((pred[y == k] == k).mean()), 4) for k in tasks})
        print(suite, out[suite]["accuracy"], flush=True)
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
