#!/usr/bin/env python3
"""Are LIBERO's evaluation starting scenes copies of training demonstrations? (chapter 34)

  envs/lerobot/.venv/bin/python scripts/derive_libero_scene_overlap.py [RUN_FOLDER]

Needs the HuggingFaceVLA/libero dataset in the HF cache and the run's LIBERO-Object rollout videos. For every task,
compares the first frame of each evaluation episode with the first frame of every training demonstration of that
task, the demonstrations with each other, and (as a control for rendering) the evaluation frames with each other. Evaluation frames are rendered with different lighting from the
dataset, so frames are compared as normalised edge maps of the workspace (grey-level gradient magnitude, z-scored),
which keep object positions and drop brightness. Writes artifacts/tables/libero_scene_overlap.json.
"""
import glob
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow.dataset as ds
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = Path.home() / ".cache/huggingface/lerobot/HuggingFaceVLA/libero"
OUT = ROOT / "artifacts/tables/libero_scene_overlap.json"
TASKS = ["alphabet soup", "cream cheese", "salad dressing", "bbq sauce", "ketchup", "tomato sauce", "butter", "milk",
         "chocolate pudding", "orange juice"]


def edges(img: np.ndarray) -> np.ndarray:
    x = img.astype(np.float32)[40:200].mean(-1)  # workspace rows, grey
    gy, gx = np.gradient(x)
    g = np.hypot(gx, gy)
    return (g - g.mean()) / (g.std() + 1e-6)


def first_eval_frame(video: Path) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-frames:v", "1", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(256, 256, 3)


def main():
    run = Path(sys.argv[1]) if len(sys.argv) > 1 else sorted((ROOT / "experiments/results/phase2").glob("A3_2*"))[0]
    split = json.loads((ROOT / "artifacts/tables/libero_split_audit.json").read_text())["episodes"]
    task_of = {e["episode"]: e["task"] for e in split}
    t = ds.dataset(sorted(glob.glob(str(DATA / "data/*/*.parquet"))), format="parquet").to_table(
        columns=["observation.images.image", "episode_index"], filter=ds.field("frame_index") == 0).to_pandas()
    out = []
    for k, name in enumerate(TASKS):
        task = f"pick up the {name} and place it in the basket"
        rows = t[t.episode_index.map(task_of) == task]
        demo = np.stack([edges(np.asarray(Image.open(io.BytesIO(b["bytes"])).convert("RGB")))
                         for b in rows["observation.images.image"]])
        dd = ((demo[:, None] - demo[None]) ** 2).mean((2, 3))
        np.fill_diagonal(dd, np.inf)
        evf = np.stack([edges(first_eval_frame(run / f"eval_libero_object/videos/libero_object_{k}/eval_episode_{e}.mp4"))
                        for e in range(10)])
        ev = [float(((demo - x) ** 2).mean((1, 2)).min()) for x in evf]
        ee = ((evf[:, None] - evf[None]) ** 2).mean((2, 3))  # control: evaluation scenes against each other
        np.fill_diagonal(ee, np.inf)
        out.append(dict(task_id=k, task=task, n_demos=len(rows), demo_to_nearest_demo=dd.min(1).round(4).tolist(),
                        eval_to_nearest_demo=np.round(ev, 4).tolist(),
                        eval_to_nearest_eval=ee.min(1).round(4).tolist()))
        print(name, f"demo-demo median {np.median(dd.min(1)):.3f}, eval-demo median {np.median(ev):.3f}", flush=True)
    OUT.write_text(json.dumps(dict(run=run.name, method=__doc__.split("\n\n")[2].replace("\n", " "), tasks=out),
                              indent=1) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
