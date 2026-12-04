"""Download the LIBERO-Goal demonstrations and cache them small enough to train MiniVLA on a laptop.

LIBERO-Goal is one kitchen scene and ten tasks ("put the bowl on the plate", "turn on the stove", ...): the scene
alone does not say which task to do, so a policy has to read the instruction. The Hugging Face dataset
HuggingFaceVLA/libero (LeRobot format, all four LIBERO suites, 33 GB) stores 256 x 256 PNG frames from two cameras.
This script fetches only the parquet files that hold Goal episodes (66 of 377 files, about 6.4 GB; fewer with
--per-task), decodes every frame, shrinks it to SIZE x SIZE, and writes plain NumPy arrays that load in a second with
memory mapping:

  data/minivla/libero_goal_<SIZE>/
    agent.npy    [N, SIZE, SIZE, 3] uint8   third-person camera ("image")
    wrist.npy    [N, SIZE, SIZE, 3] uint8   wrist camera ("image2")
    state.npy    [N, 8] float32             end-effector position (3), axis-angle (3), two finger joints (2)
    action.npy   [N, 7] float32             end-effector delta (6) and gripper command (+1 close, -1 open)
    episode.npy, frame.npy, task.npy [N] int32   episode id (0..427), frame within the episode, task id (0..9)
    meta.json    instructions (task id -> text), source episode ids, image size, source revision

  python3 code/data/prepare_libero_goal.py                # all 428 episodes at 64 x 64, about 1.3 GB on disk
  python3 code/data/prepare_libero_goal.py --per-task 20   # the first 20 episodes of each task: about half the download
  python3 code/data/prepare_libero_goal.py --size 96

Which file holds which episode is read from each parquet file's footer (the min and max of its episode_index column),
not from meta/episodes: in this dataset the metadata's data/file_index column does not match the files.
If a LeRobot copy of the dataset already exists (~/.cache/huggingface/lerobot/HuggingFaceVLA/libero), it is read from
there and nothing is downloaded.
"""
import argparse
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

REPO_ID = "HuggingFaceVLA/libero"
ROOT = Path(__file__).resolve().parents[2]
LEROBOT_COPY = Path.home() / ".cache/huggingface/lerobot" / REPO_ID
# The ten LIBERO-Goal instructions, in LIBERO's own task order. No other LIBERO suite uses any of them, so they also
# select the Goal episodes in the combined dataset.
GOAL_TASKS = [
    "open the middle drawer of the cabinet",
    "put the bowl on the stove",
    "put the wine bottle on top of the cabinet",
    "open the top drawer and put the bowl inside",
    "put the bowl on top of the cabinet",
    "push the plate to the front of the stove",
    "put the cream cheese in the bowl",
    "turn on the stove",
    "put the bowl on the plate",
    "put the wine bottle on the rack",
]


def episode_ranges(files: list[str], open_file) -> dict[str, tuple[int, int]]:
    """First and last episode index in each data file, from the parquet footer's column statistics."""
    out = {}
    for rel in files:
        with open_file(rel) as fh:
            md = pq.ParquetFile(fh).metadata
            col = md.schema.names.index("episode_index")
            stats = [md.row_group(g).column(col).statistics for g in range(md.num_row_groups)]
            out[rel] = (min(s.min for s in stats), max(s.max for s in stats))
    return out


def dataset_root(revision: str | None, wanted: set[int]) -> tuple[Path, list[str]]:
    """A local folder with meta/ and the data files that hold the wanted episodes (the LeRobot copy if present, else
    downloaded from the Hub), and the list of those files."""
    if (LEROBOT_COPY / "meta/info.json").exists():
        files = sorted(str(p.relative_to(LEROBOT_COPY)) for p in (LEROBOT_COPY / "data").glob("*/*.parquet"))
        ranges = episode_ranges(files, lambda rel: open(LEROBOT_COPY / rel, "rb"))
        return LEROBOT_COPY, [f for f, (lo, hi) in ranges.items() if any(lo <= e <= hi for e in wanted)]
    from huggingface_hub import HfFileSystem, snapshot_download
    fs = HfFileSystem()
    base = f"datasets/{REPO_ID}" + (f"@{revision}" if revision else "")
    files = sorted(p.removeprefix(base + "/") for p in fs.glob(f"{base}/data/*/*.parquet"))
    ranges = episode_ranges(files, lambda rel: fs.open(f"{base}/{rel}", "rb"))
    needed = [f for f, (lo, hi) in ranges.items() if any(lo <= e <= hi for e in wanted)]
    root = Path(snapshot_download(REPO_ID, repo_type="dataset", revision=revision,
                                  allow_patterns=["meta/*", "meta/**/*", *needed]))
    return root, needed


def meta_root(revision: str | None) -> Path:
    if (LEROBOT_COPY / "meta/info.json").exists():
        return LEROBOT_COPY
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(REPO_ID, repo_type="dataset", revision=revision, allow_patterns=["meta/*", "meta/**/*"]))


def goal_episodes(root: Path, per_task: int | None = None) -> pd.DataFrame:
    eps = pd.concat(pd.read_parquet(f, columns=["episode_index", "tasks", "length"])
                    for f in sorted((root / "meta/episodes").glob("*/*.parquet")))
    eps["task"] = [str(t[0]).strip().lower() for t in eps["tasks"]]
    eps = eps[eps.task.isin(GOAL_TASKS)].sort_values("episode_index").reset_index(drop=True)
    assert eps.task.nunique() == 10, "expected all ten LIBERO-Goal tasks"
    if per_task:
        eps = eps.groupby("task", sort=False).head(per_task).sort_values("episode_index").reset_index(drop=True)
    return eps


def shrink(png: bytes, size: int) -> np.ndarray:
    # BOX resampling averages whole source pixels: the right filter for a large reduction (256 -> 64)
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB").resize((size, size), Image.Resampling.BOX))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--out", default=str(ROOT / "data/minivla"))
    ap.add_argument("--revision", default=None, help="Hub revision of the dataset (default: latest)")
    ap.add_argument("--per-task", type=int, default=None, help="keep the first N episodes of each task (default: all)")
    a = ap.parse_args()
    eps = goal_episodes(meta_root(a.revision), a.per_task)
    root, files = dataset_root(a.revision, set(int(e) for e in eps.episode_index))
    local_id = {int(e): i for i, e in enumerate(eps.episode_index)}
    n = int(eps.length.sum())
    out = Path(a.out) / (f"libero_goal_{a.size}" + (f"_{a.per_task}pt" if a.per_task else ""))
    out.mkdir(parents=True, exist_ok=True)
    agent = np.lib.format.open_memmap(out / "agent.npy", "w+", np.uint8, (n, a.size, a.size, 3))
    wrist = np.lib.format.open_memmap(out / "wrist.npy", "w+", np.uint8, (n, a.size, a.size, 3))
    cols = {"state": [], "action": [], "episode": [], "frame": [], "task": []}
    i = 0
    for rel in files:
        t = pq.read_table(root / rel, columns=["observation.images.image", "observation.images.image2",
                                               "observation.state", "action", "episode_index", "frame_index"])
        ep = np.asarray(t.column("episode_index"))
        keep = np.flatnonzero(np.isin(ep, list(local_id)))
        if len(keep) == 0:
            continue
        t = t.take(keep)
        for j, (im1, im2) in enumerate(zip(t.column("observation.images.image").to_pylist(),
                                           t.column("observation.images.image2").to_pylist(), strict=True)):
            agent[i + j], wrist[i + j] = shrink(im1["bytes"], a.size), shrink(im2["bytes"], a.size)
        e = np.asarray(t.column("episode_index"))
        cols["state"].append(np.stack(t.column("observation.state").to_numpy(zero_copy_only=False)).astype(np.float32))
        cols["action"].append(np.stack(t.column("action").to_numpy(zero_copy_only=False)).astype(np.float32))
        cols["episode"].append(np.array([local_id[int(x)] for x in e], np.int32))
        cols["frame"].append(np.asarray(t.column("frame_index"), np.int32))
        cols["task"].append(np.array([GOAL_TASKS.index(eps.task[local_id[int(x)]]) for x in e], np.int32))
        i += len(keep)
        print(f"{rel}: {len(keep)} Goal frames ({i}/{n})", flush=True)
    assert i == n, f"wrote {i} frames, expected {n}"
    agent.flush(), wrist.flush()
    for k, v in cols.items():
        np.save(out / f"{k}.npy", np.concatenate(v))
    # frames in each source file are already in episode order; check that each episode's frames are contiguous
    episode, frame = np.load(out / "episode.npy"), np.load(out / "frame.npy")
    assert (np.diff(episode) >= 0).all() and (frame[np.r_[True, np.diff(episode) > 0]] == 0).all()
    (out / "meta.json").write_text(json.dumps({
        "source": REPO_ID, "revision": a.revision or "latest", "size": a.size, "frames": n, "episodes": len(eps),
        "per_task": a.per_task, "data_files": files,
        "instructions": GOAL_TASKS, "source_episode_ids": [int(x) for x in eps.episode_index],
        "fps": 10, "cameras": {"agent": "observation.images.image", "wrist": "observation.images.image2"},
    }, indent=1))
    print(f"wrote {n} frames from {len(eps)} episodes to {out}")


if __name__ == "__main__":
    main()
