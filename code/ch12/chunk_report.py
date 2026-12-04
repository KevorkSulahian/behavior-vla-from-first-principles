"""Chapter 12 as one script: measure MiniVLA's action chunks on the LIBERO-Goal demonstrations.

Prints, for a chunk length (default 16): the spread of each action at every chunk position, as stored (per-step
end-effector displacement) and accumulated from the chunk's start (PiBehavior's representation); how many training
windows run past their episode's end; and what an episode's final action looks like, which is what the chunk sampler
repeats into those windows.

  python3 code/ch12/chunk_report.py
  python3 code/ch12/chunk_report.py --horizon 50
"""
import argparse

import numpy as np

from minivla.ch09 import default_data_root, load_libero_goal
from minivla.ch10 import episode_tasks, split_episodes
from minivla.ch11 import action_chunks
from minivla.ch12 import valid_steps

NAMES = ["x", "y", "z", "roll", "pitch", "yaw", "gripper"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--horizon", type=int, default=16)
    a = ap.parse_args()
    if not default_data_root().exists():
        raise SystemExit("LIBERO-Goal cache not found: run python3 code/data/prepare_libero_goal.py first")
    data = load_libero_goal()
    train_eps, _ = split_episodes(episode_tasks(data))
    chunks = action_chunks(data, train_eps, a.horizon, 5000)
    per_step, accumulated = chunks.std(0), np.cumsum(chunks, axis=1).std(0)
    print(f"spread at chunk positions 0 / {a.horizon // 2} / {a.horizon - 1}:")
    for d, name in enumerate(NAMES[:6]):
        print(f"  {name:6s} per step {per_step[0, d]:.3f} / {per_step[a.horizon // 2, d]:.3f} / {per_step[-1, d]:.3f}"
              f"   accumulated {accumulated[0, d]:.3f} / {accumulated[a.horizon // 2, d]:.3f} / {accumulated[-1, d]:.3f}")
    ep = np.asarray(data["episode"])
    crossing = ~valid_steps(data, np.arange(len(ep)), a.horizon).numpy().all(1)
    last = np.asarray(data["action"])[np.r_[np.flatnonzero(np.diff(ep)), len(ep) - 1]]
    print(f"{crossing.mean():.1%} of windows run past their episode's end; final actions: mean |x, y, z| "
          f"{np.abs(last[:, :3]).mean():.3f}, {np.mean(np.abs(last[:, :3]).max(1) < 0.05):.0%} nearly still")


if __name__ == "__main__":
    main()
