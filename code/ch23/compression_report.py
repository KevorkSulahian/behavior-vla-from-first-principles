"""Chapter 23: what compressing LIBERO-Goal's delta actions costs, measured on the training demonstrations.

For each speed-up s, every training episode is cut into consecutive windows of round(8 s) actions, each window is
compressed into 8 steps with compress_actions, and we count how many compressed deltas exceed LIBERO's limit of 1
(and would be clipped), and how much of the window's total motion clipping would lose. Writes
artifacts/minivla/ch23_compression.json, which the chapter reads.

  python3 code/ch23/compression_report.py
"""
import json
from pathlib import Path

import numpy as np

from minivla.ch09 import default_data_root, load_libero_goal
from minivla.ch10 import episode_tasks, split_episodes
from minivla.ch23 import compress_actions

ROOT = Path(__file__).resolve().parents[2]
SPEEDUPS = (1.0, 1.25, 1.5, 2.0)


def main():
    if not default_data_root().exists():
        raise SystemExit("LIBERO-Goal cache not found: run python3 code/data/prepare_libero_goal.py first")
    data = load_libero_goal()
    action, ep = np.asarray(data["action"]), np.asarray(data["episode"])
    train_eps, _ = split_episodes(episode_tasks(data))
    out = {"execute": 8, "largest_demo_delta": float(np.abs(action[np.isin(ep, train_eps), :6]).max()), "speedups": {}}
    for s in SPEEDUPS:
        n_in = int(round(8 * s))
        beyond, lost, windows = [], [], 0
        for e in train_eps:
            x = action[ep == e]
            for i in range(0, len(x) - n_in + 1, n_in):
                free = compress_actions(x[i:i + n_in], 8, clip=np.inf)[:, :6]
                clipped = np.clip(free, -1, 1)
                beyond.append(np.abs(free) > 1)
                motion = np.abs(free.sum(0)).sum()
                lost.append(np.abs(free.sum(0) - clipped.sum(0)).sum() / motion if motion > 0 else 0.0)
                windows += 1
        beyond = np.concatenate(beyond)
        out["speedups"][str(s)] = {"windows": windows, "share_beyond_limit": float(beyond.mean()),
                                   "share_beyond_by_dim": beyond.mean(0).round(4).tolist(),
                                   "windows_with_clipping": float(np.mean(np.asarray(lost) > 0)),
                                   "motion_lost_mean": float(np.mean(lost))}
        print(f"speed-up {s}: {beyond.mean():.1%} of compressed deltas beyond 1, "
              f"{np.mean(np.asarray(lost) > 0):.0%} of windows clipped, {np.mean(lost):.2%} of motion lost on average")
    path = ROOT / "artifacts/minivla/ch23_compression.json"
    path.write_text(json.dumps(out, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
