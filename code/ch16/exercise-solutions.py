# %% [markdown]
# # Chapter 16: exercise solutions (MiniVLA)
#
# Both exercises use the LIBERO-Goal cache only (no checkpoint, no GPU).

# %%
import numpy as np

from minivla.ch09 import load_libero_goal
from minivla.ch10 import episode_tasks, split_episodes
from minivla.ch14 import stage_labels
from minivla.ch16 import closure_table, gripper_closures

data = load_libero_goal()
data = {k: (v if k == "meta" else np.asarray(v)) for k, v in data.items()}
train_eps, val_eps = split_episodes(episode_tasks(data))
closures = gripper_closures(data)
last = {}
for c in closures:
    last[c["episode"]] = max(last.get(c["episode"], 0), c["number"])
retried = np.array([c["number"] < last[c["episode"]] for c in closures])
opening_mm = np.array([c["min_opening"] * 1000 for c in closures])
held_out = np.isin([c["episode"] for c in closures], val_eps)

# %% [markdown]
# ## Exercise 1: choose the width threshold without the held-out episodes
#
# A closure followed by another one in its episode counts as a failed grasp (a retry); the last closure of an episode
# counts as a success. Sweep the threshold on the training closures, pick the one that catches the most retries with no
# false alarm, and report it on the held-out closures once.

# %%
print(f"training closures: {(~held_out).sum()} ({(retried & ~held_out).sum()} retried)")
for mm in (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0):
    fires = opening_mm < mm
    print(f"threshold {mm:3.1f} mm: catches {(fires & retried & ~held_out).sum():2d} retried, "
          f"false alarms {(fires & ~retried & ~held_out).sum():3d}")
candidates = [mm for mm in np.arange(1.0, 6.01, 0.1) if not ((opening_mm < mm) & ~retried & ~held_out).any()]
best = max(candidates, key=lambda mm: (((opening_mm < mm) & retried & ~held_out).sum(), -mm))
fires = opening_mm < best
print(f"chosen {best:.1f} mm (the smallest threshold that catches the most training retries without a false alarm); "
      f"held-out: catches {(fires & retried & held_out).sum()} of {(retried & held_out).sum()} retried, "
      f"false alarms {(fires & ~retried & held_out).sum()} of {(~retried & held_out).sum()} successful closures")

# %% [markdown]
# The training closures leave a gap: every threshold from about 2.2 mm to 3 mm catches the same five training retries
# with no false alarm, and above 3 mm the bowl-rim grasps start to fire. The choice inside the gap is free (the sweep
# takes its lower end, the chapter's 2.5 mm sits inside it); on the held-out closures it catches the one failed grasp
# that closed tightly and misses the other, a re-grasp that stopped at 14 mm on something in the hand.

# %% [markdown]
# ## Exercise 2: would a finer table see the failed grasps?
#
# Derive the table with 2, 4 and 8 equal-time stages and look up each retried closure at its tightest frame.

# %%
opening = data["state"][:, 6] - data["state"][:, 7]
for n_stages in (2, 4, 8):
    stages = stage_labels(data, n_stages)
    table = closure_table(data, stages, train_eps)
    looked_up = []
    for c in np.array(closures, dtype=object)[retried]:
        rows = np.arange(c["first"], c["last"] + 1)
        tight = rows[np.argmin(opening[rows])]
        looked_up.append(table[c["task"], stages[tight]])
    looked_up = np.array(looked_up)
    print(f"{n_stages} stages: retried closures in a 'never closed' cell (share <= 0.02): "
          f"{(looked_up <= 0.02).sum()} of {len(looked_up)}; table values {np.sort(looked_up).round(2).tolist()}")

# %% [markdown]
# No granularity helps: a failed grasp happens while grasping, and grasping is exactly what the demonstrations do at
# that point of the task. A "never closed here" table detects closures in the wrong place, not grasps that missed.
