# %% [markdown]
# # Chapter 23: exercise solutions (MiniVLA)
#
# The simulator runs need LIBERO, which lives in the LeRobot environment (see `libero_eval.py`), so these solutions
# work from the LIBERO-Goal cache and from the saved simulator results in `artifacts/minivla/ch23_libero.json`.

# %%
import json

import numpy as np
import pandas as pd

from behavior_course.data.provenance import REPO_ROOT
from minivla.ch09 import load_libero_goal
from minivla.ch10 import episode_tasks, split_episodes
from minivla.ch23 import compress_actions

DIMS = ["x", "y", "z", "roll", "pitch", "yaw"]

# %% [markdown]
# ## Exercise 1: which channels saturate, and how many planned actions can be compressed safely?
#
# Compress every training window of n planned actions into 8 steps and count deltas beyond 1, per action dimension.

# %%
data = load_libero_goal()
action, ep = np.asarray(data["action"]), np.asarray(data["episode"])
train_eps, _ = split_episodes(episode_tasks(data))
rows = []
for n_in in (8, 9, 10, 12, 16):
    beyond = []
    for e in train_eps:
        x = action[ep == e]
        for i in range(0, len(x) - n_in + 1, n_in):
            beyond.append(np.abs(compress_actions(x[i:i + n_in], 8, clip=np.inf)[:, :6]) > 1)
    share = np.concatenate(beyond).mean(0)
    rows.append({"planned actions in 8 steps": n_in, "speed-up": n_in / 8, **dict(zip(DIMS, share.round(3), strict=True))})
pd.DataFrame(rows)

# %% [markdown]
# Only translation saturates, z (up and down) most; rotation never does: the demonstrators moved the arm's position
# close to the controller's limit and turned the wrist slowly. Even 9 actions in 8 steps (1.125x) clips some
# translation deltas, about one z delta in ten.

# %% [markdown]
# ## Exercise 2: how many episodes would show the speed-up's effect?
#
# The paired comparison counts episodes solved by only one configuration. With p01 and p10 the shares of episodes won
# by compression only and by the plain executor only, the exact McNemar test's power at n episodes can be estimated by
# simulation.

# %%
sim = json.loads((REPO_ROOT / "artifacts/minivla/ch23_libero.json").read_text())
base = pd.DataFrame(sim["configs"]["baseline"]["episodes"])
comp = pd.DataFrame(sim["configs"]["compression 1.25x"]["episodes"])
m = base.merge(comp, on=["task", "episode"], suffixes=("_base", "_comp"))
p_comp = float((m.success_comp & ~m.success_base).mean())
p_base = float((m.success_base & ~m.success_comp).mean())
print(f"measured: compression only {p_comp:.0%}, plain only {p_base:.0%}, difference {p_comp - p_base:+.0%}")


def mcnemar_p(b, c):
    from math import comb
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


rng = np.random.default_rng(0)
for n in (100, 300, 1000, 3000):
    hits = 0
    for _ in range(500):
        draws = rng.choice(3, size=n, p=[p_comp, p_base, 1 - p_comp - p_base])
        hits += mcnemar_p(int((draws == 0).sum()), int((draws == 1).sum())) < 0.05
    print(f"{n:5d} paired episodes: the test detects the difference {hits / 500:.0%} of the time")

# %% [markdown]
# If the measured rates were the truth, 100 episodes would detect the speed-up's effect one time in five; it takes on the
# order of a thousand paired episodes (all 50 of LIBERO's initial states per task, twice) to be confident. The
# discordant episodes, which are what makes this expensive, come from the policy's sampling noise as much as from the
# configurations.
