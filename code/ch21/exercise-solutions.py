# %% [markdown]
# # Chapter 21: exercise solutions (MiniVLA)
#
# Both exercises replay the held-out episodes with the chapter 10 checkpoint, as `rtc_replay.py` does, so they need
# the LIBERO-Goal cache and the checkpoint (a GPU makes them take a minute or two).

# %%
import sys

import numpy as np
import torch

from behavior_course.data.provenance import REPO_ROOT
from minivla.ch09 import InstructionTokenizer, MiniVLA, MiniVLAConfig, load_libero_goal
from minivla.ch10 import ChunkSampler, episode_tasks, split_episodes

sys.path.insert(0, str(REPO_ROOT / "code/ch21"))
from rtc_replay import replay  # noqa: E402

device = "cuda" if torch.cuda.is_available() else "cpu"
data = load_libero_goal()
data = {k: (v if k == "meta" else np.asarray(v)) for k, v in data.items()}
tokenizer = InstructionTokenizer(data["meta"]["instructions"])
ckpt = torch.load(REPO_ROOT / "data/minivla/checkpoints/minivla_ch10.pt", map_location=device)
cfg = MiniVLAConfig(**ckpt["config"])
model = MiniVLA(cfg).to(device).eval()
model.load_state_dict(ckpt["model"])
train_eps, val_eps = split_episodes(episode_tasks(data))
train = ChunkSampler(data, train_eps, cfg.horizon, tokenizer)
val = ChunkSampler(data, val_eps, cfg.horizon, tokenizer, stats=train.stats)
demo = [val.normalise(data["action"][data["episode"] == e]).astype(np.float32) for e in val_eps]


def summary(executed, execute):
    at, err = [], []
    for x, d in zip(executed, demo, strict=True):
        change = np.square(np.diff(x, axis=0)).mean(1)
        at.append(change[execute - 1::execute])
        err.append(np.square(x - d).mean(1))
    return float(np.concatenate(at).mean()), float(np.concatenate(err).mean())


# %% [markdown]
# ## Exercise 1: how many actions per call?
#
# Execute 4, 8 or 12 of the 16 planned actions before calling the policy again. Fewer means more handovers but a longer
# overlap for RTC to use; more means fewer handovers and a shorter overlap.

# %%
for execute in (4, 8, 12):
    for mode in ("independent", "rtc"):
        executed, _ = replay(model, val, val_eps, execute, mode, 0, device)
        handover, error = summary(executed, execute)
        print(f"execute {execute:2d}, {'RTC' if mode == 'rtc' else 'independent':11s}: step change at handover "
              f"{handover:.3f}, error vs demonstration {error:.3f}")

# %% [markdown]
# RTC helps most when the overlap is long: executing 4 of 16 actions leaves 12 planned ones to guide toward, and the
# handover change falls to about a quarter of the independent one; at 12 of 16 only 4 remain and RTC removes about
# 60%. Independent chunks get less accurate the more often they hand over, since every handover is a fresh draw.

# %% [markdown]
# ## Exercise 2: how hard to pull?
#
# RTC clips its guidance weight at beta (5 in the chapter). Replay with beta = 1, 5 and 20 at 8 actions per call.

# %%
for beta in (1.0, 5.0, 20.0):
    executed, _ = replay(model, val, val_eps, 8, "rtc", 0, device, max_guidance=beta)
    handover, error = summary(executed, 8)
    print(f"beta {beta:4.1f}: step change at handover {handover:.3f}, error vs demonstration {error:.3f}")

# %% [markdown]
# A stronger pull makes the handover smoother, and the gain in agreement with the demonstration saturates by beta = 5;
# a weak pull (beta = 1) leaves about two thirds of the independent chunks' jump in place.
