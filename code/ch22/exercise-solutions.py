# %% [markdown]
# # Chapter 22: exercise solutions (MiniVLA)
#
# Both exercises replay the held-out episodes as `inpaint_replay.py` does, with the correlated-noise checkpoint it
# saved (and, in exercise 2, the chapter 10 checkpoint), so they need the LIBERO-Goal cache and both checkpoints.

# %%
import sys

import numpy as np
import torch

from behavior_course.data.provenance import REPO_ROOT
from minivla.ch09 import InstructionTokenizer, MiniVLA, MiniVLAConfig, load_libero_goal
from minivla.ch10 import ChunkSampler, episode_tasks, split_episodes
from minivla.ch17 import CorrelatedNoise, action_correlation
from minivla.ch22 import inpainting_matrix

sys.path.insert(0, str(REPO_ROOT / "code/ch22"))
from inpaint_replay import BETA, EXECUTE, KEEP, replay  # noqa: E402

device = "cuda" if torch.cuda.is_available() else "cpu"
data = load_libero_goal()
data = {k: (v if k == "meta" else np.asarray(v)) for k, v in data.items()}
tokenizer = InstructionTokenizer(data["meta"]["instructions"])
train_eps, val_eps = split_episodes(episode_tasks(data))
cfg = MiniVLAConfig(vocab=len(tokenizer))
train = ChunkSampler(data, train_eps, cfg.horizon, tokenizer)
val = ChunkSampler(data, val_eps, cfg.horizon, tokenizer, stats=train.stats)
corr = action_correlation(train)
noise = CorrelatedNoise(corr, cfg.horizon, cfg.action_dim, BETA)
M = inpainting_matrix(BETA * corr + (1 - BETA) * np.eye(len(corr)), KEEP, cfg.action_dim)
demo = [val.normalise(data["action"][data["episode"] == e]).astype(np.float32) for e in val_eps]


def load(name):
    ckpt = torch.load(REPO_ROOT / "data/minivla/checkpoints" / name, map_location=device)
    model = MiniVLA(MiniVLAConfig(**ckpt["config"])).to(device).eval()
    model.load_state_dict(ckpt["model"])
    return model


def report(label, executed, seams, pinned):
    changes = [np.square(np.diff(x, axis=0)).mean(1) for x in executed]
    at = np.concatenate([c[EXECUTE - 1::EXECUTE] for c in changes]).mean()
    err = np.concatenate([np.square(x - d).mean(1) for x, d in zip(executed, demo, strict=True)]).mean()
    print(f"{label:42s}: seam {np.mean(seams):.3f}, handover {at:.3f}, pinned off target {np.mean(pinned):.3f}, "
          f"error vs demo {err:.3f}")


corr_model = load("minivla_ch22_corr.pt")

# %% [markdown]
# ## Exercise 1: when to release the constraint
#
# PiBehavior stops pinning when t <= 0.3. Pin through every step but the last (release 0), stop at 0.3, or stop
# early (0.6).

# %%
for release in (0.0, 0.3, 0.6):
    report(f"replace + propagate, release at t = {release}",
           *replay(corr_model, val, val_eps, noise, "propagate", M, device, release=release))

# %% [markdown]
# The release time is a trade. Pinning almost to the end keeps the pinned steps on their targets and makes the handover
# almost as smooth as a step inside a chunk, smoother than RTC in the chapter, at the same error and with a slightly
# larger seam: the network gets no last steps to blend the pinned values into what follows. Releasing at t = 0.6 lets
# the pinned steps drift most of the way back to an independent draw. PiBehavior's 0.3 sits between.

# %% [markdown]
# ## Exercise 2: propagation with the wrong noise
#
# The chapter 10 policy was trained with white noise, so its correct M is zero and propagation is replacement. Apply
# the beta = 0.5 matrix to it anyway.

# %%
white_model = load("minivla_ch10.pt")
for label, mode in (("white-noise policy, replace", "replace"), ("white-noise policy, propagate with beta-0.5 M",
                                                                 "propagate")):
    report(label, *replay(white_model, val, val_eps, lambda z: z, mode, M, device))

# %% [markdown]
# Even on a policy trained with white noise, propagating through the actions' correlation helps a little (a smaller
# seam and handover): the free steps of a real chunk are correlated with the pinned ones whatever noise the network
# was trained on, so shifting them along is closer to right than leaving them. The errors here are lower than in
# exercise 1 because this policy trained for 20,000 steps, not 3,000; compare within a policy, not across.

