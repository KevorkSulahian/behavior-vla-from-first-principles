# %% [markdown]
# # Chapter 11: exercise solutions (MiniVLA's FAST tokenizer)
#
# Both exercises use real LIBERO-Goal action chunks (16 steps x 7 actions); they need the cache from
# `python3 code/data/prepare_libero_goal.py`.

# %%
import numpy as np

from behavior_course.viz import lab
from minivla.ch09 import load_libero_goal
from minivla.ch10 import episode_tasks, split_episodes
from minivla.ch11 import FASTTokenizer, action_chunks

data = load_libero_goal()
train_eps, val_eps = split_episodes(episode_tasks(data))
fit_chunks = action_chunks(data, train_eps, 16, 2000, seed=0)
held_chunks = action_chunks(data, val_eps, 16, 300, seed=1)

# %% [markdown]
# ## Exercise 1: the rate-distortion trade-off on real chunks
#
# Fit one tokenizer per rounding scale and measure, on held-out chunks, the tokens per chunk and the round-trip
# error of the position actions (x, y, z) and the gripper.

# %%
rows = []
for scale in (2, 5, 10, 20, 50):
    tok = FASTTokenizer(16, 7, scale=scale, vocab_size=512).fit(fit_chunks)
    lengths = [len(tok.encode(c)) for c in held_chunks]
    err = np.array([np.abs(tok.decode(tok.encode(c)) - c).max(0) for c in held_chunks]).mean(0)
    rows.append((scale, np.mean(lengths), err[:3].mean(), err[6]))
    print(f"scale {scale:2d}: {np.mean(lengths):5.1f} tokens per chunk, largest error x/y/z {err[:3].mean():.3f}, "
          f"gripper {err[6]:.3f}")
scales = [str(r[0]) for r in rows]
lab.lines(scales, {"tokens per chunk": [r[1] for r in rows]}, "rounding scale", "tokens per chunk", markers=True).show()
lab.lines(scales, {"x, y, z": [r[2] for r in rows], "gripper": [r[3] for r in rows]}, "rounding scale",
          "largest round-trip error", markers=True).show()

# %% [markdown]
# A larger scale keeps more of every coefficient, so the error falls and the token count rises; BPE softens the rise,
# because the extra digits still form recurring patterns. FAST's default of 10 sits where the position error is a few
# hundredths of an action range of about +-1, which is below what a policy reproduces anyway, at around twenty tokens.
#
# ## Exercise 2: how redundant is naive binning on LIBERO?
#
# Bin each action to 256 levels per step, as the naive tokenizer does, and measure how often the next token of a
# dimension equals the current one: the accuracy of a "copy the last token" predictor.

# %%
lo, hi = fit_chunks.reshape(-1, 7).min(0), fit_chunks.reshape(-1, 7).max(0)
bins = np.round((np.clip(held_chunks, lo, hi) - lo) / np.maximum(hi - lo, 1e-6) * 255).astype(int)
same = (np.diff(bins, axis=1) == 0).mean(axis=(0, 1))
close = (np.abs(np.diff(bins, axis=1)) <= 2).mean(axis=(0, 1))
for name, s, c in zip(["x", "y", "z", "roll", "pitch", "yaw", "gripper"], same, close, strict=True):
    print(f"{name:8s} next token identical {s:.0%}, within 2 bins {c:.0%}")

# %% [markdown]
# On LIBERO's 10 Hz actions the gripper token almost never changes, so copying it is nearly always right, and the
# continuous dimensions are often within a couple of bins of the previous step. A next-token loss on binned actions is
# therefore dominated by easy copies, which is the redundancy FAST removes: its tokens describe the chunk's shape as a
# whole instead of repeating each step.
