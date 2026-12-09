# %% [markdown]
# # Chapter 17: exercise solutions (MiniVLA)
#
# Both exercises train MiniVLA for 3,000 steps per noise setting (about 90 s each on a laptop GPU) with the chapter's
# paired loop, so they need the LIBERO-Goal cache and, realistically, a GPU. One seed.

# %%
import numpy as np
import torch

from behavior_course.viz import lab
from minivla.ch09 import InstructionTokenizer, MiniVLA, MiniVLAConfig, load_libero_goal
from minivla.ch10 import ChunkSampler, episode_tasks, sample_actions, split_episodes
from minivla.ch17 import CorrelatedNoise, action_correlation, observation_dependence, train_short

device = "cuda" if torch.cuda.is_available() else "cpu"
data = load_libero_goal()
data = {k: (v if k == "meta" else np.asarray(v)) for k, v in data.items()}
tokenizer = InstructionTokenizer(data["meta"]["instructions"])
cfg = MiniVLAConfig(vocab=len(tokenizer))
train_eps, val_eps = split_episodes(episode_tasks(data))
train = ChunkSampler(data, train_eps, cfg.horizon, tokenizer)
val = ChunkSampler(data, val_eps, cfg.horizon, tokenizer, stats=train.stats)
corr = action_correlation(train)
probe = np.sort(np.random.default_rng(1).choice(val.index, 512, replace=False))


@torch.no_grad()
def held_out_error(model, noise, steps=10, batch=512):
    gen, errs = torch.Generator().manual_seed(123), []
    for s in range(0, len(val.index), batch):
        b = val.batch(val.index[s:s + batch], device)
        prefix, pmask = model.embed_prefix(b["images"], b["text_ids"], b["text_mask"], b["state"])
        z = torch.randn(b["actions"].shape, generator=gen)
        eps = (noise(z) if noise is not None else z).to(device)
        errs.append((sample_actions(model, prefix, pmask, steps, noise=eps) - b["actions"]).square().mean().item())
    return float(np.mean(errs))


# %% [markdown]
# ## Exercise 1: how much correlation?
#
# With beta = 1 the matrix itself must be factored; it is nearly singular (smallest eigenvalue about 3e-4), so add a
# small jitter to the diagonal first.

# %%
betas = (0.0, 0.25, 0.5, 1.0)
models, noises, results = {}, {}, {}
for beta in betas:
    noise = None if beta == 0 else CorrelatedNoise(corr + (1e-4 * np.eye(len(corr)) if beta == 1 else 0),
                                                   cfg.horizon, cfg.action_dim, beta)
    torch.manual_seed(0)
    model, _ = train_short(MiniVLA(cfg), train, steps=3000, seed=0, device=device, noise=noise)
    models[beta], noises[beta] = model, noise
    results[beta] = (observation_dependence(model, val, probe, 0.3, noise=noise, device=device),
                     held_out_error(model, noise))
    print(f"beta {beta:4.2f}: observation dependence at t = 0.3 {results[beta][0]:.2f}, "
          f"held-out chunk error (10 steps) {results[beta][1]:.3f}")

# %%
lab.lines(list(betas), {"observation dependence at t = 0.3": [results[b][0] for b in betas]}, "beta",
          "observation dependence", markers=True)

# %% [markdown]
# Dependence on the observation grows steadily with beta: more correlation in the noise means less of the chunk can be
# read off x_t, so the network has to use what it sees. The held-out error stays flat up to beta = 0.5 and gets worse at
# beta = 1, where the noise is as smooth as the actions and the nearly singular matrix needed a jitter to factor at
# all: one seed, but consistent with PiBehavior's choice of 0.5.

# %% [markdown]
# ## Exercise 2: what does the shortcut model ignore?
#
# The prefix is 128 image patches, 16 word slots and one state token. Swap one part at a time with another frame's.


# %%
@torch.no_grad()
def dependence_by_part(model, noise, t=0.3):
    b = val.batch(probe, device)
    prefix, pmask = model.embed_prefix(b["images"], b["text_ids"], b["text_mask"], b["state"])
    z = torch.randn(b["actions"].shape, generator=torch.Generator().manual_seed(0))
    eps = (noise(z) if noise is not None else z).to(device)
    tt = torch.full((len(probe),), t, device=device)
    x_t = t * eps + (1 - t) * b["actions"]
    v = model(prefix, pmask, x_t, tt)
    parts = {"cameras": slice(0, 128), "words": slice(128, 144), "state": slice(144, 145)}
    out = {}
    for name, part in parts.items():
        swapped, smask = prefix.clone(), pmask.clone()
        swapped[:, part], smask[:, part] = prefix.roll(1, 0)[:, part], pmask.roll(1, 0)[:, part]
        out[name] = float((model(swapped, smask, x_t, tt) - v).square().sum() / v.square().sum())
    return out


for beta in (0.0, 0.5):
    print(f"beta {beta}: " + ", ".join(f"{k} {v:.3f}" for k, v in dependence_by_part(models[beta], noises[beta]).items()))

# %% [markdown]
# Every part of the observation matters about ten times more with correlated noise, and in the same order: the cameras
# most, then the words, then the 8-number state. The white-noise model skips all three at t = 0.3, the cameras
# included, which is the chapter's shortcut seen part by part.
