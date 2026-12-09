# %% [markdown]
# # Chapter 19: exercise solutions (MiniVLA)
#
# Both exercises train MiniVLA for 3,000 steps per setting with the paired loop of chapter 17 (one seed), so they need
# the LIBERO-Goal cache and, realistically, a GPU.

# %%
import numpy as np
import torch

from behavior_course.viz import lab
from minivla.ch09 import InstructionTokenizer, MiniVLA, MiniVLAConfig, load_libero_goal
from minivla.ch10 import ChunkSampler, episode_tasks, sample_actions, split_episodes
from minivla.ch17 import train_short
from minivla.ch19 import multi_sample_flow_loss, multi_sample_loss_hook

device = "cuda" if torch.cuda.is_available() else "cpu"
data = load_libero_goal()
data = {k: (v if k == "meta" else np.asarray(v)) for k, v in data.items()}
tokenizer = InstructionTokenizer(data["meta"]["instructions"])
cfg = MiniVLAConfig(vocab=len(tokenizer))
train_eps, val_eps = split_episodes(episode_tasks(data))
train = ChunkSampler(data, train_eps, cfg.horizon, tokenizer)
val = ChunkSampler(data, val_eps, cfg.horizon, tokenizer, stats=train.stats)


@torch.no_grad()
def held_out_error(model, steps, batch=512):
    gen, errs = torch.Generator().manual_seed(123), []
    for s in range(0, len(val.index), batch):
        b = val.batch(val.index[s:s + batch], device)
        prefix, pmask = model.embed_prefix(b["images"], b["text_ids"], b["text_mask"], b["state"])
        noise = torch.randn(b["actions"].shape, generator=gen).to(device)
        errs.append((sample_actions(model, prefix, pmask, steps, noise=noise) - b["actions"]).square()
                    .mean((1, 2)).float().cpu())
    return torch.cat(errs).mean().item()


def stratified_loss_hook(K, seed=0):
    """Like multi_sample_loss_hook, but the K flow times of each frame are spread evenly: one Beta(1.5, 1) draw sets an
    offset u, and the times are the Beta quantiles of (u + k / K) mod 1 (Kingma et al.'s low-discrepancy sampler,
    applied per frame and mapped through the training distribution)."""
    gen = torch.Generator().manual_seed(10_000 + seed)

    def loss(model, b, eps, t):
        u = ((t.cpu() - 0.001) / 0.999).clamp(1e-6, 1 - 1e-6) ** 1.5         # Beta(1.5, 1) CDF: the draw as a uniform
        grid = torch.remainder(u[None] + torch.arange(K)[:, None] / K, 1.0)    # [K, B], evenly spread
        times = (grid.clamp(1e-6, 1 - 1e-6) ** (1 / 1.5) * 0.999 + 0.001).to(t.device)   # Beta(1.5, 1) quantile
        more_eps = torch.randn((K - 1, *eps.shape), generator=gen).to(eps.device)
        prefix, pmask = model.embed_prefix(b["images"], b["text_ids"], b["text_mask"], b["state"])
        return multi_sample_flow_loss(model, prefix, pmask, b["actions"], torch.cat([eps[None], more_eps]), times)

    return loss


# %% [markdown]
# ## Exercise 1: evenly spread flow times
#
# The Beta(1.5, 1) distribution of chapter 10 has the quantile function u^(1/1.5), so evenly spread uniforms map to
# evenly spread training times. Compare K = 4 with independent and with stratified times.

# %%
models = {}
for name, hook in (("K = 1", multi_sample_loss_hook(1)), ("K = 4, independent t", multi_sample_loss_hook(4)),
                   ("K = 4, stratified t", stratified_loss_hook(4)), ("K = 15, independent t", multi_sample_loss_hook(15))):
    torch.manual_seed(0)
    models[name], _ = train_short(MiniVLA(cfg), train, steps=3000, seed=0, device=device, loss=hook)
    print(f"{name:22s}: held-out error {held_out_error(models[name], 10):.3f} (10 Euler steps)")

# %% [markdown]
# Spreading four flow times evenly over the training distribution does as well as fifteen independent ones: what the
# extra draws buy is coverage of t, and stratification buys it without more draws.

# %% [markdown]
# ## Exercise 2: one step or ten?
#
# The chapter found that more flow samples help ten-step sampling but not one-step sampling. Sweep the number of Euler
# steps for the K = 1 and K = 15 models.

# %%
steps_list = (1, 2, 3, 5, 10, 20)
curves = {name: [held_out_error(models[name], s) for s in steps_list] for name in ("K = 1", "K = 15, independent t")}
for name, errs in curves.items():
    print(f"{name:22s}: " + ", ".join(f"{s} steps {e:.3f}" for s, e in zip(steps_list, errs, strict=True)))
lab.lines(list(steps_list), curves, "Euler steps at sampling", "held-out chunk error", markers=True)


# %% [markdown]
# For both models the squared error grows with the number of Euler steps. One step returns the network's estimate of
# the mean chunk, which is what squared error rewards; more steps follow the field toward one plausible chunk, which
# a single demonstration may not match (chapter 10 found the same). More flow samples per frame do not change the
# one-step mean, but they make the field accurate at the times the later steps visit, and the growth with steps is
# about half as large.

