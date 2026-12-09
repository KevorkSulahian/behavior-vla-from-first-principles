# %% [markdown]
# # Chapter 14: exercise solutions (MiniVLA)
#
# All three exercises use the LIBERO-Goal cache and the chapter 10 checkpoint. Exercises 1 and 3 need only the frozen
# policy's features (seconds on a GPU, a few minutes on a CPU); exercise 2 trains two models for 3,000 steps each,
# which realistically needs a GPU.

# %%
import math

import numpy as np
import torch

from behavior_course.data.provenance import REPO_ROOT
from behavior_course.viz import lab
from minivla.ch09 import InstructionTokenizer, MiniVLA, MiniVLAConfig, load_libero_goal
from minivla.ch10 import (
    ChunkSampler,
    episode_tasks,
    flow_matching_loss,
    sample_actions,
    split_episodes,
)
from minivla.ch14 import (
    MiniVLAStage,
    VotingTracker,
    fit_stage_head,
    forward_filter,
    prefix_features,
    stage_labels,
)

device = "cuda" if torch.cuda.is_available() else "cpu"
data = load_libero_goal()
data = {k: (v if k == "meta" else np.asarray(v)) for k, v in data.items()}
tokenizer = InstructionTokenizer(data["meta"]["instructions"])
train_eps, val_eps = split_episodes(episode_tasks(data))
ep = data["episode"]
train_rows, val_rows = np.isin(ep, train_eps), np.isin(ep, val_eps)

ckpt = torch.load(REPO_ROOT / "data/minivla/checkpoints/minivla_ch10.pt", map_location=device)
policy = MiniVLA(MiniVLAConfig(**ckpt["config"])).to(device).eval()
policy.load_state_dict(ckpt["model"])
cfg = policy.cfg
train = ChunkSampler(data, train_eps, cfg.horizon, tokenizer)
val = ChunkSampler(data, val_eps, cfg.horizon, tokenizer, stats=train.stats)
features = prefix_features(policy, train, np.arange(len(ep)), device).numpy()
median_length = float(np.median(np.bincount(ep)[train_eps]))


def episode_probs(head, episodes):
    """The head's stage probabilities for every frame, split by episode."""
    with torch.no_grad():
        probs = head(torch.as_tensor(features)).softmax(-1).numpy()
    return [probs[ep == e] for e in episodes]


def wrong_rate(probs_by_episode, labels, episodes, every, n_stages, estimator):
    wrong = []
    for probs, e in zip(probs_by_episode, episodes, strict=True):
        p, true = probs[::every], labels[ep == e][::every]
        wrong.append(estimator(p, n_stages, every) != true)
    return float(np.concatenate(wrong).mean())


def voting(p, n_stages, every, history=3, votes=2):
    tracker = VotingTracker(n_stages, history, votes)
    return np.array([tracker.update(x) for x in p.argmax(1)])


def filtering(p, n_stages, every):
    return forward_filter(p, 1 - every / (median_length / n_stages))


# %% [markdown]
# ## Exercise 1: how many stages?
#
# Fit the stage head with 2, 4 and 8 equal-time stages. More stages make each label more informative but put more
# frames near a boundary, and leave fewer policy calls per stage.

# %%
for n_stages in (2, 4, 8):
    labels = stage_labels(data, n_stages)
    head, _ = fit_stage_head(features[train_rows], labels[train_rows], n_stages)
    probs = episode_probs(head, val_eps)
    pred = np.concatenate(probs).argmax(1)
    true = np.concatenate([labels[ep == e] for e in val_eps])
    wrong = pred != true
    print(f"{n_stages} stages ({median_length / n_stages / 10:.1f} calls per stage at one call per 10 frames): "
          f"held-out accuracy {1 - wrong.mean():.1%}, neighbour share of errors "
          f"{(np.abs(pred - true) == 1)[wrong].mean():.0%}; wrong at one call per 10 frames: raw "
          f"{wrong_rate(probs, labels, val_eps, 10, n_stages, lambda p, n, k: p.argmax(1)):.1%}, voting "
          f"{wrong_rate(probs, labels, val_eps, 10, n_stages, voting):.1%}, filter "
          f"{wrong_rate(probs, labels, val_eps, 10, n_stages, filtering):.1%}")

# %% [markdown]
# More stages cost both ways: the labels get harder (accuracy falls as boundaries multiply) and the calls per stage
# fall. The second effect dominates for the voting rule, whose error grows far faster than the raw classifier's once a
# stage is shorter than three calls. The forward filter tracks the raw classifier at every granularity.

# %% [markdown]
# ## Exercise 2: does the policy use a stage input?
#
# Two runs, identical in seed, batches, noise and flow times, differing only in the stage token. Then the staged policy
# is scored on every held-out frame with the true stage, with the forward filter's stage (from a stage head on the
# chapter 10 features, called every frame), and with a wrong stage (two stages away), next to the plain policy.

# %%
S = 4
labels = stage_labels(data, S)
head, _ = fit_stage_head(features[train_rows], labels[train_rows], S)
tracked = np.zeros(len(ep), dtype=np.int64)
for probs, e in zip(episode_probs(head, val_eps), val_eps, strict=True):
    tracked[ep == e] = filtering(probs, S, 1)
print(f"filtered stage wrong on {np.mean(tracked[val_rows] != labels[val_rows]):.1%} of held-out frames")


def short_run(staged, steps=3000, batch=64, seed=0):
    torch.manual_seed(seed)
    model = (MiniVLAStage(cfg, n_stages=S) if staged else MiniVLA(cfg)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / 300) * 0.5 * (1 + math.cos(math.pi * s / steps)))
    rng, gen = np.random.default_rng(seed), torch.Generator().manual_seed(seed)
    autocast = torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda")
    losses = []
    for _ in range(steps):
        idx = np.sort(rng.choice(train.index, batch))
        b = train.batch(idx, device)
        noise = torch.randn(b["actions"].shape, generator=gen).to(device)
        t = (torch.distributions.Beta(1.5, 1.0).sample((batch,)) * 0.999 + 0.001).to(device)
        extra = (torch.as_tensor(data["task"][idx]), torch.as_tensor(labels[idx])) if staged else ()
        with autocast:
            prefix, pmask = model.embed_prefix(b["images"], b["text_ids"], b["text_mask"], b["state"], *extra)
            loss = flow_matching_loss(model, prefix, pmask, b["actions"], noise=noise, t=t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(loss.item())
    return model.eval(), losses


@torch.no_grad()
def held_out_error(model, stage=None):
    errs = []
    for s in range(0, len(val.index), 512):
        idx = val.index[s:s + 512]
        b = val.batch(idx, device)
        extra = (torch.as_tensor(data["task"][idx]), torch.as_tensor(stage[idx])) if stage is not None else ()
        prefix, pmask = model.embed_prefix(b["images"], b["text_ids"], b["text_mask"], b["state"], *extra)
        torch.manual_seed(0)
        errs.append((sample_actions(model, prefix, pmask, 1) - b["actions"]).square().mean((1, 2)).float().cpu())
    return torch.cat(errs).mean().item()


plain, plain_loss = short_run(False)
staged, staged_loss = short_run(True)
print(f"plain MiniVLA                    held-out one-step error {held_out_error(plain):.3f}")
for name, stage in (("true stage", labels), ("filtered stage", tracked), ("wrong stage (+2)", (labels + 2) % S)):
    print(f"MiniVLAStage, {name:18s} held-out one-step error {held_out_error(staged, stage):.3f}")

# %% [markdown]
# With the true stage, the stage token is worth nothing here: the cameras, the arm state and the instruction already
# tell the policy where it is (the chapter's probe read the stage from those features). With the filtered stage it is
# slightly worse than no token at all, and with a wrong stage it is worse than predicting the mean action: the policy
# trusts the token more than its eyes. One seed, 3,000 steps: the small differences are within noise, the wrong-stage
# collapse is not. On LIBERO-Goal the stage input is all risk; it pays off only where the observation cannot say where
# the task is, as in the long BEHAVIOR tasks.

# %%
lab.training_curve({"plain MiniVLA": plain_loss, "MiniVLAStage": staged_loss}, smooth=100)

# %% [markdown]
# ## Exercise 3: tune the tracker for short tasks
#
# Choose the voting rule's history length and vote count on the *training* episodes (the head has seen them, so
# their predictions are a little better than held-out ones), at one call per 10 frames, then report the held-out error
# once for the chosen rule.

# %%
train_probs = episode_probs(head, train_eps)
candidates = [(h, v) for h in (1, 2, 3, 4) for v in range(1, h + 1) if v > h / 2 or h == 1]
scores = {(h, v): wrong_rate(train_probs, labels, train_eps, 10, S,
                             lambda p, n, k, h=h, v=v: voting(p, n, k, h, v)) for h, v in candidates}
for (h, v), score in scores.items():
    print(f"history {h}, votes {v}: wrong on {score:.1%} of training calls")
h, v = min(scores, key=scores.get)
held = wrong_rate(episode_probs(head, val_eps), labels, val_eps, 10, S, lambda p, n, k: voting(p, n, k, h, v))
print(f"chosen: history {h}, votes {v}; held-out wrong {held:.1%} (PiBehavior's 3/2 rule: "
      f"{wrong_rate(episode_probs(head, val_eps), labels, val_eps, 10, S, voting):.1%})")

# %% [markdown]
# A history of one wins: with fewer than three calls per stage, waiting for votes costs more than the occasional
# flicker. It still moves at most one stage per call, so a single prediction far off cannot throw it across the task.

