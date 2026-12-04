# %% [markdown]
# # Chapter 10: exercise solutions (MiniVLA)
#
# Two exercises on the trained policy. Both need the LIBERO-Goal cache (`python3 code/data/prepare_libero_goal.py`);
# the second also needs the checkpoint written by `python3 code/ch10/train_minivla.py`. A GPU makes the first one take
# minutes instead of an hour.

# %%
import math

import numpy as np
import torch

from behavior_course.viz import lab
from minivla.ch09 import InstructionTokenizer, MiniVLA, MiniVLAConfig, load_libero_goal
from minivla.ch10 import (
    ChunkSampler,
    episode_tasks,
    flow_matching_loss,
    sample_actions,
    sample_flow_time,
    split_episodes,
)

device = "cuda" if torch.cuda.is_available() else "cpu"
data = load_libero_goal()
data = {k: (v if k == "meta" else np.asarray(v)) for k, v in data.items()}
tokenizer = InstructionTokenizer(data["meta"]["instructions"])
train_eps, val_eps = split_episodes(episode_tasks(data))
cfg = MiniVLAConfig(vocab=len(tokenizer))
train = ChunkSampler(data, train_eps, cfg.horizon, tokenizer)
val = ChunkSampler(data, val_eps, cfg.horizon, tokenizer, stats=train.stats)
val_idx = np.sort(np.random.default_rng(1).choice(val.index, 512, replace=False))
print(f"device {device}; {len(train_eps)} training and {len(val_eps)} held-out episodes")

# %% [markdown]
# ## Exercise 1: which times to train on
#
# Train the same model twice for 3,000 steps, identical in everything (seed, batches, noise) except how the flow time
# is drawn: PiBehavior's Beta(1.5, 1), or uniform on [0, 1]. Compare the held-out flow-matching loss *at the same
# fixed times*, and the squared error of 10-step samples.

# %%
def short_run(time_sampler, steps=3000, batch=64, seed=0):
    torch.manual_seed(seed)
    model = MiniVLA(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 300) * 0.5 * (1 + math.cos(math.pi * s / steps)))
    rng, losses = np.random.default_rng(seed), []
    autocast = torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda")
    for _ in range(steps):
        b = train.sample(batch, rng, device)
        with autocast:
            prefix, pmask = model.embed_prefix(b["images"], b["text_ids"], b["text_mask"], b["state"])
            loss = flow_matching_loss(model, prefix, pmask, b["actions"], t=time_sampler(batch).to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(loss.item())
    return model.eval(), losses


@torch.no_grad()
def held_out(model, t_value):
    b = val.batch(val_idx, device)
    prefix, pmask = model.embed_prefix(b["images"], b["text_ids"], b["text_mask"], b["state"])
    torch.manual_seed(0)
    loss = flow_matching_loss(model, prefix, pmask, b["actions"], t=torch.full((len(val_idx),), t_value, device=device))
    return loss.item(), prefix, pmask, b["actions"]


samplers = {"Beta(1.5, 1)": sample_flow_time, "uniform": lambda n: torch.rand(n)}
results, curves = {}, {}
for name, sampler in samplers.items():
    model, curves[name] = short_run(sampler)
    per_t = {t: held_out(model, t)[0] for t in (0.1, 0.5, 0.9)}
    _, prefix, pmask, target = held_out(model, 0.5)
    torch.manual_seed(0)
    mse10 = (sample_actions(model, prefix, pmask, 10) - target).square().mean().item()
    results[name] = {**{f"held-out loss at t={t}": v for t, v in per_t.items()}, "10-step error": mse10}
    print(name, {k: round(v, 3) for k, v in results[name].items()})
lab.training_curve(curves, smooth=100, yaxis="flow-matching loss (each run at its own times)").show()

# %% [markdown]
# The two training curves are not comparable with each other: each run's loss is averaged over its own time
# distribution, and the loss is larger at small t, where the target ε - a must be predicted almost from the data alone.
# That is why the comparison is made at fixed times. Read the printed numbers: each schedule is better at the times it
# draws more often (Beta at the noisy end, uniform at the clean end), and the 10-step error shows how much the
# difference matters for the sampled chunks after 3,000 steps. One seed and a short run: differences of a few
# hundredths are within run-to-run noise.

# %% [markdown]
# ## Exercise 2: where do the samples disagree?
#
# A flow policy draws a different chunk each time. Where the demonstrations agree, the samples should agree too;
# where demonstrators did different things (or the policy is unsure), they spread. Load the trained checkpoint, draw
# eight 10-step chunks for 512 held-out frames, and measure the spread: the standard deviation across the eight
# samples, averaged over the chunk, for the position actions (x, y, z) and for the gripper.

# %%
from behavior_course.data.provenance import REPO_ROOT  # noqa: E402

ckpt = torch.load(REPO_ROOT / "data/minivla/checkpoints/minivla_ch10.pt", map_location=device)
policy = MiniVLA(MiniVLAConfig(**ckpt["config"])).to(device).eval()
policy.load_state_dict(ckpt["model"])
b = val.batch(val_idx, device)
with torch.no_grad():
    prefix, pmask = policy.embed_prefix(b["images"], b["text_ids"], b["text_mask"], b["state"])
    torch.manual_seed(0)
    samples = torch.stack([sample_actions(policy, prefix, pmask, 10) for _ in range(8)])   # [8, frames, H, 7]
spread = samples.std(0).mean(1).cpu().numpy()                                                # [frames, 7]
frame = np.asarray(data["frame"])[val_idx]
ep = np.asarray(data["episode"])[val_idx]
length = np.array([np.sum(np.asarray(data["episode"]) == e) for e in ep])
progress = frame / length
bins = np.linspace(0, 1, 11)
which = np.digitize(progress, bins[1:-1])
position_spread = [spread[which == k, :3].mean() for k in range(10)]
gripper_spread = [spread[which == k, 6].mean() for k in range(10)]
lab.lines([f"{int(100 * bins[k])}-{int(100 * bins[k + 1])}%" for k in range(10)],
          {"x, y, z": position_spread, "gripper": gripper_spread},
          "progress through the episode", "spread across 8 samples (normalised units)", markers=True).show()

# %% [markdown]
# The spread is the policy telling you where it is unsure, measured without any demonstration to compare against.
# Two patterns. The position spread is almost the same throughout the episode (about 0.1 in normalised units,
# a little lower at the very end) and across the ten tasks: the policy is about equally unsure of the exact path
# everywhere. The gripper spread is near zero at the start, when the gripper is open in every demonstration, and rises
# in two places: around 30-50% of the way through, where the grasps happen, and around 80-90%, where the releases
# happen. The samples agree on *whether* to grasp but not on exactly *when*. Those are the moments to watch in the
# simulator (chapter 23): a policy that commits to different gripper timings on consecutive chunks can open and close
# hesitantly, the failure that executing chunks and inpainting (chapters 12 and 22) are meant to prevent. The frames
# with the largest position spread, printed below, are mid-episode drawer pulls.

# %%
top = np.argsort(spread[:, :3].mean(1))[-3:][::-1]
for i in top:
    k = val_idx[i]
    print(f"frame {k}: '{data['meta']['instructions'][data['task'][k]]}', {progress[i]:.0%} through, "
          f"position spread {spread[i, :3].mean():.2f}, gripper spread {spread[i, 6]:.2f}")
