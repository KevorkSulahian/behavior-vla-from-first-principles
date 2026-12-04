# %% [markdown]
# # Chapter 12: exercise solutions (MiniVLA)
#
# Does masking the steps that run past an episode's end change what MiniVLA learns? Two short training runs,
# identical (seed, batches, noise, times) except for the loss: chapter 10's loss over all 16 steps, including the
# repeated last action, and chapter 12's masked loss over the real steps only. Needs the LIBERO-Goal cache and,
# realistically, a GPU (two runs of 3,000 steps).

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
from minivla.ch12 import masked_flow_matching_loss, valid_steps

device = "cuda" if torch.cuda.is_available() else "cpu"
data = load_libero_goal()
data = {k: (v if k == "meta" else np.asarray(v)) for k, v in data.items()}
tokenizer = InstructionTokenizer(data["meta"]["instructions"])
cfg = MiniVLAConfig(vocab=len(tokenizer))
train_eps, val_eps = split_episodes(episode_tasks(data))
train = ChunkSampler(data, train_eps, cfg.horizon, tokenizer)
val = ChunkSampler(data, val_eps, cfg.horizon, tokenizer, stats=train.stats)


def short_run(masked, steps=3000, batch=64, seed=0):
    torch.manual_seed(seed)
    model = MiniVLA(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 300) * 0.5 * (1 + math.cos(math.pi * s / steps)))
    rng, gen, losses = np.random.default_rng(seed), torch.Generator().manual_seed(seed), []
    autocast = torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda")
    for _ in range(steps):
        idx = np.sort(rng.choice(train.index, batch))
        b = train.batch(idx, device)
        noise = torch.randn(b["actions"].shape, generator=gen).to(device)      # same noise and times in both runs
        t = sample_flow_time(batch).to(device)
        with autocast:
            prefix, pmask = model.embed_prefix(b["images"], b["text_ids"], b["text_mask"], b["state"])
            if masked:
                loss = masked_flow_matching_loss(model, prefix, pmask, b["actions"], valid_steps(data, idx, cfg.horizon),
                                                 noise=noise, t=t)
            else:
                loss = flow_matching_loss(model, prefix, pmask, b["actions"], noise=noise, t=t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(loss.item())
    return model.eval(), losses


models, curves = {}, {}
for name, masked in (("repeat the last action", False), ("mask padded steps", True)):
    models[name], curves[name] = short_run(masked)
lab.training_curve(curves, smooth=100).show()

# %% [markdown]
# Now evaluate on held-out frames whose 16-step window crosses the episode's end. Two numbers: the error on the
# *real* steps of those windows (what both models should get right), and how much motion each model predicts for the
# steps *after* the end (where the repeat-trained model was taught to keep moving).

# %%
ep = np.asarray(data["episode"])
crossing = val.index[~valid_steps(data, val.index, cfg.horizon).numpy().all(1)]
b = val.batch(crossing, device)
valid = valid_steps(data, crossing, cfg.horizon).to(device)
raw_target = val.denormalise(b["actions"].cpu().numpy())
for name, model in models.items():
    with torch.no_grad():
        prefix, pmask = model.embed_prefix(b["images"], b["text_ids"], b["text_mask"], b["state"])
        torch.manual_seed(0)
        pred = sample_actions(model, prefix, pmask, 10)
    err = (pred - b["actions"]).square().mean(-1)
    real_err = (err * valid).sum() / valid.sum()
    raw = val.denormalise(pred.float().cpu().numpy())
    past_end = ~valid.cpu().numpy()
    motion = np.abs(raw[..., :3]).max(-1)[past_end].mean()
    print(f"{name:24s} error on real steps {real_err.item():.3f}; predicted |x, y, z| after the end {motion:.3f}")
print(f"held-out windows crossing the end: {len(crossing)}; the repeated last actions there have |x, y, z| "
      f"{np.abs(raw_target[..., :3]).max(-1)[~valid.cpu().numpy()].mean():.3f}")

# %% [markdown]
# Read the two printed lines against the last one. On the real steps of these windows the two models are as good as
# each other: masking removes about one training target in eight near episode ends and changes little else. After the
# end, both models predict more motion than the repeated last action itself, and the masked model slightly more than
# the repeat-trained one, so repetition is not what makes the model keep moving there. A frame near the end of an
# episode looks like frames in the middle of other episodes, and the model predicts the motion it learned for those;
# nothing in either loss teaches it to stop. In closed loop MiniVLA executes only the first few steps of every chunk
# (chapter 23) and the episode ends when the task succeeds, so these steps are rarely executed. The masked loss is the
# principled choice; this measurement does not show it making a difference, which fits LeRobot's SmolVLA (masked)
# and PiBehavior (not masked) both working. One seed and 3,000 steps per run.
