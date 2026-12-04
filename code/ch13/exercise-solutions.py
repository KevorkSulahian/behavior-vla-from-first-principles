# %% [markdown]
# # Chapter 13: exercise solutions (MiniVLA)
#
# Exercise 1 trains two models (words against a task id) for 3,000 steps each, so it needs the LIBERO-Goal cache and,
# realistically, a GPU. Exercise 2 uses the checkpoint from chapter 10.

# %%
import math

import numpy as np
import torch

from behavior_course.data.provenance import REPO_ROOT
from minivla.ch09 import InstructionTokenizer, MiniVLA, MiniVLAConfig, load_libero_goal
from minivla.ch10 import (
    ChunkSampler,
    episode_tasks,
    flow_matching_loss,
    sample_actions,
    split_episodes,
)
from minivla.ch13 import MiniVLATaskID, chunk_error_given_instruction

device = "cuda" if torch.cuda.is_available() else "cpu"
data = load_libero_goal()
data = {k: (v if k == "meta" else np.asarray(v)) for k, v in data.items()}
tokenizer = InstructionTokenizer(data["meta"]["instructions"])
cfg = MiniVLAConfig(vocab=len(tokenizer))
train_eps, val_eps = split_episodes(episode_tasks(data))
train = ChunkSampler(data, train_eps, cfg.horizon, tokenizer)
val = ChunkSampler(data, val_eps, cfg.horizon, tokenizer, stats=train.stats)

# %% [markdown]
# ## Exercise 1: words or a task id?
#
# Two runs, identical in seed, batches and noise, differing only in how the task enters the prefix.

# %%
def short_run(task_id, steps=3000, batch=64, seed=0):
    torch.manual_seed(seed)
    model = (MiniVLATaskID(cfg) if task_id else MiniVLA(cfg)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 300) * 0.5 * (1 + math.cos(math.pi * s / steps)))
    rng, gen = np.random.default_rng(seed), torch.Generator().manual_seed(seed)
    autocast = torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda")
    for _ in range(steps):
        idx = np.sort(rng.choice(train.index, batch))
        b = train.batch(idx, device)
        noise = torch.randn(b["actions"].shape, generator=gen).to(device)
        with autocast:
            text = torch.as_tensor(data["task"][idx], device=device) if task_id else b["text_ids"]
            prefix, pmask = model.embed_prefix(b["images"], text, b["text_mask"], b["state"])
            loss = flow_matching_loss(model, prefix, pmask, b["actions"], noise=noise)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    return model.eval()


@torch.no_grad()
def held_out_error(model, task_id):
    errs = []
    for s in range(0, len(val.index), 512):
        idx = val.index[s:s + 512]
        b = val.batch(idx, device)
        text = torch.as_tensor(data["task"][idx], device=device) if task_id else b["text_ids"]
        prefix, pmask = model.embed_prefix(b["images"], text, b["text_mask"], b["state"])
        torch.manual_seed(0)
        errs.append((sample_actions(model, prefix, pmask, 1) - b["actions"]).square().mean((1, 2)).float().cpu())
    return torch.cat(errs).mean().item()


for name, task_id in (("instruction words", False), ("task id", True)):
    model = short_run(task_id)
    print(f"{name:18s} {sum(p.numel() for p in model.parameters()):,} parameters, held-out one-step error "
          f"{held_out_error(model, task_id):.3f}")

# %% [markdown]
# The two are about equally good on held-out episodes (one seed each; a difference of a hundredth is within run-to-run
# noise). On LIBERO-Goal ten fixed sentences and ten task ids carry exactly the same information, so this is the
# expected result; the task id costs a few more parameters (its 10 x 128 table replaces nothing, since the word
# table stays in the model unused) and saves 15 prefix tokens.
#
# ## Exercise 2: a sentence it has never seen
#
# The word tokenizer only knows the 24 words of the ten instructions. A paraphrase with a new word cannot even be
# encoded:

# %%
try:
    tokenizer.encode(["place the bowl onto the plate"])
except KeyError as missing:
    print("unknown word:", missing)

# %% [markdown]
# Dropping unknown words (treating them as padding) lets a paraphrase through. Does the trained policy still act on it?
# Score the chapter 10 checkpoint on the held-out frames of "put the bowl on the plate", with the original sentence,
# with paraphrases whose unknown words are dropped, and with no instruction.

# %%
def encode_dropping_unknown(text):
    words = [w for w in text.lower().split() if w in tokenizer.vocab]
    ids = torch.zeros(1, tokenizer.max_len, dtype=torch.long)
    ids[0, :len(words)] = torch.tensor([tokenizer.vocab[w] for w in words])
    return ids, ids > 0


ckpt = torch.load(REPO_ROOT / "data/minivla/checkpoints/minivla_ch10.pt", map_location=device)
policy = MiniVLA(MiniVLAConfig(**ckpt["config"])).to(device).eval()
policy.load_state_dict(ckpt["model"])
task = data["meta"]["instructions"].index("put the bowl on the plate")
frames = val.index[data["task"][val.index] == task]
for text in ("put the bowl on the plate", "place the bowl onto the plate", "move the bowl to the plate",
             "put the plate on the bowl"):
    ids, mask = encode_dropping_unknown(text)
    sampler_ids, sampler_mask = val.text_ids.clone(), val.text_mask.clone()
    val.text_ids[task], val.text_mask[task] = ids[0], mask[0]                  # swap in the paraphrase for this task
    err, _ = chunk_error_given_instruction(policy, val, frames, device=device)
    val.text_ids, val.text_mask = sampler_ids, sampler_mask
    kept = " ".join(w for w in text.split() if w in tokenizer.vocab)
    print(f"{text!r:34s} -> reads {kept!r:30s} error {err.mean():.3f}")
blank, _ = chunk_error_given_instruction(policy, val, frames, blank=True, device=device)
print(f"{'(no instruction)':34s}    {'':30s} error {blank.mean():.3f}")

# %% [markdown]
# Three things to read off. Dropping the unknown words leaves the policy far better off than having no instruction:
# "the bowl the plate" still names the objects, and the objects are most of what distinguishes the ten tasks. The
# paraphrases are worse than the original sentence, because a different set of words is a different input. And
# swapping the roles, "put the plate on the bowl", barely hurts: the policy reads which words are present much more
# than their order. That is what its training data asks of it. No two of the ten instructions use the same words in a
# different order, so word order never had to be learned. A word-level tokenizer over ten sentences is a task id with
# extra steps; generalising to new sentences needs a pretrained language model, which is what PaliGemma gives π0.

