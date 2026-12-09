# %% [markdown]
# # Chapter 18: exercise solutions (MiniVLA)
#
# Both exercises train with the paired loop of chapter 17 (one seed), so they need the LIBERO-Goal cache and,
# realistically, a GPU; the first also needs the chapter 10 checkpoint.

# %%
import numpy as np
import torch

from behavior_course.data.provenance import REPO_ROOT
from minivla.ch09 import InstructionTokenizer, MiniVLA, MiniVLAConfig, load_libero_goal
from minivla.ch10 import ChunkSampler, episode_tasks, sample_actions, split_episodes
from minivla.ch17 import train_short
from minivla.ch18 import MiniVLAKVMix

device = "cuda" if torch.cuda.is_available() else "cpu"
data = load_libero_goal()
data = {k: (v if k == "meta" else np.asarray(v)) for k, v in data.items()}
tokenizer = InstructionTokenizer(data["meta"]["instructions"])
train_eps, val_eps = split_episodes(episode_tasks(data))


@torch.no_grad()
def held_out_error(model, sampler, steps=10, batch=512):
    gen, errs = torch.Generator().manual_seed(123), []
    for s in range(0, len(sampler.index), batch):
        b = sampler.batch(sampler.index[s:s + batch], device)
        prefix, pmask = model.embed_prefix(b["images"], b["text_ids"], b["text_mask"], b["state"])
        noise = torch.randn(b["actions"].shape, generator=gen).to(device)
        errs.append((sample_actions(model, prefix, pmask, steps, noise=noise) - b["actions"]).square()
                    .mean((1, 2)).float().cpu())
    return torch.cat(errs).mean().item()


def describe(model):
    for name in ("k_coeffs", "v_coeffs"):
        W = getattr(model.kv_mix, name).detach().float().cpu().numpy()
        off = W - np.diag(np.diag(W))
        d, s = np.unravel_index(np.abs(off).argmax(), off.shape)
        print(f"  {name[0].upper()}: diagonal {np.diag(W).min():.2f}-{np.diag(W).max():.2f}, largest cross-layer read "
              f"action layer {d} <- VLM layer {s} ({W[d, s]:+.2f}), weight on later VLM layers "
              f"{np.abs(np.triu(off, 1)).sum():.2f} vs earlier {np.abs(np.tril(off, -1)).sum():.2f}")


# %% [markdown]
# ## Exercise 1: fine-tune a trained policy with the mixer
#
# PiBehavior adds the mixer to a pretrained model. Start both runs from the chapter 10 checkpoint (20,000 steps) and
# fine-tune 3,000 more steps at a lower learning rate, with and without the mixer.

# %%
ckpt = torch.load(REPO_ROOT / "data/minivla/checkpoints/minivla_ch10.pt", map_location="cpu")
cfg = MiniVLAConfig(**ckpt["config"])
train = ChunkSampler(data, train_eps, cfg.horizon, tokenizer)
val = ChunkSampler(data, val_eps, cfg.horizon, tokenizer, stats=train.stats)
start = MiniVLA(cfg).to(device).eval()
start.load_state_dict(ckpt["model"])
print(f"checkpoint before fine-tuning: held-out error {held_out_error(start, val):.3f}")
for cls in (MiniVLA, MiniVLAKVMix):
    model = cls(cfg)
    model.load_state_dict(ckpt["model"], strict=False)            # the mixer, if any, keeps its identity init
    model, _ = train_short(model, train, steps=3000, seed=0, device=device, lr=3e-4, warmup=100)
    print(f"{cls.__name__:12s} fine-tuned: held-out error {held_out_error(model, val):.3f}")
    if cls is MiniVLAKVMix:
        describe(model)

# %% [markdown]
# Fine-tuning a converged policy leaves the mixer where it started: every coefficient moves by about 0.01 and the error
# is the same with and without it. Each action layer already reads features it was trained with, and a few thousand
# steps at a fine-tuning learning rate give the gradient on the off-diagonal entries no reason to grow.

# %% [markdown]
# ## Exercise 2: a deeper MiniVLA
#
# With eight layers, the VLM layers have more room to specialise and the gap between an early action layer and the
# deepest features grows. Train both versions from scratch.

# %%
cfg8 = MiniVLAConfig(vocab=len(tokenizer), n_layers=8)
for cls in (MiniVLA, MiniVLAKVMix):
    torch.manual_seed(0)
    model, _ = train_short(cls(cfg8), train, steps=3000, seed=0, device=device)
    print(f"{cls.__name__:12s} 8 layers: held-out error {held_out_error(model, val):.3f}")
    if cls is MiniVLAKVMix:
        describe(model)

# %% [markdown]
# With eight layers the mixer moves further from the identity, and in the same place as before: the first action layer
# reads keys from a deep VLM layer, and the keys' cross-layer weight leans toward later VLM layers, as in the released
# BEHAVIOR checkpoint. The held-out error is still unchanged. At MiniVLA's scale the mixer is learned and harmless, not
# useful; whether it pays at 18 layers of a pretrained 3B model is the ablation chapter 33 discusses.

