# %% [markdown]
# # Chapter 09: exercise solutions (MiniVLA)
#
# Solutions for the two MiniVLA exercises of chapter 09: what the prefix cache saves, and knowledge insulation. The
# model is `minivla.ch09.MiniVLA`, built in the chapter. Random inputs are used, so no data is needed.

# %%
import time

import torch

from minivla.ch09 import AdaRMSNorm, InstructionTokenizer, MiniVLA, MiniVLAConfig

torch.manual_seed(0)
tokenizer = InstructionTokenizer(["put the bowl on the plate"])
cfg = MiniVLAConfig(vocab=len(tokenizer))
model = MiniVLA(cfg)
with torch.no_grad():                         # open the zero-initialised gates, as training would
    for m in model.modules():
        if isinstance(m, AdaRMSNorm):
            m.modulation.weight.normal_(0, 0.1)

B = 32
images = torch.randint(0, 256, (B, 2, 64, 64, 3), dtype=torch.uint8)
ids, mask = tokenizer.encode(["put the bowl on the plate"] * B)
state = torch.randn(B, 8)
prefix, pmask = model.embed_prefix(images, ids, mask, state)
noisy, t = torch.randn(B, cfg.horizon, cfg.action_dim), torch.rand(B)

# %% [markdown]
# ## What the cache saves
#
# Time the prefix pass, one expert step against the cache, and one joint pass, each averaged over several repeats.

# %%
def timed(fn, repeats=10):
    fn()
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    return (time.perf_counter() - start) / repeats


with torch.no_grad():
    prefix_d, pmask_d = prefix.detach(), pmask
    cache = model.prefix_cache(prefix_d, pmask_d)
    t_prefix = timed(lambda: model.prefix_cache(prefix_d, pmask_d))
    t_step = timed(lambda: model.velocity(cache, pmask_d, noisy, t))
    t_joint = timed(lambda: model(prefix_d, pmask_d, noisy, t))
steps = 10
print(f"prefix {1e3 * t_prefix:.1f} ms, expert step {1e3 * t_step:.1f} ms, joint pass {1e3 * t_joint:.1f} ms")
print(f"{steps} steps: {steps * t_joint / (t_prefix + steps * t_step):.1f}x faster with the cache")

# %% [markdown]
# Now the FLOP estimate of the chapter's budget cell, applied to MiniVLA: 2 FLOPs per weight per token, ignoring the
# attention scores.

# %%
vlm = sum(p.numel() for b in model.blocks for p in b.vlm.parameters())
expert = sum(p.numel() for b in model.blocks for p in b.act.parameters())
P, H = prefix.shape[1], cfg.horizon
prefix_flops, step_flops = 2 * vlm * P, 2 * expert * H
estimate = steps * (prefix_flops + step_flops) / (prefix_flops + steps * step_flops)
print(f"VLM {vlm:,} weights x {P} tokens, expert {expert:,} weights x {H} tokens -> estimated speed-up {estimate:.1f}x")

# %% [markdown]
# The measured speed-up is somewhat below the estimate. The estimate counts only weight multiplications, so it makes
# an expert step look cheaper than it is: the measurement also pays for the attention scores (the expert's 16
# queries against all 161 keys at every step), the normalisations, the time embedding and Python overhead per layer,
# which weigh more in a model this small. The
# conclusion is the same as for PiBehavior: the prefix dominates, so computing it once per decision is what makes many
# denoising steps affordable.
#
# ## Knowledge insulation
#
# PiBehavior's `stop_gradient` on the prefix cache becomes `.detach()` here. A loss on the velocity then sends no
# gradient into the VLM stream (or the patch, word and state embeddings), while the velocity still depends on the
# image through the cached keys and values.

# %%
def vlm_grad_norm(insulate):
    model.zero_grad(set_to_none=True)
    prefix, pmask = model.embed_prefix(images, ids, mask, state)
    cache = model.prefix_cache(prefix, pmask)
    if insulate:
        cache = [(k.detach(), v.detach()) for k, v in cache]
    loss = model.velocity(cache, pmask, noisy, t).square().mean()
    loss.backward()
    vlm = [p.grad for b in model.blocks for p in b.vlm.parameters()] + [p.grad for p in model.patches.parameters()]
    expert = [p.grad for b in model.blocks for p in b.act.parameters()]
    norm = lambda gs: sum(0.0 if g is None else g.norm().item() ** 2 for g in gs) ** 0.5  # noqa: E731
    return norm(vlm), norm(expert)


for insulate in (False, True):
    v, e = vlm_grad_norm(insulate)
    print(f"stop-gradient {'on ' if insulate else 'off'}: VLM-stream gradient norm {v:.3e}, expert gradient norm {e:.3e}")

with torch.no_grad():
    changed = images.clone()
    changed[:, 0, :8, :8] = 255 - changed[:, 0, :8, :8]
    p2, m2 = model.embed_prefix(changed, ids, mask, state)
    c1 = [(k.detach(), v.detach()) for k, v in model.prefix_cache(prefix, pmask)]
    c2 = [(k.detach(), v.detach()) for k, v in model.prefix_cache(p2, m2)]
    change = (model.velocity(c2, m2, noisy, t) - model.velocity(c1, pmask, noisy, t)).abs().max().item()
print(f"with the stop-gradient, the velocity still moves when the image changes: {change:.2e}")

# %% [markdown]
# With the stop-gradient on, the VLM stream's gradient is exactly zero and the expert's is unchanged: the action loss
# can no longer reshape what the VLM computes, but the expert still reads it. As the chapter quotes Driess et al., this
# only makes sense if something else trains the backbone to represent actions; for MiniVLA, which has no pretrained
# backbone, insulating it would leave the VLM stream untrained, so the training chapters keep the gradient on.
