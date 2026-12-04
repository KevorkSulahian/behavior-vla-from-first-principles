"""Chapter 09 as one script: build MiniVLA, run it on a LIBERO-Goal batch, and measure what the prefix cache saves.

MiniVLA (minivla.ch09) is the chapter's model: a patch encoder for two 64 x 64 cameras, a word-level instruction
tokenizer, one state token, and four two-stream layers in which the VLM tokens (width 128) and the action-expert
tokens (width 64) keep separate weights and share one attention. The script prints the parameter split, checks that
the cached expert pass equals the joint pass, and times a 10-step denoising loop with and without the cache.

  python3 code/ch09/inspect_minivla.py               # uses data/minivla/libero_goal_64 if present, else random inputs
  python3 code/ch09/inspect_minivla.py --batch 64 --steps 10
"""
import argparse
import time

import numpy as np
import torch

from minivla.ch09 import (
    AdaRMSNorm,
    InstructionTokenizer,
    MiniVLA,
    MiniVLAConfig,
    default_data_root,
    load_libero_goal,
)


def batch_inputs(n, cfg, tokenizer, data=None, seed=0):
    """A batch of prefix inputs: real LIBERO-Goal frames if data is given, else random images and instructions."""
    rng = np.random.default_rng(seed)
    if data is not None:
        idx = np.sort(rng.choice(len(data["action"]), n, replace=False))
        images = torch.from_numpy(np.stack([data["agent"][idx], data["wrist"][idx]], axis=1))
        texts = [data["meta"]["instructions"][k] for k in data["task"][idx]]
        state = torch.from_numpy(np.array(data["state"][idx]))
    else:
        images = torch.from_numpy(rng.integers(0, 256, (n, 2, cfg.image_size, cfg.image_size, 3), dtype=np.uint8))
        texts = ["put the bowl on the plate"] * n
        state = torch.randn(n, cfg.state_dim)
    ids, mask = tokenizer.encode(texts)
    return images, ids, mask, state


def timed(fn, repeats=5):
    fn()                                                       # warm-up
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    return (time.perf_counter() - start) / repeats


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--steps", type=int, default=10, help="denoising steps per decision")
    a = ap.parse_args()
    torch.manual_seed(0)
    data = load_libero_goal() if default_data_root().exists() else None
    instructions = data["meta"]["instructions"] if data else ["put the bowl on the plate"]
    tokenizer = InstructionTokenizer(instructions)
    cfg = MiniVLAConfig(vocab=len(tokenizer))
    model = MiniVLA(cfg).eval()
    with torch.no_grad():                                      # open the zero-initialised gates, as training would
        for m in model.modules():
            if isinstance(m, AdaRMSNorm):
                m.modulation.weight.normal_(0, 0.1)
    blocks = model.blocks
    print(f"MiniVLA: {sum(p.numel() for p in model.parameters()):,} parameters "
          f"(VLM stream {sum(p.numel() for b in blocks for p in b.vlm.parameters()):,}, "
          f"expert stream {sum(p.numel() for b in blocks for p in b.act.parameters()):,})")
    print("inputs:", "LIBERO-Goal frames" if data else "random (no data/minivla cache found)")

    images, ids, mask, state = batch_inputs(a.batch, cfg, tokenizer, data)
    with torch.no_grad():
        prefix, pmask = model.embed_prefix(images, ids, mask, state)
        noisy = torch.randn(a.batch, cfg.horizon, cfg.action_dim)
        t = torch.rand(a.batch)
        cache = model.prefix_cache(prefix, pmask)
        diff = (model.velocity(cache, pmask, noisy, t) - model(prefix, pmask, noisy, t)).abs().max().item()
        print(f"prefix {prefix.shape[1]} tokens; cached vs joint velocity, largest difference {diff:.1e}")
        t_prefix = timed(lambda: model.prefix_cache(prefix, pmask))
        t_step = timed(lambda: model.velocity(cache, pmask, noisy, t))
        t_joint = timed(lambda: model(prefix, pmask, noisy, t))
    cached, uncached = t_prefix + a.steps * t_step, a.steps * t_joint
    print(f"prefix pass {1e3 * t_prefix:.1f} ms, expert step {1e3 * t_step:.1f} ms, joint pass {1e3 * t_joint:.1f} ms")
    print(f"{a.steps} denoising steps: {1e3 * cached:.0f} ms with the cache, {1e3 * uncached:.0f} ms without "
          f"({uncached / cached:.1f}x)")


if __name__ == "__main__":
    main()
