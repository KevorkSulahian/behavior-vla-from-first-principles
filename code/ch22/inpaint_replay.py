"""Chapter 22 as one script: PiBehavior's correlation-aware inpainting on MiniVLA, held-out LIBERO-Goal episodes.

Trains MiniVLA for 3,000 steps with chapter 17's beta = 0.5 correlated noise (the noise PiBehavior's inpainting
assumes; saved to data/minivla/checkpoints/minivla_ch22_corr.pt), then replays every held-out episode open loop as in
chapter 21: the policy is called every 8 frames and executes 8 actions; each new chunk's first 4 steps are pinned to
the 4 actions the previous chunk planned for them. Four samplers: independent chunks, replacement only, replacement
plus propagation through the noise correlation (PiBehavior), and chapter 21's RTC. Records the seam between the last
pinned and the first free step, the step change at handovers and inside chunks, the pinned steps' distance from their
targets, and the executed actions' error against the demonstration. Writes artifacts/minivla/ch22_inpaint.json.

  python3 code/ch22/inpaint_replay.py        # about 5 minutes on a laptop GPU
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from minivla.ch09 import (
    InstructionTokenizer,
    MiniVLA,
    MiniVLAConfig,
    default_data_root,
    load_libero_goal,
)
from minivla.ch10 import ChunkSampler, episode_tasks, sample_actions, split_episodes
from minivla.ch17 import CorrelatedNoise, action_correlation, train_short
from minivla.ch21 import rtc_weights, sample_actions_rtc
from minivla.ch22 import inpainting_matrix, sample_actions_inpaint

ROOT = Path(__file__).resolve().parents[2]
EXECUTE, KEEP, BETA = 8, 4, 0.5


def replay(model, sampler, episodes, noise_fn, mode, M, device, release=0.3, steps=10, seed=0):
    """Executed sequences per episode, and per handover: the seam inside the new chunk (step KEEP-1 -> KEEP) and the
    pinned steps' mean squared distance from their targets."""
    ep = np.asarray(sampler.data["episode"])
    rows = [np.flatnonzero(ep == e) for e in episodes]
    H, A = model.cfg.horizon, model.cfg.action_dim
    executed = [np.zeros((len(r), A), dtype=np.float32) for r in rows]
    previous = [None] * len(rows)
    seams, pinned = [], []
    gen = torch.Generator().manual_seed(seed)
    for start in range(0, max(len(r) for r in rows), EXECUTE):
        live = [i for i, r in enumerate(rows) if start < len(r)]
        b = sampler.batch(np.array([rows[i][start] for i in live]), device)
        with torch.no_grad():
            prefix, pmask = model.embed_prefix(b["images"], b["text_ids"], b["text_mask"], b["state"])
        noise = noise_fn(torch.randn((len(live), H, A), generator=gen)).to(device)
        first = any(previous[i] is None for i in live)
        if mode == "independent" or first:
            with torch.no_grad():
                chunk = sample_actions(model, prefix, pmask, steps, noise=noise)
        else:
            known = torch.as_tensor(np.stack([previous[i][EXECUTE:EXECUTE + KEEP] for i in live]), device=device)
            if mode == "rtc":
                target = torch.zeros((len(live), H, A), device=device)
                target[:, : H - EXECUTE] = torch.as_tensor(np.stack([previous[i][EXECUTE:] for i in live]),
                                                           device=device)
                chunk = sample_actions_rtc(model, prefix, pmask, target, rtc_weights(H, EXECUTE, 0), steps,
                                           noise=noise)
            else:
                chunk = sample_actions_inpaint(model, prefix, pmask, known, noise,
                                               M=M if mode == "propagate" else None, steps=steps, release=release)
            pinned.extend(((chunk[:, :KEEP] - known).square().mean((1, 2))).float().cpu().tolist())
        chunk = chunk.float().cpu().numpy()
        for j, i in enumerate(live):
            if previous[i] is not None:
                seams.append(float(np.square(chunk[j, KEEP] - chunk[j, KEEP - 1]).mean()))
            n = min(EXECUTE, len(rows[i]) - start)
            executed[i][start:start + n] = chunk[j, :n]
            previous[i] = chunk[j]
    return executed, seams, pinned


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=str(ROOT / "artifacts/minivla/ch22_inpaint.json"))
    ap.add_argument("--checkpoint", default=str(ROOT / "data/minivla/checkpoints/minivla_ch22_corr.pt"))
    a = ap.parse_args()
    if not default_data_root().exists():
        raise SystemExit("LIBERO-Goal cache not found: run python3 code/data/prepare_libero_goal.py first")
    data = load_libero_goal()
    data = {k: (v if k == "meta" else np.asarray(v)) for k, v in data.items()}
    tokenizer = InstructionTokenizer(data["meta"]["instructions"])
    cfg = MiniVLAConfig(vocab=len(tokenizer))
    train_eps, val_eps = split_episodes(episode_tasks(data))
    train = ChunkSampler(data, train_eps, cfg.horizon, tokenizer)
    val = ChunkSampler(data, val_eps, cfg.horizon, tokenizer, stats=train.stats)
    corr = action_correlation(train)
    noise = CorrelatedNoise(corr, cfg.horizon, cfg.action_dim, BETA)
    noise_cov = BETA * corr + (1 - BETA) * np.eye(len(corr))
    M = inpainting_matrix(noise_cov, KEEP, cfg.action_dim)

    if Path(a.checkpoint).exists():
        model = MiniVLA(cfg).to(a.device)
        model.load_state_dict(torch.load(a.checkpoint, map_location=a.device)["model"])
        model.eval()
        print("loaded", a.checkpoint)
    else:
        torch.manual_seed(0)
        model, _ = train_short(MiniVLA(cfg), train, steps=a.steps, seed=0, device=a.device, noise=noise)
        Path(a.checkpoint).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "config": cfg.__dict__, "beta": BETA, "steps": a.steps}, a.checkpoint)
        print("trained and saved", a.checkpoint)

    demo = [val.normalise(data["action"][data["episode"] == e]).astype(np.float32) for e in val_eps]
    out = {"execute": EXECUTE, "keep": KEEP, "beta": BETA, "train_steps": a.steps, "episodes": int(len(val_eps)),
           "demo_step_change": float(np.concatenate([np.square(np.diff(x, axis=0)).mean(1) for x in demo]).mean()),
           "propagation_step3": M[:, KEEP * cfg.action_dim - cfg.action_dim:KEEP * cfg.action_dim].reshape(
               cfg.horizon - KEEP, cfg.action_dim, cfg.action_dim).diagonal(axis1=1, axis2=2).round(4).tolist(),
           "modes": {}}
    for name, mode in (("independent chunks", "independent"), ("replace", "replace"),
                       ("replace + propagate (PiBehavior)", "propagate"), ("RTC", "rtc")):
        start = time.time()
        executed, seams, pinned = replay(model, val, val_eps, noise, mode, M, a.device)
        changes = [np.square(np.diff(x, axis=0)).mean(1) for x in executed]
        at = np.concatenate([c[EXECUTE - 1::EXECUTE] for c in changes])
        inside = np.concatenate([np.delete(c, np.arange(EXECUTE - 1, len(c), EXECUTE)) for c in changes])
        error = np.concatenate([np.square(x - d).mean(1) for x, d in zip(executed, demo, strict=True)])
        out["modes"][name] = {"seam": float(np.mean(seams)), "step_change_at_handover": float(at.mean()),
                              "step_change_inside": float(inside.mean()),
                              "pinned_distance": float(np.mean(pinned)) if pinned else None,
                              "error_vs_demo": float(error.mean())}
        m = out["modes"][name]
        print(f"{name:34s}: seam {m['seam']:.3f}, handover {m['step_change_at_handover']:.3f}, inside "
              f"{m['step_change_inside']:.3f}, pinned distance {m['pinned_distance']}, error {m['error_vs_demo']:.3f}, "
              f"{time.time() - start:.0f} s")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, separators=(",", ":")))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
