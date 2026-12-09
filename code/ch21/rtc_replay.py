"""Chapter 21 as one script: chunk handovers of MiniVLA on held-out LIBERO-Goal episodes, with and without RTC.

Replays every held-out episode open loop: the policy (chapter 10 checkpoint) is called on the demonstration's frames
every `execute` frames, executes the first `execute` actions of its 16-step chunk, and the next call starts from fresh
noise. Three samplers: independent chunks, RTC guidance toward the previous chunk's unexecuted actions with delay 0,
and with delay 2. Records, in normalised action units: the jump at each handover (the new chunk's first action
against the action the previous chunk had planned there), the step-to-step change of the executed sequence at
handovers and inside chunks, and the error of the executed actions against the demonstration. Writes
artifacts/minivla/ch21_rtc.json, which the chapter reads.

  python3 code/ch21/rtc_replay.py        # a few minutes on a laptop GPU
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
from minivla.ch21 import rtc_weights, sample_actions_rtc

ROOT = Path(__file__).resolve().parents[2]


def replay(model, sampler, episodes, execute, mode, delay, device, steps=10, seed=0, max_guidance=5.0):
    """Executed action sequences [len, A] per episode (normalised units), the handover jumps and the per-call chunks."""
    ep = np.asarray(sampler.data["episode"])
    rows = [np.flatnonzero(ep == e) for e in episodes]
    H, A = model.cfg.horizon, model.cfg.action_dim
    executed = [np.zeros((len(r), A), dtype=np.float32) for r in rows]
    previous = [None] * len(rows)
    jumps = []
    weights = rtc_weights(H, execute, delay)
    gen = torch.Generator().manual_seed(seed)
    for start in range(0, max(len(r) for r in rows), execute):
        live = [i for i, r in enumerate(rows) if start < len(r)]
        idx = np.array([rows[i][start] for i in live])
        b = sampler.batch(idx, device)
        with torch.no_grad():
            prefix, pmask = model.embed_prefix(b["images"], b["text_ids"], b["text_mask"], b["state"])
        noise = torch.randn((len(live), H, A), generator=gen).to(device)
        have_previous = all(previous[i] is not None for i in live)
        if mode == "independent" or not have_previous:
            with torch.no_grad():
                chunk = sample_actions(model, prefix, pmask, steps, noise=noise)
        else:
            target = torch.zeros((len(live), H, A), device=device)
            for j, i in enumerate(live):
                target[j, : H - execute] = torch.as_tensor(previous[i][execute:], device=device)
            chunk = sample_actions_rtc(model, prefix, pmask, target, weights, steps, noise=noise,
                                       max_guidance=max_guidance)
        chunk = chunk.float().cpu().numpy()
        for j, i in enumerate(live):
            if previous[i] is not None:
                jumps.append(float(np.square(chunk[j, 0] - previous[i][execute]).mean()))
            n = min(execute, len(rows[i]) - start)
            executed[i][start:start + n] = chunk[j, :n]
            previous[i] = chunk[j]
    return executed, jumps


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint", default=str(ROOT / "data/minivla/checkpoints/minivla_ch10.pt"))
    ap.add_argument("--execute", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=str(ROOT / "artifacts/minivla/ch21_rtc.json"))
    a = ap.parse_args()
    if not default_data_root().exists():
        raise SystemExit("LIBERO-Goal cache not found: run python3 code/data/prepare_libero_goal.py first")
    data = load_libero_goal()
    data = {k: (v if k == "meta" else np.asarray(v)) for k, v in data.items()}
    tokenizer = InstructionTokenizer(data["meta"]["instructions"])
    ckpt = torch.load(a.checkpoint, map_location=a.device)
    cfg = MiniVLAConfig(**ckpt["config"])
    model = MiniVLA(cfg).to(a.device).eval()
    model.load_state_dict(ckpt["model"])
    train_eps, val_eps = split_episodes(episode_tasks(data))
    train = ChunkSampler(data, train_eps, cfg.horizon, tokenizer)
    val = ChunkSampler(data, val_eps, cfg.horizon, tokenizer, stats=train.stats)
    demo = [val.normalise(data["action"][data["episode"] == e]).astype(np.float32) for e in val_eps]

    def step_changes(seq, execute):
        """Mean squared step-to-step change at handovers and inside chunks."""
        d = np.square(np.diff(seq, axis=0)).mean(1)          # change from step k to k + 1
        at = np.zeros(len(d), dtype=bool)
        at[execute - 1::execute] = True                       # k + 1 is the first action of a new chunk
        return d[at], d[~at]

    demo_changes = np.concatenate([np.square(np.diff(x, axis=0)).mean(1) for x in demo])
    out = {"execute": a.execute, "horizon": cfg.horizon, "episodes": int(len(val_eps)),
           "demo_step_change": float(demo_changes.mean()), "modes": {}}
    for name, mode, delay in (("independent chunks", "independent", 0), ("RTC, delay 0", "rtc", 0),
                              ("RTC, delay 2", "rtc", 2)):
        start = time.time()
        executed, jumps = replay(model, val, val_eps, a.execute, mode, delay, a.device)
        at, inside = zip(*(step_changes(x, a.execute) for x in executed), strict=True)
        error = np.concatenate([np.square(x - d).mean(1) for x, d in zip(executed, demo, strict=True)])
        out["modes"][name] = {"handover_jump": float(np.mean(jumps)), "jumps": np.round(jumps, 4).tolist(),
                              "step_change_at_handover": float(np.concatenate(at).mean()),
                              "step_change_inside": float(np.concatenate(inside).mean()),
                              "error_vs_demo": float(error.mean()),
                              "example": {"episode": int(val_eps[0]), "executed": executed[0][:, :3].round(4).tolist(),
                                          "demo": demo[0][:, :3].round(4).tolist()}}
        m = out["modes"][name]
        print(f"{name:20s}: handover jump {m['handover_jump']:.3f}, step change at handover "
              f"{m['step_change_at_handover']:.3f} vs inside {m['step_change_inside']:.3f}, error vs demo "
              f"{m['error_vs_demo']:.3f}, {time.time() - start:.0f} s")
    print(f"demonstrations' own step change: {out['demo_step_change']:.3f}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, separators=(",", ":")))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
