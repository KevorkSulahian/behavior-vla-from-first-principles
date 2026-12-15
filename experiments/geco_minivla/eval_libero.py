"""Evaluate MiniVLA-GeCO (white vs correlated) in closed-loop LIBERO for H1 (OOD) and H2 (Residual-Modulated Control).

Run in the LeRobot env:
  MUJOCO_GL=egl LIBERO_CONFIG_PATH=envs/lerobot/libero_config PYTHONPATH=src:. \
      envs/lerobot/.venv/bin/python experiments/geco_minivla/eval_libero.py \
      --checkpoint data/minivla/checkpoints/geco_white_s0.pt --episodes 5
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from behavior_course.metrics import geco as G
from experiments.geco_minivla.core import GeCOExecutor
from minivla.ch09 import InstructionTokenizer, MiniVLA, MiniVLAConfig
from minivla.ch17 import CorrelatedNoise

ROOT = Path(__file__).resolve().parents[2]
MAX_STEPS = 300


def small(image: np.ndarray) -> np.ndarray:
    return np.asarray(Image.fromarray(image).resize((64, 64), Image.Resampling.BOX))


def perturb_images(images: np.ndarray, rng: np.random.Generator, kind: str) -> np.ndarray:
    if kind == "none":
        return images
    out = images.astype(np.float32)
    if kind == "cam_noise":
        out = np.clip(out + rng.normal(0.0, 18.0, size=out.shape), 0, 255)
    elif kind == "brightness":
        out = np.clip(out * 0.65, 0, 255)
    return out.astype(np.uint8)


def run_episode(env_cls, suite, suite_name: str, task: int, episode: int, executor: GeCOExecutor, perturb: str = "none"):
    from lerobot.sim.integrations import libero as L

    env = env_cls(suite, task, suite_name, obs_type="pixels_agent_pos", episode_index=episode)
    obs, _ = env.reset(seed=episode)
    executor.reset(task, episode)
    rng = np.random.default_rng(10_000 + task * 100 + episode)
    success, steps = False, 0
    for steps in range(1, MAX_STEPS + 1):
        o = L.canonical_observation(obs)
        images = np.stack([small(o["observation.images.image"]), small(o["observation.images.image2"])])
        images = perturb_images(images, rng, perturb)
        action = executor.act(images, o["observation.state"])
        if perturb == "action_push" and steps in (35, 70):
            action = np.clip(action + rng.uniform(-0.35, 0.35, size=action.shape), -1.0, 1.0)
        obs, _, terminated, _, info = env.step(action)
        if info.get("is_success"):
            success = True
            break
        if terminated:
            break
    env.close()
    gc.collect()
    return {
        "task": task,
        "episode": episode,
        "success": bool(success),
        "steps": steps,
        "calls": executor.calls,
        "retries": executor.retries,
        "slow_calls": executor.slow_calls,
        "replan_calls": executor.replan_calls,
        "lift_calls": executor.lift_calls,
        "residuals": [round(r, 4) for r in executor.residuals],
        "steps_per_call": executor.steps_per_call,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--episode-start", type=int, default=0, help="first LIBERO starting scene (0-49) per task")
    ap.add_argument("--tasks", type=int, nargs="+", default=list(range(10)))
    ap.add_argument(
        "--modes",
        nargs="+",
        default=["baseline", "compress_125", "adaptive_speed", "adaptive_replan", "ood_spatial"],
    )
    ap.add_argument("--perturb", default="none", choices=["none", "cam_noise", "brightness", "action_push"])
    ap.add_argument("--r-quantile", type=float, default=0.75, help="ID baseline residual quantile used for adaptive H2")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from lerobot.sim.integrations import libero as L

    ckpt = torch.load(a.checkpoint, map_location=a.device)
    cfg = MiniVLAConfig(**ckpt["config"])
    model = MiniVLA(cfg).to(a.device).eval()
    model.load_state_dict(ckpt["model"])
    stats = {k: np.asarray(v, dtype=np.float32) for k, v in ckpt["action_stats"].items()}
    tokenizer = InstructionTokenizer(ckpt["instructions"])
    text_ids, text_mask = tokenizer.encode(ckpt["instructions"])
    beta = float(ckpt.get("beta", 0.0))
    corr = ckpt.get("action_correlation")
    noise_fn = CorrelatedNoise(np.asarray(corr), cfg.horizon, cfg.action_dim, beta=beta) if (beta > 0 and corr) else None

    goal_suite = L._get_suite("libero_goal")
    spatial_suite = L._get_suite("libero_spatial")

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result = json.loads(out_path.read_text()) if out_path.exists() else {"modes": {}}
    result.update(
        checkpoint=Path(a.checkpoint).name,
        beta=beta,
        episodes_per_task=a.episodes,
        episode_start=a.episode_start,
        perturb=a.perturb,
    )

    # Calibration thresholds from baseline ID residuals (computed after baseline runs)
    r_thr = result.get("r_threshold")
    r_thr_hi = result.get("r_threshold_q98")
    if r_thr_hi is None and "baseline" in result["modes"]:
        base_res = [r for e in result["modes"]["baseline"]["episodes"] for r in e["residuals"]]
        r_thr_hi = float(np.quantile(base_res, 0.98))
        result["r_threshold_q98"] = round(r_thr_hi, 4)

    for mode in a.modes:
        t0 = time.time()
        if mode == "ood_spatial":
            # Evaluate on OOD LIBERO-Spatial (uses task 0 instruction token for prompt)
            ex = GeCOExecutor(model, stats, text_ids, text_mask, noise_fn=noise_fn, device=a.device)
            eps = [
                run_episode(L.LiberoEnv, spatial_suite, "libero_spatial", t, ep, ex, perturb="none")
                for t in a.tasks
                for ep in range(a.episode_start, a.episode_start + a.episodes)
            ]
            # Note: map spatial task index to 0..len(instructions)-1 safely (both have 10 tasks)
            result["modes"][mode] = {"episodes": eps, "seconds": round(time.time() - t0, 1)}
            print(f"[{mode}] {len(eps)} OOD episodes in {time.time() - t0:.0f}s", flush=True)
        else:
            kw = dict(noise_fn=noise_fn, device=a.device)
            if mode == "compress_125":
                kw["speedup"] = 1.25
            elif mode == "adaptive_speed":
                kw.update(speedup=1.25, adaptive_speed=True, r_threshold=r_thr)
            elif mode == "adaptive_replan":
                kw.update(speedup=1.0, adaptive_speed=False, adaptive_replan=True, replan_starts=4, r_threshold=r_thr)
            elif mode == "replan_hi":
                kw.update(speedup=1.0, adaptive_speed=False, adaptive_replan=True, replan_starts=4, r_threshold=r_thr_hi)
            elif mode == "recover_lift":
                kw.update(speedup=1.0, recover_lift=True, lift_ticks=4, lift_cooldown=3, r_threshold=r_thr_hi)
            elif mode == "retry_rule":
                kw["closed_below"] = 0.0025
            ex = GeCOExecutor(model, stats, text_ids, text_mask, **kw)
            eps = []
            for t in a.tasks:
                for ep in range(a.episode_start, a.episode_start + a.episodes):
                    r = run_episode(L.LiberoEnv, goal_suite, "libero_goal", t, ep, ex, perturb=a.perturb)
                    eps.append(r)
            ok = sum(e["success"] for e in eps)
            mean_steps = float(np.mean([e["steps"] for e in eps]))
            all_res = [r for e in eps for r in e["residuals"]]
            if mode == "baseline":
                r_thr = float(np.quantile(all_res, a.r_quantile))
                result["r_threshold"] = round(r_thr, 4)
            # Within-suite failure detection AUROC
            ok_r = [r for e in eps if e["success"] for r in e["residuals"]]
            fail_r = [r for e in eps if not e["success"] for r in e["residuals"]]
            fail_auroc = float(G.auroc(np.array(ok_r), np.array(fail_r))) if (ok_r and fail_r) else None
            result["modes"][mode] = {
                "success": ok,
                "total": len(eps),
                "mean_steps": round(mean_steps, 1),
                "fail_call_auroc": round(fail_auroc, 3) if fail_auroc is not None else None,
                "seconds": round(time.time() - t0, 1),
                "episodes": eps,
            }
            print(
                f"[{mode:16s}] {ok:2d}/{len(eps)} ({ok/len(eps):.0%}), steps={mean_steps:.1f}, "
                f"fail_auroc={fail_auroc}, r_thr={r_thr} ({time.time() - t0:.0f}s)",
                flush=True,
            )

        # Compute ID vs OOD AUROC if both baseline and ood_spatial exist
        if "baseline" in result["modes"] and "ood_spatial" in result["modes"]:
            id_calls = np.array([r for e in result["modes"]["baseline"]["episodes"] for r in e["residuals"]])
            ood_calls = np.array([r for e in result["modes"]["ood_spatial"]["episodes"] for r in e["residuals"]])
            result["ood_call_auroc"] = round(float(G.auroc(id_calls, ood_calls)), 4)
            print(f"==> ID (Goal) vs OOD (Spatial) call AUROC: {result['ood_call_auroc']:.4f}", flush=True)

        out_path.write_text(json.dumps(result, separators=(",", ":")))
    print("Wrote", out_path, flush=True)


if __name__ == "__main__":
    main()
