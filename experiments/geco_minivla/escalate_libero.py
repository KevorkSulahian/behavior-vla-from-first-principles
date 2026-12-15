"""GeCO-Routed Fast->Strong VLA Escalation: 1.5M MiniVLA-GeCO -> 450M SmolVLA (G2n) on LIBERO-Goal.

Runs 1.5M MiniVLA-GeCO by default and monitors its per-call residual norm. The instant the residual
(or 3-call moving average) exceeds a calibrated ID threshold, control hands off to 450M SmolVLA (G2n)
for the remainder of the episode. Records annotated MP4 rollout videos highlighting the exact handoff step.

Usage:
  MUJOCO_GL=egl LIBERO_CONFIG_PATH=envs/lerobot/libero_config PYTHONPATH=src:. \
      envs/lerobot/.venv/bin/python experiments/geco_minivla/escalate_libero.py --tasks 2 --episodes 1
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from experiments.geco_minivla.core import GeCOExecutor
from minivla.ch09 import InstructionTokenizer, MiniVLA, MiniVLAConfig
from minivla.ch17 import CorrelatedNoise

ROOT = Path(__file__).resolve().parents[2]
MAX_STEPS = 300


def small(image: np.ndarray) -> np.ndarray:
    return np.asarray(Image.fromarray(image).resize((64, 64), Image.Resampling.BOX))


def annotate_frame(img_hwc: np.ndarray, text: str, escalated: bool) -> np.ndarray:
    """Burn a crisp status banner onto the top of a 256x256 uint8 RGB frame."""
    h, w, _ = img_hwc.shape
    bar_h = 26
    canvas = Image.new("RGB", (w, h + bar_h), (217, 79, 0) if escalated else (30, 86, 160))
    canvas.paste(Image.fromarray(img_hwc), (0, bar_h))
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 6), text, fill=(255, 255, 255))
    return np.asarray(canvas)


def save_mp4(frames: list[np.ndarray], out_path: Path, fps: int = 20) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w, _ = frames[0].shape
    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", str(fps),
        "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for fr in frames:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    proc.wait()


def smol_act(pol, pre, post, obs_canon: dict, task_text: str) -> np.ndarray:
    """Convert canonical LIBERO observation to SmolVLA G2n input and return one 7-dim action."""
    def to_chw(img):
        return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div(255.0)[None]

    batch = {
        "observation.images.camera1": to_chw(obs_canon["observation.images.image"]),
        "observation.images.camera2": to_chw(obs_canon["observation.images.image2"]),
        "observation.state": torch.from_numpy(np.asarray(obs_canon["observation.state"], dtype=np.float32))[None],
        "task": [task_text],
    }
    batch = pre(batch)
    with torch.no_grad():
        action = pol.select_action(batch)
    action = post(action)
    return action[0].float().cpu().numpy()


def run_escalated_episode(
    env_cls,
    suite,
    task: int,
    episode: int,
    task_text: str,
    fast_exec: GeCOExecutor,
    strong_pol,
    strong_pre,
    strong_post,
    r_threshold: float,
    ma_window: int = 1,
    record_video: bool = False,
    forced_call: int | None = None,
):
    from lerobot.sim.integrations import libero as L

    env = env_cls(suite, task, "libero_goal", obs_type="pixels_agent_pos", episode_index=episode,
                  observation_height=256, observation_width=256)
    obs, _ = env.reset(seed=episode)
    fast_exec.reset(task, episode)
    strong_pol.reset()

    escalated = False
    handoff_step = None
    handoff_call = None
    handoff_res = None
    fast_steps = 0
    strong_steps = 0
    frames = []
    success = False

    for step in range(1, MAX_STEPS + 1):
        o = L.canonical_observation(obs)
        img1, img2 = o["observation.images.image"], o["observation.images.image2"]

        if not escalated:
            images_64 = np.stack([small(img1), small(img2)])
            prev_calls = fast_exec.calls
            action = fast_exec.act(images_64, o["observation.state"])
            # Check right after a new planning call whether residual spiked
            if fast_exec.calls > prev_calls:
                recent = fast_exec.residuals[-ma_window:]
                score = float(np.mean(recent))
                # control arm: hand off at a call fixed in advance (-1 = never), ignoring the residual
                fire = (fast_exec.calls == forced_call) if forced_call is not None else (score > r_threshold)
                if fire:
                    escalated = True
                    handoff_step = step
                    handoff_call = fast_exec.calls
                    handoff_res = round(score, 3)
                    # Immediately let the strong model take over on this exact step!
                    action = smol_act(strong_pol, strong_pre, strong_post, o, task_text)
                    strong_steps += 1
                else:
                    fast_steps += 1
            else:
                fast_steps += 1
        else:
            action = smol_act(strong_pol, strong_pre, strong_post, o, task_text)
            strong_steps += 1

        if record_video:
            cur_res = fast_exec.residuals[-1] if fast_exec.residuals else 0.0
            if escalated:
                banner = f"SmolVLA 450M | step {step:03d} | handoff@{handoff_step} (r={handoff_res})"
            else:
                banner = f"MiniVLA 1.5M | step {step:03d} | res={cur_res:.2f} (thr={r_threshold:.2f})"
            frames.append(annotate_frame(img1, banner, escalated))

        obs, _, terminated, _, info = env.step(np.clip(action, -1.0, 1.0))
        if info.get("is_success"):
            success = True
            if record_video:
                o_end = L.canonical_observation(obs)
                frames.append(annotate_frame(o_end["observation.images.image"], f"SUCCESS @ step {step:03d}", escalated))
            break
        if terminated:
            break

    env.close()
    gc.collect()
    return {
        "task": task,
        "episode": episode,
        "success": bool(success),
        "steps": step,
        "escalated": escalated,
        "handoff_step": handoff_step,
        "handoff_call": handoff_call,
        "handoff_res": handoff_res,
        "fast_steps": fast_steps,
        "strong_steps": strong_steps,
        "fast_residuals": [round(r, 4) for r in fast_exec.residuals],
    }, frames


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fast-ckpt", default=str(ROOT / "data/minivla/checkpoints/geco_corr_s0.pt"))
    ap.add_argument(
        "--strong-ckpt",
        default=str(ROOT / "experiments/results/phase2/G2n_20261204T002253Z/train/checkpoints/010000/pretrained_model"),
    )
    ap.add_argument("--baseline-json", default=str(ROOT / "artifacts/geco_minivla/eval_corr_s0.json"))
    ap.add_argument("--r-threshold", type=float, default=1.15, help="Residual threshold to escalate to SmolVLA")
    ap.add_argument("--ma-window", type=int, default=1, help="Moving-average window (1 = single-call spike)")
    ap.add_argument("--threshold-json", default=None,
                    help="read the threshold from this file's 'r_threshold' (pre-registered calibration)")
    ap.add_argument("--handoff-schedule", default=None,
                    help="control arm: JSON {'<task>_<episode>': planning call or null}; hand off at that call, "
                         "ignoring the residual")
    ap.add_argument("--tasks", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--episode-start", type=int, default=0, help="first LIBERO starting scene (0-49) per task")
    ap.add_argument("--save-videos", action="store_true", help="Save MP4 videos for all escalated episodes")
    ap.add_argument("--out", default=str(ROOT / "artifacts/geco_minivla/escalate_s0.json"))
    a = ap.parse_args()

    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.sim.integrations import libero as L

    # Load 1.5M MiniVLA-GeCO (CPU)
    fckpt = torch.load(a.fast_ckpt, map_location="cpu")
    cfg = MiniVLAConfig(**fckpt["config"])
    fast_model = MiniVLA(cfg).eval()
    fast_model.load_state_dict(fckpt["model"])
    stats = {k: np.asarray(v, dtype=np.float32) for k, v in fckpt["action_stats"].items()}
    tokenizer = InstructionTokenizer(fckpt["instructions"])
    text_ids, text_mask = tokenizer.encode(fckpt["instructions"])
    beta = float(fckpt.get("beta", 0.0))
    corr = fckpt.get("action_correlation")
    noise_fn = CorrelatedNoise(np.asarray(corr), cfg.horizon, cfg.action_dim, beta=beta) if (beta > 0 and corr) else None
    fast_exec = GeCOExecutor(fast_model, stats, text_ids, text_mask, noise_fn=noise_fn, device="cpu")

    # Load 450M SmolVLA G2n (CUDA) with exact GeCO App. E + zero-pad patch
    spec = importlib.util.spec_from_file_location("variants", ROOT / "experiments/lerobot/variants.py")
    V = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(V)
    V.patch_geco(k_max=10, zero_pad=True, schedule="e")
    strong_pol = SmolVLAPolicy.from_pretrained(a.strong_ckpt).to("cuda").eval()
    strong_pol.config.n_action_steps = 10  # match lerobot-eval (config.json defaults to 50)
    strong_pol.reset()
    strong_pre, strong_post = make_pre_post_processors(strong_pol.config, pretrained_path=a.strong_ckpt)

    # Load MiniVLA baseline outcomes so we can spot rescued episodes live
    base_ok = {}
    if Path(a.baseline_json).exists():
        bd = json.loads(Path(a.baseline_json).read_text())
        for e in bd["modes"]["baseline"]["episodes"]:
            base_ok[(e["task"], e["episode"])] = e["success"]

    if a.threshold_json:
        a.r_threshold = float(json.loads(Path(a.threshold_json).read_text())["r_threshold"])
    schedule = json.loads(Path(a.handoff_schedule).read_text()) if a.handoff_schedule else None

    suite = L._get_suite("libero_goal")
    vid_dir = ROOT / "artifacts/geco_minivla/videos" / (Path(a.out).stem if a.episode_start else "")
    results = []
    t0 = time.time()

    for task in a.tasks:
        task_text = suite.get_task(task).language
        for ep in range(a.episode_start, a.episode_start + a.episodes):
            rec, frames = run_escalated_episode(
                L.LiberoEnv, suite, task, ep, task_text,
                fast_exec, strong_pol, strong_pre, strong_post,
                r_threshold=a.r_threshold, ma_window=a.ma_window,
                record_video=a.save_videos,
                forced_call=(schedule.get(f"{task}_{ep}") or -1) if schedule is not None else None,
            )
            was_ok = base_ok.get((task, ep))
            rescued = (was_ok is False) and rec["success"]
            rec["baseline_success"] = was_ok
            rec["rescued"] = rescued
            if a.save_videos and (rec["escalated"] or rescued):
                tag = "RESCUED" if rescued else ("ESC_OK" if rec["success"] else "ESC_FAIL")
                vp = vid_dir / f"{tag}_T{task}_ep{ep}_handoff{rec['handoff_step']}.mp4"
                save_mp4(frames, vp)
                rec["video"] = str(vp.relative_to(ROOT))
            results.append(rec)
            flag = " [RESCUED!]" if rescued else ""
            esc_str = f"handoff@step {rec['handoff_step']} (call {rec['handoff_call']}, r={rec['handoff_res']})" if rec["escalated"] else "MiniVLA only"
            print(
                f"T{task} ep{ep}: {'OK  ' if rec['success'] else 'FAIL'} in {rec['steps']:3d} steps | {esc_str}{flag}",
                flush=True,
            )

    tot_ok = sum(r["success"] for r in results)
    tot_esc = sum(r["escalated"] for r in results)
    tot_resc = sum(r["rescued"] for r in results)
    tot_fast = sum(r["fast_steps"] for r in results)
    tot_strong = sum(r["strong_steps"] for r in results)
    fast_share = tot_fast / max(1, tot_fast + tot_strong)

    out = {
        "fast_ckpt": Path(a.fast_ckpt).name,
        "strong_ckpt": a.strong_ckpt,
        "r_threshold": a.r_threshold,
        "ma_window": a.ma_window,
        "episode_start": a.episode_start,
        "handoff_schedule": Path(a.handoff_schedule).name if a.handoff_schedule else None,
        "success": tot_ok,
        "total": len(results),
        "escalated_episodes": tot_esc,
        "rescued_episodes": tot_resc,
        "fast_step_share": round(fast_share, 4),
        "seconds": round(time.time() - t0, 1),
        "episodes": results,
    }
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(
        f"\nSUMMARY: {tot_ok}/{len(results)} ({tot_ok/len(results):.0%}) | "
        f"escalated {tot_esc}/{len(results)} eps | rescued {tot_resc} | "
        f"MiniVLA handled {fast_share:.1%} of all steps ({time.time() - t0:.0f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
