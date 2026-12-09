"""Chapter 23 as one script: MiniVLA in the LIBERO-Goal simulator.

Runs MiniVLAExecutor (chapter 23) on the 10 LIBERO-Goal tasks from LIBERO's fixed initial states, for one or more
executor configurations, and records per episode: success, steps, policy calls, retry-rule firings and a strip of
agent-camera frames. Every configuration sees the same tasks and initial states, so the comparisons are paired.
Writes artifacts/minivla/ch23_libero.json (and the frame strips of a few rule-picked episodes as PNGs next to it).

Needs LIBERO, so it runs in the LeRobot environment, with this repository's src/ on the path:

  MUJOCO_GL=egl LIBERO_CONFIG_PATH=envs/lerobot/libero_config PYTHONPATH=src \\
      envs/lerobot/.venv/bin/python code/ch23/libero_eval.py --episodes 5
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from minivla.ch09 import InstructionTokenizer, MiniVLA, MiniVLAConfig, load_libero_goal
from minivla.ch10 import ChunkSampler, episode_tasks, split_episodes
from minivla.ch23 import MiniVLAExecutor

ROOT = Path(__file__).resolve().parents[2]
MAX_STEPS = 300                     # LeRobot's limit for LIBERO-Goal (the longest training demonstration has 270)
CONFIGS = {
    "baseline": dict(),
    "RTC": dict(rtc_delay=0),
    "compression 1.25x": dict(speedup=1.25),
    "retry rule": dict(closed_below=0.0025),
}


def small(image):
    """256 x 256 render -> 64 x 64, with the same BOX filter as code/data/prepare_libero_goal.py."""
    return np.asarray(Image.fromarray(image).resize((64, 64), Image.Resampling.BOX))


def run_episode(env_cls, suite, task, episode, executor, strip_every=20):
    from lerobot.sim.integrations import libero as L

    env = env_cls(suite, task, "libero_goal", obs_type="pixels_agent_pos", episode_index=episode)
    obs, _ = env.reset(seed=episode)
    executor.reset(task, episode)
    frames, success, steps = [], False, 0
    for steps in range(1, MAX_STEPS + 1):
        o = L.canonical_observation(obs)
        images = np.stack([small(o["observation.images.image"]), small(o["observation.images.image2"])])
        if (steps - 1) % strip_every == 0:
            frames.append(images[0])
        obs, _, terminated, _, info = env.step(executor.act(images, o["observation.state"]))
        if info.get("is_success"):
            success = True
            o = L.canonical_observation(obs)
            frames.append(small(o["observation.images.image"]))
            break
        if terminated:
            break
    env.close()
    return {"task": task, "episode": episode, "success": bool(success), "steps": steps, "calls": executor.calls,
            "retries": executor.retries}, frames


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint", default=str(ROOT / "data/minivla/checkpoints/minivla_ch10.pt"))
    ap.add_argument("--episodes", type=int, default=5, help="initial states per task")
    ap.add_argument("--tasks", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    ap.add_argument("--execute", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=str(ROOT / "artifacts/minivla/ch23_libero.json"))
    a = ap.parse_args()
    from lerobot.sim.integrations import libero as L

    data = load_libero_goal()
    tokenizer = InstructionTokenizer(data["meta"]["instructions"])
    ckpt = torch.load(a.checkpoint, map_location=a.device)
    cfg = MiniVLAConfig(**ckpt["config"])
    model = MiniVLA(cfg).to(a.device).eval()
    model.load_state_dict(ckpt["model"])
    train_eps, _ = split_episodes(episode_tasks(data))
    stats = ChunkSampler({k: (v if k == "meta" else np.asarray(v)) for k, v in data.items()}, train_eps,
                         cfg.horizon, tokenizer).stats
    text_ids, text_mask = tokenizer.encode(data["meta"]["instructions"])
    suite = L._get_suite("libero_goal")
    assert [suite.get_task(i).language.lower() for i in range(10)] == [s.lower() for s in data["meta"]["instructions"]]

    out_path = Path(a.out)
    out = json.loads(out_path.read_text()) if out_path.exists() else {"configs": {}}
    out.update(checkpoint=Path(a.checkpoint).name, execute=a.execute, max_steps=MAX_STEPS, episodes_per_task=a.episodes)
    strips_dir = out_path.parent / "ch23_rollouts"
    strips_dir.mkdir(parents=True, exist_ok=True)
    for name in a.configs:
        executor = MiniVLAExecutor(model, stats, text_ids, text_mask, execute=a.execute, device=a.device,
                                   **CONFIGS[name])
        results, start = [], time.time()
        for task in a.tasks:
            for episode in range(a.episodes):
                r, frames = run_episode(L.LiberoEnv, suite, task, episode, executor)
                results.append(r)
                if name == "baseline":
                    Image.fromarray(np.concatenate(frames, 1)).save(strips_dir / f"task{task}_ep{episode}.png")
                print(f"{name}: task {task} episode {episode}: {'success' if r['success'] else 'failure'} "
                      f"in {r['steps']} steps ({time.time() - start:.0f} s)", flush=True)
        out["configs"][name] = {"options": CONFIGS[name], "episodes": results, "seconds": time.time() - start}
        print(f"{name}: {sum(r['success'] for r in results)}/{len(results)} successes", flush=True)
        out_path.write_text(json.dumps(out, separators=(",", ":")))
    print("wrote", out_path)


if __name__ == "__main__":
    main()
