#!/usr/bin/env python3
"""Run the full paired PI0.5 FM vs GeCO experiment (2 seeds x 2 modes = 4 runs, 12 eval suites).

Produces one folder per run under --out-root:
  pi05_FM_s1000, pi05_GeCO_s1000, pi05_FM_s2000, pi05_GeCO_s2000
Each folder contains:
  run.json, train.log,
  eval_libero_10/{eval_info.json, ood_scores.json},
  eval_libero_10_noisy/{eval_info.json, ood_scores.json},
  eval_libero_spatial/{eval_info.json, ood_scores.json}
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent

RUN_SPECS = {
    "pi05_FM_s1000": ("fm", 1000),
    "pi05_GeCO_s1000": ("geco", 1000),
    "pi05_FM_s2000": ("fm", 2000),
    "pi05_GeCO_s2000": ("geco", 2000),
}

EVAL_SUITES = [
    ("eval_libero_10", "libero_10", 0.0),
    ("eval_libero_10_noisy", "libero_10", 18.0 / 255.0),
    ("eval_libero_spatial", "libero_spatial", 0.0),
]


def ensure_libero_config(cfg_dir: Path) -> Path:
    cfg_file = cfg_dir / "config.yaml"
    if not cfg_file.exists():
        import importlib.util

        pkg = os.path.dirname(importlib.util.find_spec("libero").origin) + "/libero"
        cfg_dir.mkdir(parents=True, exist_ok=True)
        cfg_file.write_text(
            "\n".join(
                f"{k}: {pkg}/{v}"
                for k, v in [
                    ("assets", "assets"),
                    ("bddl_files", "bddl_files"),
                    ("benchmark_root", ""),
                    ("datasets", "../datasets"),
                    ("init_states", "init_files"),
                ]
            )
            + "\n"
        )
    return cfg_dir


def gpu_name() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True
        ).strip()
        return out
    except Exception:
        return "unknown"


def prune_checkpoints(ckdir: Path) -> None:
    last = ckdir / "last"
    if not last.is_symlink():
        return
    keep = int(last.resolve().name)
    for d in ckdir.iterdir():
        if d.is_dir() and not d.is_symlink() and d.name.isdigit() and int(d.name) < keep:
            shutil.rmtree(d, ignore_errors=True)


def run_phase(cmd: list[str], log_path: Path, env: dict[str, str], prune_dir: Path | None = None) -> float:
    t0 = time.time()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        while proc.poll() is None:
            time.sleep(30)
            if prune_dir is not None and prune_dir.exists():
                prune_checkpoints(prune_dir)
        rc = proc.returncode
    if prune_dir is not None and prune_dir.exists():
        prune_checkpoints(prune_dir)
    if rc != 0:
        tail = log_path.read_text()[-2500:] if log_path.exists() else ""
        raise RuntimeError(f"Command failed (rc={rc}): {' '.join(cmd)}\n--- log tail ---\n{tail}")
    return time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", required=True)
    ap.add_argument(
        "--runs",
        default="pi05_FM_s1000,pi05_GeCO_s1000,pi05_FM_s2000,pi05_GeCO_s2000",
        help="Comma-separated subset of runs",
    )
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--save-freq", type=int, default=2500)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--decay-lr", type=float, default=1e-5)
    ap.add_argument("--warmup-steps", type=int, default=150)
    ap.add_argument("--trials", type=int, default=5, help="Episodes per task (5 x 10 tasks = 50 eps/suite)")
    ap.add_argument("--eval-seed", type=int, default=1000, help="Shared eval seed for paired initial states")
    ap.add_argument("--cleanup-optimizer", action="store_true", help="Remove training_state after evals finish")
    a = ap.parse_args()

    out_root = Path(a.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    episodes_json = (HERE / "libero_10_episodes_20per_task.json").read_text().replace(" ", "")
    libero_cfg = ensure_libero_config(out_root / "_libero_config")
    gpu = gpu_name()

    env = dict(
        os.environ,
        MUJOCO_GL="egl",
        PYOPENGL_PLATFORM="egl",
        LIBERO_CONFIG_PATH=str(libero_cfg),
        TOKENIZERS_PARALLELISM="false",
    )

    run_names = [r.strip() for r in a.runs.split(",") if r.strip()]
    for name in run_names:
        mode, seed = RUN_SPECS[name]
        run_dir = out_root / name
        run_dir.mkdir(parents=True, exist_ok=True)
        run_json_path = run_dir / "run.json"
        meta = (
            json.loads(run_json_path.read_text())
            if run_json_path.exists()
            else {
                "run": name,
                "mode": mode,
                "seed": seed,
                "eval_seed": a.eval_seed,
                "base_model": "lerobot/pi05_base",
                "gpu": gpu,
                "steps": a.steps,
                "batch_size": a.batch_size,
                "lr": a.lr,
                "decay_lr": a.decay_lr,
                "warmup_steps": a.warmup_steps,
                "trials_per_task": a.trials,
                "n_action_steps": 10,
                "real_dims": 7,
                "started_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "commands": {},
                "wall_clock_sec": {},
                "completed": {},
            }
        )

        ckpt = run_dir / "train/checkpoints/last/pretrained_model"
        train_cmd = [
            sys.executable,
            str(HERE / "train_pi05.py"),
            "--mode", mode,
            "--train-stats",
            "--expected-frames", "54447",
            "--meta-out", str(run_dir / "train_meta.json"),
            "--",
            "--dataset.repo_id=HuggingFaceVLA/libero",
            f"--dataset.episodes={episodes_json}",
            "--policy.type=pi05",
            "--policy.pretrained_path=lerobot/pi05_base",
            "--policy.dtype=bfloat16",
            "--policy.train_expert_only=true",
            "--policy.empty_cameras=1",
            "--policy.n_action_steps=10",
            f"--policy.optimizer_lr={a.lr}",
            f"--policy.scheduler_decay_lr={a.decay_lr}",
            f"--policy.scheduler_warmup_steps={a.warmup_steps}",
            f"--policy.scheduler_decay_steps={a.steps}",
            "--policy.push_to_hub=false",
            f"--batch_size={a.batch_size}",
            f"--steps={a.steps}",
            f"--save_freq={a.save_freq}",
            "--log_freq=100",
            f"--seed={seed}",
            f"--output_dir={run_dir / 'train'}",
            f"--job_name={name}",
        ]
        meta["commands"]["train"] = train_cmd

        if not meta["completed"].get("train"):
            if (run_dir / "train").exists():
                shutil.rmtree(run_dir / "train")
            print(f"\n[{datetime.now(UTC):%H:%M:%S}] START train {name} (mode={mode}, seed={seed})", flush=True)
            t_train = run_phase(train_cmd, run_dir / "train.log", env, prune_dir=run_dir / "train/checkpoints")
            tmeta = json.loads((run_dir / "train_meta.json").read_text())
            meta["trainable_params"] = tmeta["params"]["trainable_params"]
            meta["total_params"] = tmeta["params"]["total_params"]
            meta["param_breakdown"] = tmeta["params"]["groups"]
            meta["train_stats"] = tmeta["train_stats"]
            meta["wall_clock_sec"]["train"] = round(t_train, 1)
            meta["completed"]["train"] = True
            run_json_path.write_text(json.dumps(meta, indent=2))
            print(f"[{datetime.now(UTC):%H:%M:%S}] DONE  train {name} in {t_train / 60:.1f} min", flush=True)

        assert ckpt.exists(), f"Missing checkpoint for {name}: {ckpt}"

        for phase_name, suite_name, noise_std in EVAL_SUITES:
            ev_dir = run_dir / phase_name
            eval_cmd = [
                sys.executable,
                str(HERE / "eval_pi05.py"),
                "--mode", mode,
                *(["--cam-noise-std", str(noise_std)] if noise_std > 0 else []),
                "--",
                f"--policy.path={ckpt}",
                "--policy.n_action_steps=10",
                "--env.type=libero",
                f"--env.task={suite_name}",
                "--env.observation_height=256",
                "--env.observation_width=256",
                f"--eval.n_episodes={a.trials}",
                "--eval.batch_size=1",
                f"--seed={a.eval_seed}",
                f"--output_dir={ev_dir}",
            ]
            meta["commands"][phase_name] = eval_cmd
            if meta["completed"].get(phase_name) and (ev_dir / "eval_info.json").exists() and (ev_dir / "ood_scores.json").exists():
                continue
            if ev_dir.exists():
                shutil.rmtree(ev_dir)
            print(f"[{datetime.now(UTC):%H:%M:%S}] START {name} / {phase_name}", flush=True)
            t_ev = run_phase(eval_cmd, run_dir / f"{phase_name}.log", env)
            ev_info = json.loads((ev_dir / "eval_info.json").read_text())
            ood = json.loads((ev_dir / "ood_scores.json").read_text())
            meta["wall_clock_sec"][phase_name] = round(t_ev, 1)
            meta["completed"][phase_name] = True
            meta.setdefault("eval_summary", {})[phase_name] = {
                "pc_success": ev_info["overall"]["pc_success"],
                "n_calls": len(ood["calls"]),
            }
            run_json_path.write_text(json.dumps(meta, indent=2))
            print(
                f"[{datetime.now(UTC):%H:%M:%S}] DONE  {name} / {phase_name}: "
                f"success={ev_info['overall']['pc_success']:.1f}% calls={len(ood['calls'])} ({t_ev / 60:.1f} min)",
                flush=True,
            )

        if a.cleanup_optimizer:
            ts_dir = run_dir / "train/checkpoints/last/training_state"
            if ts_dir.exists():
                shutil.rmtree(ts_dir, ignore_errors=True)
        meta["total_wall_clock_sec"] = round(sum(meta["wall_clock_sec"].values()), 1)
        meta["finished_at_utc"] = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        run_json_path.write_text(json.dumps(meta, indent=2))

    print("\nALL REQUESTED RUNS COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
