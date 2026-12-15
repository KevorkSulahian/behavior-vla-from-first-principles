#!/usr/bin/env python3
"""The local part of the pre-registered early-warning re-test (research/preregistration-early-warning.md).

One job at a time, in this order; a finished job is skipped on relaunch (its output file exists):
  1. MiniVLA-GeCO calibration, scenes 5-14 (CPU)            -> artifacts/geco_minivla/prereg_calib_s0.json
  2. the escalation threshold by the pre-registered rule       -> artifacts/geco_minivla/prereg_threshold.json
  3. MiniVLA-GeCO baseline, test scenes 15-39 (CPU)            -> artifacts/geco_minivla/prereg_test_baseline_s0.json
  4. escalation to SmolVLA G2n at that threshold              -> artifacts/geco_minivla/prereg_escalate_residual.json
  5. the random-handoff schedule (shuffled handoff calls)      -> artifacts/geco_minivla/prereg_random_schedule.json
  6. escalation at the random calls                            -> artifacts/geco_minivla/prereg_escalate_random.json
  7. SmolVLA G0 (FM), LIBERO-Goal, 25 episodes per task        -> phase2/G0_.../eval_libero_goal_n25
  8. SmolVLA G2 (GeCO, App. E, K10), 25 episodes per task      -> phase2/G2_.../eval_libero_goal_k10_e_n25

Run detached (survives a closed terminal):
  setsid nohup python3 experiments/prereg_early_warning/run_local.py > experiments/prereg_early_warning/local.log 2>&1 &
Stop after the current job: touch experiments/prereg_early_warning/STOP
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PY = str(ROOT / "envs/lerobot/.venv/bin/python")
A = ROOT / "artifacts/geco_minivla"
P2 = ROOT / "experiments/results/phase2"
CKPT = str(ROOT / "data/minivla/checkpoints/geco_corr_s0.pt")
STATUS = HERE / "local_status.json"
ENV = dict(os.environ, MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", PYTHONPATH="src:.",
           LIBERO_CONFIG_PATH=str(ROOT / "envs/lerobot/libero_config"), TOKENIZERS_PARALLELISM="false")
RENAME = '--rename_map={"observation.images.image": "observation.images.camera1", ' \
         '"observation.images.image2": "observation.images.camera2"}'


def log(msg: str) -> None:
    print(f"[{datetime.now(UTC):%Y-%m-%d %H:%M:%S}Z] {msg}", flush=True)


def status(name: str, **kw) -> None:
    s = json.loads(STATUS.read_text()) if STATUS.exists() else {}
    s.setdefault(name, {}).update(kw)
    STATUS.write_text(json.dumps(s, indent=2))


def run(name: str, cmd: list[str], done: Path, logfile: Path) -> bool:
    if (HERE / "STOP").exists():
        log("STOP file found: stopping before " + name)
        sys.exit(0)
    if done.exists():
        log(f"skip {name}: {done.relative_to(ROOT)} exists")
        return True
    log(f"START {name}")
    status(name, started=f"{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ}", cmd=cmd)
    t0 = time.time()
    with open(logfile, "a") as f:
        rc = subprocess.call(cmd, cwd=ROOT, env=ENV, stdout=f, stderr=subprocess.STDOUT)
    ok = rc == 0 and done.exists()
    status(name, rc=rc, ok=ok, minutes=round((time.time() - t0) / 60, 1))
    log(f"{'DONE ' if ok else 'FAIL '} {name} rc={rc} in {(time.time() - t0) / 60:.1f} min")
    return ok


def threshold() -> Path:
    """Pre-registered: 70th percentile of the per-episode maximum call residual among successful calibration
    episodes, rounded to 3 decimals."""
    out = A / "prereg_threshold.json"
    if not out.exists():
        eps = json.loads((A / "prereg_calib_s0.json").read_text())["modes"]["baseline"]["episodes"]
        peaks = [max(e["residuals"]) for e in eps if e["success"] and e["residuals"]]
        thr = round(float(np.quantile(peaks, 0.70)), 3)
        out.write_text(json.dumps({"rule": "70th percentile of per-episode max call residual, successful "
                                           "calibration episodes (scenes 5-14)",
                                   "n_success": len(peaks), "n_episodes": len(eps), "r_threshold": thr}, indent=2))
        log(f"threshold {thr} from {len(peaks)} successful calibration episodes")
    return out


def schedule() -> Path:
    """Pre-registered: the residual arm's handoff calls, shuffled across its episodes with default_rng(0)."""
    out = A / "prereg_random_schedule.json"
    if not out.exists():
        eps = json.loads((A / "prereg_escalate_residual.json").read_text())["episodes"]
        keys = [f"{e['task']}_{e['episode']}" for e in eps]
        calls = [e["handoff_call"] for e in eps]
        perm = np.random.default_rng(0).permutation(len(calls))
        sched = {k: calls[int(i)] for k, i in zip(keys, perm, strict=True)}
        out.write_text(json.dumps({"rule": "handoff calls of prereg_escalate_residual.json shuffled across its "
                                           "episodes (numpy default_rng(0).permutation); null = never", **sched},
                                  indent=1))
        log(f"random schedule: {sum(c is not None for c in calls)} handoffs over {len(calls)} episodes")
    return out


def smolvla(folder: str, phase: str, flags: list[str]) -> tuple[list[str], Path]:
    run_dir = P2 / folder
    out = run_dir / phase
    cmd = [PY, str(ROOT / "experiments/lerobot/eval_variant.py"), *flags, "--",
           f"--policy.path={run_dir / 'train/checkpoints/010000/pretrained_model'}", RENAME,
           "--policy.n_action_steps=10", "--env.type=libero", "--env.observation_height=256",
           "--env.observation_width=256", "--env.task=libero_goal", "--eval.n_episodes=25", "--seed=1000",
           "--eval.batch_size=1", f"--output_dir={out}"]
    return cmd, out / "eval_info.json"


def main() -> None:
    mv = [PY, str(ROOT / "experiments/geco_minivla/eval_libero.py"), "--checkpoint", CKPT, "--modes", "baseline",
          "--device", "cpu"]
    esc = [PY, str(ROOT / "experiments/geco_minivla/escalate_libero.py"), "--fast-ckpt", CKPT,
           "--episodes", "25", "--episode-start", "15", "--save-videos",
           "--baseline-json", str(A / "prereg_test_baseline_s0.json")]
    lg = HERE / "jobs.log"

    if run("1_calibration", mv + ["--episodes", "10", "--episode-start", "5", "--out", str(A / "prereg_calib_s0.json")],
           A / "prereg_calib_s0.json", lg):
        thr = threshold()
        run("3_test_baseline", mv + ["--episodes", "25", "--episode-start", "15",
                                     "--out", str(A / "prereg_test_baseline_s0.json")],
            A / "prereg_test_baseline_s0.json", lg)
        if run("4_escalate_residual", esc + ["--threshold-json", str(thr),
                                             "--out", str(A / "prereg_escalate_residual.json")],
               A / "prereg_escalate_residual.json", lg):
            sch = schedule()
            run("6_escalate_random", esc + ["--handoff-schedule", str(sch),
                                            "--out", str(A / "prereg_escalate_random.json")],
                A / "prereg_escalate_random.json", lg)
    cmd, done = smolvla("G0_20261130T222645Z", "eval_libero_goal_n25", ["--fm-score"])
    run("7_smolvla_G0_n25", cmd, done, lg)
    cmd, done = smolvla("G2_20261201T214434Z", "eval_libero_goal_k10_e_n25",
                        ["--geco", "--geco-kmax", "10", "--geco-schedule", "e", "--geco-zero-pad"])
    run("8_smolvla_G2_n25", cmd, done, lg)
    log("ALL LOCAL JOBS FINISHED")


if __name__ == "__main__":
    main()
