#!/usr/bin/env python3
# ============================================================================
# DERIVED FROM : BEHAVIOR-1K docs/challenge/evaluation.md (eval.py policy=websocket ...)
#                behavior-1k-solution scripts/serve_b1k.py (policy:checkpoint ...)
# COMMITS      : solution ca556f74, BEHAVIOR-1K 684a8305, openpi 01177e02
# RUN WITH     : python3 historical/commands/run_rollout.py --task make_microwave_popcorn --instances 0
#                [--ckpt ~/models/checkpoint_4] [--no-eval-tricks] [--tag name] [--port 8000]
# SIDE EFFECTS : two processes (policy server on GPU, Isaac Sim on GPU); writes experiments/results/rollout_*/
# ============================================================================
"""Closed-loop rollout orchestration. Uses the authors' server and the official evaluator, unmodified.
Everything observed (metrics json, videos, logs, VRAM samples) is copied into one run folder."""

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

COURSE = Path(__file__).resolve().parents[2]
UP = COURSE / "historical/upstream/behavior-1k-solution"
B1K = UP / "BEHAVIOR-1K"
POLICY_PY = UP / ".venv/bin/python"
SIM_PY = Path.home() / "miniforge3/envs/behavior/bin/python"
WIN_PY = r"C:\Users\kevor\miniforge3\envs\behavior\python.exe"
MAPPING = json.loads((UP / "task_checkpoint_mapping.json").read_text())["checkpoints"]
sys.path.insert(0, str(COURSE / "src"))
from behavior_course.robotics.r1pro import TASK_NUM_STAGES  # noqa: E402,F401

TASKS = {}
for line in (B1K / "OmniGibson/omnigibson/learning/utils/eval_utils.py").read_text().splitlines():
    s = line.strip()
    if s.startswith('"') and '":' in s and s.rstrip(",").split(":")[-1].strip().isdigit():
        TASKS[s.split('"')[1]] = int(s.rstrip(",").split(":")[-1])


def ckpt_for(task_id):
    for name, v in MAPPING.items():
        if task_id in v["tasks"]:
            return Path.home() / "models" / name
    raise KeyError(task_id)


def wait_port(port, timeout=900):
    t0 = time.time()
    while time.time() - t0 < timeout:
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return time.time() - t0
        time.sleep(3)
    raise TimeoutError("policy server did not open the port")


def vram_sampler(stop, samples):
    while not stop.is_set():
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        samples.append((time.time(), int(out.split()[0])))
        time.sleep(5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--instances", default="0", help="comma list of public test-instance indices (0-9)")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-eval-tricks", action="store_true")
    ap.add_argument("--max-steps", default="null")
    ap.add_argument("--tag", default="")
    ap.add_argument("--write-video", default="true")
    ap.add_argument("--env-wrapper", default=None, help="e.g. omnigibson.learning.wrappers.HeavyRobotWrapper (default: base_config's RGBLowResWrapper)")
    ap.add_argument("--record", action="store_true", help="serve_b1k --record: save every policy input/output (policy_records/)")
    ap.add_argument("--no-render-reset", action="store_true",
                    help="Windows only: run eval.py directly, without the one-time renderer reset (C-SIM-006)")
    ap.add_argument("--partial-scene-load", action="store_true",
                    help="debug speed-up only; official protocol is the default full scene (base_config.yaml: false)")
    ap.add_argument("--sim", choices=["windows", "wsl"], default="windows",
                    help="windows: Isaac Sim on native Windows (WSL2 has no NVIDIA Vulkan, C-SIM-004)")
    a = ap.parse_args()
    tid = TASKS[a.task]
    ckpt = Path(os.path.expanduser(a.ckpt)) if a.ckpt else ckpt_for(tid)
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run = COURSE / "experiments/results" / f"rollout_{a.task}_{a.tag + '_' if a.tag else ''}{ts}"
    run.mkdir(parents=True)
    cfg = {"task": a.task, "task_id": tid, "checkpoint": str(ckpt), "instances": a.instances, "eval_tricks": not a.no_eval_tricks,
           "max_steps": a.max_steps, "partial_scene_load": a.partial_scene_load, "env_wrapper": a.env_wrapper or "RGBLowResWrapper (default)", "record": a.record,
           "render_reset": a.sim == "windows" and not a.no_render_reset, "split": "public test instances (eval_on_train_instances=false)", "port": a.port}
    (run / "config.json").write_text(json.dumps(cfg, indent=2))
    env = dict(os.environ, XLA_PYTHON_CLIENT_MEM_FRACTION="0.5", XLA_PYTHON_CLIENT_ALLOCATOR="platform")
    srv_cmd = [str(POLICY_PY), "scripts/serve_b1k.py", f"--task-id={tid}", f"--port={a.port}",
               "--no-apply-eval-tricks" if a.no_eval_tricks else "--apply-eval-tricks",
               *(["--record"] if a.record else []),
               "policy:checkpoint", "--policy.config=pi_behavior_b1k_fast", f"--policy.dir={ckpt}"]
    srv_log = open(run / "policy_server.log", "w")
    t_start = time.time()
    srv = subprocess.Popen(srv_cmd, cwd=UP, stdout=srv_log, stderr=subprocess.STDOUT, env=env)
    stop, samples = threading.Event(), []
    th_ = threading.Thread(target=vram_sampler, args=(stop, samples), daemon=True)
    th_.start()
    timings = {}
    try:
        timings["server_ready_s"] = wait_port(a.port)
        ids = "[" + a.instances + "]"
        overrides = ["policy=websocket", f"task.name={a.task}", f"eval_instance_ids={ids}", f"partial_scene_load={str(a.partial_scene_load).lower()}",
                     f"write_video={a.write_video}", f"max_steps={a.max_steps}", f"model.port={a.port}", "model.host=127.0.0.1",
                     *([f"env_wrapper._target_={a.env_wrapper}"] if a.env_wrapper else [])]
        if a.sim == "wsl":
            sim_cmd = [str(SIM_PY), "OmniGibson/omnigibson/learning/eval.py", *overrides, f"log_path={run / 'eval'}"]
            cwd, senv = B1K, dict(os.environ, OMNI_KIT_ACCEPT_EULA="YES")
        else:
            win_log = f"C:\\b1k\\runs\\{run.name}"
            ps = ("$env:OMNI_KIT_ACCEPT_EULA='YES'; Set-Location C:\\b1k\\BEHAVIOR-1K; & "
                  f"'{WIN_PY}' "
                  + ("OmniGibson\\omnigibson\\learning\\eval.py " if a.no_render_reset else "C:\\b1k\\eval_render_reset.py ")
                  + " ".join(f"'{o}'" for o in overrides)
                  + f" 'log_path={win_log}'")
            sim_cmd = ["powershell.exe", "-NoProfile", "-Command", ps]
            cwd, senv = "/mnt/c", None
        (run / "commands.json").write_text(json.dumps({"policy_server": srv_cmd, "simulator": sim_cmd}, indent=2))
        t1 = time.time()
        with open(run / "simulator.log", "w") as sl:
            rc = subprocess.run(sim_cmd, cwd=cwd, stdout=sl, stderr=subprocess.STDOUT, env=senv).returncode
        if a.sim == "windows" and Path(f"/mnt/c/b1k/runs/{run.name}").exists():
            shutil.copytree(f"/mnt/c/b1k/runs/{run.name}", run / "eval", dirs_exist_ok=True)
        timings["simulator_wall_s"] = time.time() - t1
        timings["simulator_returncode"] = rc
    finally:
        stop.set()
        srv.terminate()
        if a.sim == "windows":  # never leave an orphaned Isaac Sim holding VRAM
            subprocess.run(["powershell.exe", "-NoProfile", "-Command",
                            "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { $_.CommandLine -like '*learning\\eval.py*' -or $_.CommandLine -like '*eval_render_reset.py*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }"],
                           cwd="/mnt/c", capture_output=True)
        try:
            srv.wait(30)
        except subprocess.TimeoutExpired:
            srv.kill()
        timings["total_s"] = time.time() - t_start
        (run / "timings.json").write_text(json.dumps(timings, indent=2))
        (run / "vram_samples.json").write_text(json.dumps(samples))
    metrics = {}
    for f in sorted((run / "eval" / "metrics").glob("*.json")) if (run / "eval" / "metrics").exists() else []:
        metrics[f.stem] = json.loads(f.read_text())
    (run / "metrics.json").write_text(json.dumps(metrics, indent=2))
    git = {k: subprocess.run(["git", "-C", str(p), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
           for k, p in {"course": COURSE, "solution": UP, "behavior_1k": B1K, "openpi": UP / "openpi"}.items()}
    (run / "git_commits.json").write_text(json.dumps(git, indent=2))
    peak = max((m for _, m in samples), default=None)
    summary = {"run": str(run.relative_to(COURSE)), "episodes": list(metrics), "peak_vram_mib": peak, **timings}
    (run / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    if a.record and (UP / "policy_records").exists():
        shutil.move(str(UP / "policy_records"), str(run / "policy_records"))
    shutil.copy(__file__, run / "run_rollout.py")


if __name__ == "__main__":
    main()
