#!/usr/bin/env python3
# ============================================================================
# DERIVED FROM : openpi examples/libero/README.md ("Without Docker") + scripts/serve_policy.py --env LIBERO
# COMMITS      : openpi 215abfb2 (official repo), LIBERO f78abd68 (openpi third_party/libero)
# RUN WITH     : python3 historical/commands/run_libero.py --suite libero_spatial --trials 10
# SIDE EFFECTS : policy server (JAX, GPU) + LIBERO/MuJoCo client (GLX via WSLg); writes experiments/results/libero_*/
# ============================================================================
"""LIBERO warm-up evaluation of openpi's pi05_libero checkpoint (Module 29b).

NOT the winning BEHAVIOR solution: this is the base pi0.5 family fine-tuned by Physical Intelligence on LIBERO.
It checks the model family and the eval loop on an easy benchmark that runs locally without Isaac Sim.
Published reference (openpi README): spatial 98.8, object 98.2, goal 98.0, libero_10 92.4 (50 trials/task).
"""

import argparse
import json
import os
import re
import socket
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

COURSE = Path(__file__).resolve().parents[2]
OP = COURSE / "historical/upstream/openpi_official"
PUBLISHED = {"libero_spatial": 0.988, "libero_object": 0.982, "libero_goal": 0.980, "libero_10": 0.924}


def wait_port(port, timeout=1800):
    t0 = time.time()
    while time.time() - t0 < timeout:
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return time.time() - t0
        time.sleep(2)
    raise TimeoutError("policy server did not open its port")


def parse(log: str):
    """Per-episode results from main.py's logging: 'Task: ...' then 'Success: True/False'."""
    eps, task = [], None
    for line in log.splitlines():
        m = re.search(r"Task: (.+)$", line)
        if m:
            task = m.group(1).strip()
        m = re.search(r"Success: (True|False)", line)
        if m:
            eps.append({"task": task, "success": m.group(1) == "True"})
    return eps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="libero_spatial", choices=list(PUBLISHED) + ["libero_90"])
    ap.add_argument("--trials", type=int, default=10, help="per task (official: 50)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    run = COURSE / "experiments/results" / f"libero_{a.suite}_t{a.trials}_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    run.mkdir(parents=True)
    cfg = {"suite": a.suite, "trials_per_task": a.trials, "seed": a.seed, "checkpoint": "gs://openpi-assets/checkpoints/pi05_libero",
           "config": "pi05_libero", "replan_steps": 5, "resize": 224, "published_success": PUBLISHED.get(a.suite),
           "label": "BASE_MODEL_WARMUP (not PiBehavior)", "openpi_commit": subprocess.run(
               ["git", "-C", str(OP), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()}
    (run / "config.json").write_text(json.dumps(cfg, indent=2))
    env = dict(os.environ, XLA_PYTHON_CLIENT_MEM_FRACTION="0.5")
    srv = subprocess.Popen([str(OP / ".venv/bin/python"), "scripts/serve_policy.py", f"--port={a.port}", "--env", "LIBERO"],
                           cwd=OP, stdout=open(run / "policy_server.log", "w"), stderr=subprocess.STDOUT, env=env)
    t = {}
    try:
        t["server_ready_s"] = wait_port(a.port)
        cenv = dict(os.environ, MUJOCO_GL="glx", DISPLAY=os.environ.get("DISPLAY", ":0"),
                    LIBERO_CONFIG_PATH=str(OP / ".libero_config"), PYTHONPATH=str(OP / "third_party/libero"))
        t0 = time.time()
        with open(run / "client.log", "w") as cl:
            rc = subprocess.run([str(OP / "examples/libero/.venv/bin/python"), "examples/libero/main.py",
                                 f"--args.task-suite-name={a.suite}", f"--args.num-trials-per-task={a.trials}",
                                 f"--args.port={a.port}", "--args.host=127.0.0.1", f"--args.seed={a.seed}",
                                 f"--args.video-out-path={run / 'videos'}"], cwd=OP, stdout=cl, stderr=subprocess.STDOUT,
                                env=cenv).returncode
        t["client_wall_s"] = time.time() - t0
        t["client_returncode"] = rc
    finally:
        srv.terminate()
        try:
            srv.wait(30)
        except subprocess.TimeoutExpired:
            srv.kill()
    eps = parse((run / "client.log").read_text(errors="ignore"))
    (run / "episodes.json").write_text(json.dumps(eps, indent=2))
    n, k = len(eps), sum(e["success"] for e in eps)
    summ = {"episodes": n, "successes": k, "success_rate": k / n if n else None, **t}
    (run / "summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
