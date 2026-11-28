#!/usr/bin/env python3
"""Run the PiBehavior-lite ablation one job at a time (the "staged" plan), stoppable between jobs.

  python3 experiments/lerobot/run_queue.py [--wait-pid PID] [--only-smoke]
  touch experiments/results/phase2/STOP     # finish the current job, then stop (delete the file to resume)

Order: plumbing smoke checks of every new patch (minutes each), then the full runs (≈4 h each on a 4090
laptop), then the eval-only variants on their source checkpoints. A run whose newest finished folder already
exists is skipped, so the queue can be restarted after a stop. Log: experiments/results/phase2/queue.log
"""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "experiments/results/phase2"
RUN = [sys.executable, str(ROOT / "experiments/lerobot/run.py")]
STOP = RES / "STOP"
LOG = RES / "queue.log"

SMOKES = ["B3", "B4", "B6"]                       # training-side patches, 20 steps + 1 episode
EVAL_SMOKES = [("B7", "A3"), ("B9", "A3")]        # eval-side patches on an existing checkpoint (plumbing only)
FULL = ["B1", "B6", "B3", "C3", "B4"]             # one change per run; C3 is B4's baseline
SEEDS = [("A3", 2000)]                            # second baseline seed: run-to-run noise
EVAL_ONLY = [("B7", "B1"), ("B8", "A3"), ("B9", "A3")]


def log(msg):
    line = f"{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ} {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def finished(run_id, smoke=False, seed=1000):
    """Newest completed (all return codes 0) folder for this run, or None."""
    best = None
    for d in sorted(RES.glob(f"{run_id}_*")):
        try:
            m = json.loads((d / "run.json").read_text())
        except (OSError, ValueError):
            continue
        rc = m.get("returncodes", {})
        if (m.get("smoke") == smoke and m.get("seed", 1000) == seed and rc
                and len(rc) == len(m.get("commands", {})) and not any(rc.values())):
            best = d
    return best


def job(args, label):
    if STOP.exists():
        log(f"STOP file present: stopping before {label}")
        sys.exit(0)
    log(f"start {label}: {' '.join(args)}")
    rc = subprocess.run(RUN + args, cwd=ROOT).returncode
    log(f"end {label}: rc={rc}")
    if rc:
        log(f"{label} failed: stopping the queue (fix, then restart; finished runs are skipped)")
        sys.exit(rc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait-pid", type=int, default=None, help="start after this process exits (e.g. running A3)")
    ap.add_argument("--only-smoke", action="store_true")
    a = ap.parse_args()
    if a.wait_pid:
        log(f"waiting for pid {a.wait_pid}")
        while os.path.exists(f"/proc/{a.wait_pid}"):
            time.sleep(60)
    a3 = finished("A3")
    if a3 is None:
        log("A3 (baseline) has no finished run: run it first")
        sys.exit(1)
    for r in SMOKES:
        if not finished(r, smoke=True):
            job([r, "--smoke"], f"{r} smoke")
    for r, src in EVAL_SMOKES:
        if not finished(r, smoke=True):
            job([r, "--smoke", "--from-run", str(finished(src))], f"{r} smoke on {src}")
    if a.only_smoke:
        return
    for r in FULL:
        if not finished(r):
            job([r], r)
    for r, seed in SEEDS:
        if not finished(r, seed=seed):
            job([r, "--seed", str(seed)], f"{r} seed {seed}")
    for r, src in EVAL_ONLY:
        if not finished(r):
            job([r, "--from-run", str(finished(src))], f"{r} on {src}")
    log("queue complete")


if __name__ == "__main__":
    main()
