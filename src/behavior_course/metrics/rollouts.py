"""Load closed-loop rollout results written by historical/commands/run_rollout.py.

Every number shown in Modules 25-33 comes from these files; nothing is typed by hand.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "experiments" / "results"
STAGE_RE = re.compile(r"(Stage advanced|Stage skipped|Stage went back): (\d+) → (\d+) \(task (\d+), step (\d+)\)")
CORR_RE = re.compile(r"Correction rule: (Stage corrected (\d+) → (\d+)|Actions modified)")
GRIP_RE = re.compile(r"GENERAL GRIPPER CORRECTION")
COMP_RE = re.compile(r"Compression disabled")


def runs(pattern: str = "rollout_*") -> list[Path]:
    return sorted(RESULTS.glob(pattern))


def episodes_table(pattern: str = "rollout_*") -> pd.DataFrame:
    rows = []
    for r in runs(pattern):
        cfg = json.loads((r / "config.json").read_text()) if (r / "config.json").exists() else {}
        met = json.loads((r / "metrics.json").read_text()) if (r / "metrics.json").exists() else {}
        summ = json.loads((r / "summary.json").read_text()) if (r / "summary.json").exists() else {}
        log = (r / "policy_server.log").read_text(errors="ignore") if (r / "policy_server.log").exists() else ""
        for ep, m in met.items():
            q = m.get("q_score", {}).get("final")
            t = m.get("time", {})
            rows.append({
                "run": r.name, "tag": cfg.get("tag") or ("no_tricks" if cfg.get("eval_tricks") is False else "default"),
                "task": cfg.get("task"), "episode": ep, "instance": ep.rsplit("_", 2)[-2] if ep.count("_") >= 2 else None,
                "eval_tricks": cfg.get("eval_tricks"),
                "protocol": "official" if cfg.get("partial_scene_load") is False else "partial_scene (non-protocol)", "q_score": q, "success": (q == 1.0) if q is not None else None,
                "sim_steps": t.get("simulator_steps"), "sim_time_s": t.get("simulator_time"), "normalized_time": t.get("normalized_time"),
                **{f"agent_{k}": v for k, v in m.items() if k not in ("q_score", "time") and not isinstance(v, dict)},
                "stage_moves": len(STAGE_RE.findall(log)), "gripper_corrections": len(GRIP_RE.findall(log)),
                "compression_disabled": len(COMP_RE.findall(log)), "wall_s": summ.get("simulator_wall_s"),
                "peak_vram_mib": summ.get("peak_vram_mib"),
            })
    return pd.DataFrame(rows)


def stage_trace(run: Path) -> pd.DataFrame:
    log = (run / "policy_server.log").read_text(errors="ignore")
    return pd.DataFrame([{"kind": k, "from": int(a), "to": int(b), "task": int(t), "step": int(s)}
                         for k, a, b, t, s in STAGE_RE.findall(log)])
