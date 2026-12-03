#!/usr/bin/env python3
"""Which LIBERO suite each training episode belongs to, and which episodes each Phase 2 run trained on (chapter 34).

  envs/lerobot/.venv/bin/python scripts/derive_libero_split.py   # needs the HuggingFaceVLA/libero dataset in the HF cache

Writes artifacts/tables/libero_split_audit.json: per episode its task and suite (from the dataset's metadata and
LIBERO's own suite/task map), and per run folder the episodes passed to --dataset.episodes (all, if none).
"""
import glob
import json
import re
from pathlib import Path

import ast
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = Path.home() / ".cache/huggingface/lerobot/HuggingFaceVLA/libero"
OUT = ROOT / "artifacts/tables/libero_split_audit.json"


def norm(name: str) -> str:
    name = re.sub(r"^[A-Z_]+SCENE\d+_", "", name)  # libero_10 / libero_90 task names carry a scene prefix
    return name.replace("_", " ").strip().lower()


def task_map() -> dict:
    """LIBERO's suite -> task-name map, read from the installed package's source (importing libero prompts for a
    config path)."""
    f = next(Path(p) for p in sys.path if (Path(p) / "libero/libero/benchmark/libero_suite_task_map.py").exists())
    tree = ast.parse((f / "libero/libero/benchmark/libero_suite_task_map.py").read_text())
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.Assign) and n.targets[0].id == "libero_task_map")
    return ast.literal_eval(node.value)


def main():
    libero_task_map = task_map()
    suite_of = {}
    for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        for t in libero_task_map[suite]:
            suite_of.setdefault(norm(t), suite)
    eps = pd.concat(pd.read_parquet(f, columns=["episode_index", "tasks", "length"])
                    for f in sorted(glob.glob(str(DATA / "meta/episodes/*/*.parquet"))))
    rows = []
    for _, e in eps.sort_values("episode_index").iterrows():
        task = str(e["tasks"][0]).strip().lower()
        rows.append(dict(episode=int(e["episode_index"]), task=task, suite=suite_of.get(task, "unmatched"),
                         length=int(e["length"])))
    runs = {}
    for rj in sorted((ROOT / "experiments/results/phase2").glob("*_2*/run.json")):
        if "smoke" in rj.parent.name:
            continue
        cmd = json.loads(rj.read_text()).get("commands", {}).get("train")
        if not cmd:
            continue
        sel = next((a.split("=", 1)[1] for a in cmd if a.startswith("--dataset.episodes=")), None)
        runs[rj.parent.name] = json.loads(sel) if sel else "all"
    OUT.write_text(json.dumps(dict(source="HuggingFaceVLA/libero (LeRobot v3.0), meta/episodes", episodes=rows,
                                   runs=runs), indent=0) + "\n")
    print("wrote", OUT, len(rows), "episodes;", pd.Series([r["suite"] for r in rows]).value_counts().to_dict())


if __name__ == "__main__":
    main()
