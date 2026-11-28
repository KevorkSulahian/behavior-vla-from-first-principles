"""Derive a small checked-in summary of the 50 BEHAVIOR 2025 challenge tasks.

Reads the pinned BEHAVIOR-1K checkout (docs/challenge/task_data.json and TASK_NAMES_TO_INDICES in
eval_utils.py) and writes artifacts/tables/challenge_tasks_summary.json with, per task: model task id,
rooms, mean human demonstration duration (s), and instruction word count. Chapters 13 and 14 read it
on the default path.

Run after `make freeze`: .venv/bin/python scripts/derive_task_summary.py
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
B1K = ROOT / "historical" / "upstream" / "behavior-1k-solution" / "BEHAVIOR-1K"
OUT = ROOT / "artifacts" / "tables" / "challenge_tasks_summary.json"


def task_indices() -> dict[str, int]:
    src = (B1K / "OmniGibson" / "omnigibson" / "learning" / "utils" / "eval_utils.py").read_text()
    block = re.search(r"TASK_NAMES_TO_INDICES\s*=\s*(\{.*?\})", src, re.S).group(1)
    return ast.literal_eval(block)


def main() -> None:
    tasks = json.loads((B1K / "docs" / "challenge" / "task_data.json").read_text())["tasks"]
    ids = task_indices()
    rows = [
        {
            "task": t["id"],
            "task_id": ids[t["id"]],
            "rooms": sorted(t["rooms"]),
            "mean_demo_seconds": t["duration"],
            "instruction_words": len(t["instruction"].split()),
        }
        for t in tasks
    ]
    rows.sort(key=lambda r: r["task_id"])
    OUT.write_text(json.dumps({"source": "BEHAVIOR-1K @ 684a8305 docs/challenge/task_data.json + eval_utils.TASK_NAMES_TO_INDICES", "tasks": rows}, indent=1))
    print(f"wrote {OUT.relative_to(ROOT)} with {len(rows)} tasks")


if __name__ == "__main__":
    main()
