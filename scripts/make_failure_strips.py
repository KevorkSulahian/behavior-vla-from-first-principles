#!/usr/bin/env python3
"""Frame strips for chapter 32: one labelled failure per category, from the baseline's LIBERO-Object rollout videos.

  python3 scripts/make_failure_strips.py   # writes artifacts/figures/libero_a3_object_failures.png (needs ffmpeg + videos)

Episodes are picked by rule: per category (most frequent first), the first labelled episode in task order. Each row
shows frames 0, 40, ..., 240 of the 280-frame episode, the same frames the labels were made from.
"""
import json
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANN = ROOT / "research/failure_annotations_libero_a3_object.json"
OUT = ROOT / "artifacts/figures/libero_a3_object_failures.png"


def main():
    eps = json.loads(ANN.read_text())["episodes"]
    order = [c for c, _ in Counter(e["category"] for e in eps).most_common()]
    picks = [next(e for e in eps if e["category"] == c) for c in order[:4]]
    with tempfile.TemporaryDirectory() as tmp:
        rows = []
        for i, e in enumerate(picks):
            video = (ROOT / "experiments/results/phase2" / e["run"] / f"eval_{e['suite']}" / "videos"
                     / f"{e['suite']}_{e['task_id']}" / f"eval_episode_{e['episode']}.mp4")
            row = Path(tmp) / f"r{i}.png"
            label = f"{e['category']} (task {e['task_id']}, episode {e['episode']})".replace(":", " ").replace(",", "")
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-vf",
                            "select='not(mod(n\\,40))',crop=200:150:28:60,scale=240:180,tile=7x1,"
                            "pad=iw:ih+26:0:26:white,"
                            f"drawtext=text='{label}':x=6:y=5:fontsize=17:fontcolor=black",
                            "-frames:v", "1", str(row)], check=True)
            rows.append(row)
        cmd = ["ffmpeg", "-v", "error", "-y"] + sum((["-i", str(r)] for r in rows), [])
        cmd += ["-filter_complex", f"vstack=inputs={len(rows)}", str(OUT)]
        subprocess.run(cmd, check=True)
    print("wrote", OUT, f"({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
