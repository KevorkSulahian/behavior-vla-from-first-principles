"""Detect render dropouts (scene geometry missing -> sky visible) in evaluator videos.

A frame is a 'dropout' when >= 40% of the head-camera pixels are sky-coloured (bright, blue > red).
Indoor BEHAVIOR scenes never show that much sky through a window at robot height.
Usage: python render_dropout.py VIDEO [--head-crop x,y,w,h] [--json OUT]
"""
import argparse
import json
import subprocess

import numpy as np


def frames(path, crop, size=64):
    x, y, w, h = crop
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-vf", f"crop={w}:{h}:{x}:{y},scale={size}:{size}",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, size, size, 3)

def sky_fraction(f):
    f = f.astype(np.int16)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    return ((b > 170) & (b >= r + 5) & (g > 150)).mean(axis=(1, 2))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("video"); ap.add_argument("--head-crop", default="224,0,448,448")
    ap.add_argument("--json"); a = ap.parse_args()
    s = sky_fraction(frames(a.video, [int(v) for v in a.head_crop.split(",")]))
    drop = s >= 0.4
    out = {"video": a.video, "frames": int(len(s)), "dropout_frames": int(drop.sum()),
           "dropout_rate": float(drop.mean()), "sky_fraction": [round(float(v), 3) for v in s]}
    print(f"{a.video}: {out['dropout_frames']}/{out['frames']} dropout frames ({out['dropout_rate']:.1%})")
    if a.json:
        json.dump(out, open(a.json, "w"))
