#!/usr/bin/env python3
"""Which episodes the GeCO checkpoints' normalisation statistics were computed from (chapter 34).

  envs/lerobot/.venv/bin/python scripts/derive_normaliser_audit.py

Needs the HuggingFaceVLA/libero dataset in the HF cache and the kept G0 checkpoint (experiments/results/keep/G0_*).
Compares the action and state mean/std stored in the checkpoint's normaliser with the same statistics computed over
the whole dataset, over LIBERO-Goal only (the episodes G0-G2 were trained on) and over LIBERO-Spatial only (the suite
GeCO treats as out of distribution). Writes artifacts/tables/geco_normaliser_audit.json.
"""
import glob
import json
from pathlib import Path

import numpy as np
import pyarrow.dataset as ds
from safetensors.numpy import load_file

ROOT = Path(__file__).resolve().parents[1]
DATA = Path.home() / ".cache/huggingface/lerobot/HuggingFaceVLA/libero"
OUT = ROOT / "artifacts/tables/geco_normaliser_audit.json"


def main():
    ckpt_dir = sorted((ROOT / "experiments/results/keep").glob("G0_2*"))[0]
    norm = load_file(str(ckpt_dir / "model/policy_preprocessor_step_5_normalizer_processor.safetensors"))
    split = json.loads((ROOT / "artifacts/tables/libero_split_audit.json").read_text())
    suite = {e["episode"]: e["suite"] for e in split["episodes"]}
    t = ds.dataset(sorted(glob.glob(str(DATA / "data/*/*.parquet"))), format="parquet").to_table(
        columns=["action", "observation.state", "episode_index"]).to_pandas()
    t["suite"] = t.episode_index.map(suite)
    out = dict(checkpoint=ckpt_dir.name, trained_on=sorted(set(suite[e] for e in split["runs"][ckpt_dir.name])))
    for key in ("action", "observation.state"):
        def stats(df, key=key):
            x = np.stack(df[key].values).astype(np.float64)
            return dict(n_frames=len(x), mean=x.mean(0).round(5).tolist(), std=x.std(0).round(5).tolist())
        out[key] = dict(checkpoint=dict(n_frames=int(norm[f"{key}.count"][0]), mean=norm[f"{key}.mean"].round(5).tolist(),
                                        std=norm[f"{key}.std"].round(5).tolist()),
                        all_suites=stats(t), libero_goal=stats(t[t.suite == "libero_goal"]),
                        libero_spatial=stats(t[t.suite == "libero_spatial"]))
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    a = out["action"]
    print("checkpoint frames", a["checkpoint"]["n_frames"], "| all", a["all_suites"]["n_frames"],
          "| goal", a["libero_goal"]["n_frames"], "->", OUT)


if __name__ == "__main__":
    main()
