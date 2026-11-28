"""Derive a small, checked-in summary of checkpoint 2's action correlation.

The full 960x960 Cholesky factor lives in norm_stats.json (18 MB, fetched by `make fetch-normstats`).
Chapters 04-06 and 17 need only a few derived quantities, so this script writes them to
artifacts/tables/real_action_correlation_summary.json, which the notebooks read on the default path.

Run: .venv/bin/python scripts/derive_correlation_summary.py
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "samples" / "norm_stats_ckpt2" / "norm_stats.json"
OUT = ROOT / "artifacts" / "tables" / "real_action_correlation_summary.json"
H, PADDED, REAL = 30, 32, 23


def main() -> None:
    raw = SRC.read_bytes()
    stats = json.loads(raw)["norm_stats"]["actions"]
    L = np.asarray(stats["action_correlation_cholesky"], dtype=np.float64)
    sigma = L @ L.T
    real_idx = np.array([t * PADDED + d for t in range(H) for d in range(REAL)])
    sigma_real = sigma[np.ix_(real_idx, real_idx)]
    eig = np.linalg.eigvalsh(sigma_real)
    summary = {
        "source": "checkpoint_2 assets norm_stats.json (IliaLarchenko/behavior_submission)",
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "shape_stored": list(L.shape),
        "horizon": H,
        "real_dims": REAL,
        "eigenvalues_real_690": eig.tolist(),
        "spatial_correlation_23": np.asarray(stats["action_correlation_spatial"])[:REAL, :REAL].tolist(),
        "temporal_correlation_30": np.asarray(stats["action_correlation_temporal"]).tolist(),
        "std_23": np.asarray(stats["std"])[:REAL].tolist(),
        "first_step_block_23": sigma_real[:REAL, :REAL].tolist(),
        "per_timestamp_std_23": np.asarray(stats["per_timestamp_std"])[:, :REAL].tolist(),
        "q01_23": np.asarray(stats["q01"])[:REAL].tolist(),
        "q99_23": np.asarray(stats["q99"])[:REAL].tolist(),
    }
    OUT.write_text(json.dumps(summary, indent=None, separators=(",", ":")))
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1024:.0f} KiB); min eig {eig.min():.2e}, max {eig.max():.1f}")


if __name__ == "__main__":
    main()
