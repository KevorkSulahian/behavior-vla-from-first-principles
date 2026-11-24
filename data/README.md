# Data

Nothing large lives in git. `data/samples/` is git-ignored. Re-create it with `make fetch-normstats`.

| Asset | Size | Status | Gate |
|---|---|---|---|
| checkpoint_2 `norm_stats.json` | 18 MB | **downloaded** (REAL) | under the 5 GB threshold |
| behavior_224_rgb (authors' RGB-only) | ≤ 248 GB (HF usedStorage) | not downloaded | **explicit approval** |
| 2025-challenge-demos (official) | ≤ 2.07 TB | not downloaded | **explicit approval** |

Manifests: `data/manifests/`. Everything under `data/synthetic/` is generated and must be labelled SYNTHETIC.
