from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "historical" / "upstream" / "behavior-1k-solution"
NORM_STATS = ROOT / "data" / "samples" / "norm_stats_ckpt2" / "norm_stats.json"


@pytest.fixture(scope="session")
def upstream():
    if not (UPSTREAM / "src" / "b1k").exists():
        pytest.skip("pinned upstream clone absent (run: make freeze)")
    return UPSTREAM


@pytest.fixture(scope="session")
def real_corr():
    """Real 960x960 correlation from checkpoint_2 norm_stats (VERIFIED_CHECKPOINT)."""
    if not NORM_STATS.exists():
        pytest.skip("checkpoint_2 norm_stats.json absent (run: make fetch-normstats, 18 MB)")
    import json

    import numpy as np

    d = json.loads(NORM_STATS.read_text())["norm_stats"]["actions"]
    L = np.array(d["action_correlation_cholesky"])
    return {"L": L, "Sigma": L @ L.T, "stats": d}
