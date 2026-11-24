import numpy as np


def quantile_normalize(x, q01, q99):
    """Clip to [q01,q99], map to [-1,1] (TokenizeFASTActions)."""
    x = np.clip(x, q01, q99)
    return 2.0 * (x - q01) / np.maximum(q99 - q01, 1e-6) - 1.0
