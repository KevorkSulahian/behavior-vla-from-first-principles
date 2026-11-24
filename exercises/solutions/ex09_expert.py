import numpy as np


def prefix_suffix_mask(n_prefix: int, n_suffix: int) -> np.ndarray:
    """Bool [N,N]: prefix bidirectional among itself, cannot see suffix; suffix sees everything."""
    n = n_prefix + n_suffix
    m = np.ones((n, n), bool)
    m[:n_prefix, n_prefix:] = False
    return m
