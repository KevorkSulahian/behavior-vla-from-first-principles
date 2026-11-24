import numpy as np


def boundary_jumps(executed_chunks):
    """List of [E,D] executed chunks -> norms of (first of next - last of previous)."""
    return [float(np.linalg.norm(b[0] - a[-1])) for a, b in zip(executed_chunks, executed_chunks[1:], strict=False)]
