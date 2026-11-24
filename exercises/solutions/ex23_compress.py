import numpy as np


def compress(actions, n_exec=26, n_steps=20):
    """Cubic-resample first n_exec actions to n_steps; scale dims 0:3 by n_exec/n_steps."""
    from scipy.interpolate import interp1d
    a = actions[:n_exec]
    src, dst = np.linspace(0, n_exec - 1, n_exec), np.linspace(0, n_exec - 1, n_steps)
    out = np.stack([interp1d(src, a[:, d], kind='cubic')(dst) for d in range(a.shape[1])], 1)
    out[:, :3] *= n_exec / n_steps
    return out
