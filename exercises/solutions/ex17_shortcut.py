import numpy as np


def shortcut_error(a, eps, t):
    """a, eps: [N,H]. x_t = t*eps+(1-t)a; estimate a by chunk-mean(x_t)/(1-t); return MSE."""
    x = t * eps + (1 - t) * a
    est = np.repeat(x.mean(1, keepdims=True), a.shape[1], 1) / (1 - t)
    return float(((est - a) ** 2).mean())
