import numpy as np


def numerical_grad(f, x, h=1e-5):
    """Central-difference gradient of scalar f at vector x."""
    x = np.asarray(x, float)
    g = np.zeros_like(x)
    for i in range(len(x)):
        e = np.zeros_like(x); e[i] = h
        g[i] = (f(x + e) - f(x - e)) / (2 * h)
    return g
