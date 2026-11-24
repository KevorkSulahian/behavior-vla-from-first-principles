import numpy as np


def lookup_via_onehot(E, tau):
    """Return E[tau] computed as onehot(tau) @ E."""
    oh = np.zeros(E.shape[0]); oh[tau] = 1.0
    return oh @ E
