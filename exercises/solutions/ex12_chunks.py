import numpy as np


def make_delta_chunks(states, actions, horizon, mask):
    """[T,D],[T,D] -> [T-H+1,H,D]; masked dims minus the CHUNK-START state."""
    m = np.asarray(mask, bool)
    out = []
    for i in range(len(states) - horizon + 1):
        c = actions[i:i + horizon].copy(); c[:, m] -= states[i, m]; out.append(c)
    return np.array(out)
