import numpy as np


def attention_np(Q, K, V, mask=None):
    """softmax(QK^T/sqrt(d) masked with -inf) @ V. Return (out, weights)."""
    s = Q @ K.T / np.sqrt(Q.shape[-1])
    if mask is not None:
        s = np.where(mask, s, -np.inf)
    s = s - s.max(-1, keepdims=True)
    w = np.exp(s); w /= w.sum(-1, keepdims=True)
    return w @ V, w
