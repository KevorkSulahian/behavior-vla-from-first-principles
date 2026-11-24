

def attention_np(Q, K, V, mask=None):
    """softmax(QK^T/sqrt(d) masked with -inf) @ V. Return (out, weights)."""
    raise NotImplementedError  # TODO
