

def fm_loss(model, a, noise, t, cond=None):
    """PiBehavior convention: x_t = t*noise + (1-t)*a, target u = noise - a, MSE."""
    raise NotImplementedError  # TODO
