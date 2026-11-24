

def fm_loss(model, a, noise, t, cond=None):
    """PiBehavior convention: x_t = t*noise + (1-t)*a, target u = noise - a, MSE."""
    x_t = t[:, None] * noise + (1 - t[:, None]) * a
    return ((model(x_t, t, cond) - (noise - a)) ** 2).mean()
