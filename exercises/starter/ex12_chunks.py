

def make_delta_chunks(states, actions, horizon, mask):
    """[T,D],[T,D] -> [T-H+1,H,D]; masked dims minus the CHUNK-START state."""
    raise NotImplementedError  # TODO
