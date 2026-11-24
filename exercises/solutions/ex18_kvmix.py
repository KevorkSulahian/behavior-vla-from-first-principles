import torch


def kv_mix(W, b, cache):
    """W [L,L], b [L,H,Dh], cache [L,B,T,H,Dh] -> mixed cache (einsum 'ds,sbtkh->dbtkh')."""
    return torch.einsum('ds,sbtkh->dbtkh', W, cache) + b[:, None, None]
