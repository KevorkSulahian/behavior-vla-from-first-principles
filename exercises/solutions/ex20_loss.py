def total_loss(l_act, l_stage, l_fast, ws=0.1, wf=0.05):
    """PiBehavior total loss (shipped weights)."""
    return l_act + ws * l_stage + wf * l_fast
