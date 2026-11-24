import numpy as np

from behavior_course.attention.core import make_attn_mask


def stage_can_see_base(ar):
    """Given the PiBehavior prefix ar_mask (image..., base, stage x4, state...), return
    (base_can_see_stage, stage_can_see_base)."""
    m = make_attn_mask(np.ones((1, len(ar)), bool), np.asarray(ar, bool))[0]
    b = list(ar).index(True) - 1
    st = b + 1
    return bool(m[b, st]), bool(m[st, b])
