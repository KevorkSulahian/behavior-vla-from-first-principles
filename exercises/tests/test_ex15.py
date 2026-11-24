from behavior_course.attention.core import pibehavior_layout


def test_iso(ex):
    g, ar, p = pibehavior_layout(with_fast=False)
    assert ex('ex15_mask').stage_can_see_base(list(ar[:p])) == (False, True)
