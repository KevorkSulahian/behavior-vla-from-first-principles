import pytest


def test_q(ex):
    e = [dict(task='a', satisfied=1, total=1), dict(task='a', satisfied=0, total=1), dict(task='b', satisfied=2, total=4)]
    q, b = ex('ex31_qscore').q_score(e)
    assert q == pytest.approx((0.5 + 0.5) / 2) and b == pytest.approx(0.25)
