import pytest


def test_l(ex):
    assert ex('ex20_loss').total_loss(0.4, 0.3, 2.0) == pytest.approx(0.53)
