import pytest


def test_matmul(ex):
    m = ex("ex04_matmul")
    assert m.matmul_manual([[1, 2], [3, 4]], [[5, 6], [7, 8]]) == [[19, 22], [43, 50]]
    with pytest.raises(ValueError):
        m.matmul_manual([[1, 2, 3]], [[1], [2]])
