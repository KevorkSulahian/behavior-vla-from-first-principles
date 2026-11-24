def test_mask(ex):
    m = ex("ex01_action_table")
    assert m.make_bool_mask(2, -2, 2) == (True, True, False, False, True, True)
    assert m.delta_dims() == [3, 4, 5, *range(7, 14), *range(15, 22)]
