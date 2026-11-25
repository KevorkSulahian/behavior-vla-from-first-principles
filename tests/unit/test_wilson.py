from behavior_course.metrics.scores import wilson_ci


def test_wilson_hand_values():
    lo, hi = wilson_ci(100, 100)
    assert abs(lo - 0.963) < 1e-3 and hi == 1.0
    lo, hi = wilson_ci(5, 10)  # textbook: (0.237, 0.763)
    assert abs(lo - 0.2366) < 1e-3 and abs(hi - 0.7634) < 1e-3
    assert wilson_ci(0, 0) == (0.0, 1.0)
