import numpy as np

from behavior_course.system2.tracker import StageTracker


def test_tracker(ex):
    r = np.random.default_rng(0)
    for task in (0, 2, 40):
        a, b = ex('ex14_tracker').Tracker(task), StageTracker(task)
        for _ in range(200):
            lg = r.normal(size=15); lg[r.integers(0, 15)] += 3
            assert a.update(lg) == b.update(lg)
