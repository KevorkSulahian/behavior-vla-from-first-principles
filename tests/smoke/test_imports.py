import importlib

import pytest


@pytest.mark.parametrize("mod", [
    "behavior_course.math.stats", "behavior_course.math.linalg", "behavior_course.math.cholesky",
    "behavior_course.robotics.r1pro", "behavior_course.robotics.frames",
    "behavior_course.robotics.imitation", "behavior_course.data.provenance",
])
def test_import(mod):
    importlib.import_module(mod)
