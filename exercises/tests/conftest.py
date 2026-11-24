"""Public exercise tests. By default they check the reference solutions (so CI stays green).
Run against your own work with:  EXERCISE_TARGET=starter uv run pytest exercises/tests"""
import importlib.util
import os
from pathlib import Path

import pytest

BASE = Path(__file__).resolve().parents[1]


@pytest.fixture
def ex():
    def load(name):
        target = os.environ.get("EXERCISE_TARGET", "solutions")
        path = BASE / target / f"{name}.py"
        spec = importlib.util.spec_from_file_location(f"{target}_{name}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    return load
