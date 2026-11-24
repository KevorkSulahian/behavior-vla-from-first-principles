"""C-STAGE-005: our StageTracker == the ORIGINAL update_current_stage, on random sequences."""
import logging
import types
from collections import deque

import numpy as np

from behavior_course.data.upstream_exec import load_function
from behavior_course.robotics.r1pro import TASK_NUM_STAGES
from behavior_course.system2.tracker import StageTracker


def _original(upstream):
    return load_function(upstream / "src/b1k/shared/eval_b1k_wrapper.py", "update_current_stage", "B1KPolicyWrapper",
                         np=np, TASK_NUM_STAGES=TASK_NUM_STAGES, logger=logging.getLogger("x"))


def test_parity_random(upstream):
    orig = _original(upstream)
    rng = np.random.default_rng(0)
    for trial in range(300):
        task = int(rng.integers(0, 50))
        fake = types.SimpleNamespace(task_id=task, current_stage=0, prediction_history=deque([], maxlen=3),
                                     config=types.SimpleNamespace(history_len=3, votes_to_promote=2), step_count=0)
        mine = StageTracker(task)
        s = 0
        for _ in range(60):
            # biased random walk of "true" stage + noise, so all branches get exercised
            s = int(np.clip(s + rng.choice([-1, 0, 0, 1, 2]), 0, 16))
            logits = rng.normal(size=15); logits[min(s, 14)] += rng.uniform(0, 4)
            orig(fake, logits)
            mine.update(logits)
            assert fake.current_stage == mine.current_stage, (trial, task)
            assert list(fake.prediction_history) == list(mine.history)
