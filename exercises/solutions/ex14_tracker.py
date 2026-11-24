from collections import deque

import numpy as np

from behavior_course.robotics.r1pro import TASK_NUM_STAGES


class Tracker:
    def __init__(self, task_id):
        self.task_id, self.current_stage, self.history = task_id, 0, deque(maxlen=3)

    def update(self, logits) -> int:
        """Implement the pinned voting rules (advance >=2/3, skip 3/3 on s+2 -> s+1, back 3/3 on s-1)."""
        mx = TASK_NUM_STAGES[self.task_id] - 1
        self.history.append(min(int(np.argmax(logits)), mx))
        if len(self.history) == 3 and self.current_stage + 1 <= mx:
            s = self.current_stage; h = list(self.history)
            if sum(p == s + 1 for p in h) >= 2 or all(p == s + 2 for p in h):
                self.current_stage = s + 1; self.history.clear()
            elif all(p == s - 1 for p in h) and s > 0:
                self.current_stage = s - 1; self.history.clear()
        return self.current_stage
