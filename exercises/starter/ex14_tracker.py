from collections import deque


class Tracker:
    def __init__(self, task_id):
        self.task_id, self.current_stage, self.history = task_id, 0, deque(maxlen=3)

    def update(self, logits) -> int:
        """Implement the pinned voting rules (advance >=2/3, skip 3/3 on s+2 -> s+1, back 3/3 on s-1)."""
    raise NotImplementedError  # TODO
