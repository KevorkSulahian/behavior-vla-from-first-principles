"""Module 14 — System 2: stage labels and the runtime stage tracker.

Re-implemented line-for-line from the pinned sources (VERIFIED_CODE @ ca556f74):
  * labels  : src/b1k/transforms.py::ComputeSubtaskStateFromMeta            (C-STAGE-002)
  * tracker : src/b1k/shared/eval_b1k_wrapper.py::update_current_stage       (C-STAGE-005)
tests/regression/test_tracker_parity.py executes the ORIGINAL method source against this class
on thousands of random prediction sequences and requires identical stage trajectories.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from behavior_course.robotics.r1pro import TASK_NUM_STAGES


def stage_label(timestamp_s: float, episode_length_frames: float, num_stages: int, fps: float = 30.0) -> int:
    """Equal-time split: stage = clamp(floor(t*fps / (len/num_stages)), 0, num_stages-1)."""
    frames_per_stage = episode_length_frames / num_stages
    s = int(timestamp_s * fps / frames_per_stage)
    return max(0, min(s, num_stages - 1))


@dataclass
class StageTracker:
    """Voting tracker. Rules (from code, NOT from the simplified spoken description):

    * history = last `history_len` argmax predictions (clipped to the task's max stage)
    * only evaluated when the history is full
    * advance s -> s+1   if >= votes_to_promote predictions equal s+1
    * 'skip'  s -> s+1   if ALL predictions equal s+2   (advances by ONE, not two)
    * back    s -> s-1   if ALL predictions equal s-1 and s > 0
    * nothing happens if s+1 would exceed the max stage (so rollback is also impossible there!)
    * history is cleared after any change
    """

    task_id: int
    history_len: int = 3
    votes_to_promote: int = 2
    current_stage: int = 0
    history: deque = field(default_factory=deque)
    events: list = field(default_factory=list)

    def __post_init__(self):
        self.history = deque(self.history, maxlen=self.history_len)

    @property
    def max_stage(self) -> int:
        return TASK_NUM_STAGES[self.task_id] - 1

    def reset(self, task_id: int | None = None):
        if task_id is not None:
            self.task_id = task_id
        self.current_stage = 0
        self.history.clear()

    def update(self, logits) -> int:
        pred = int(np.argmax(logits))
        pred = min(pred, self.max_stage)
        self.history.append(pred)
        if len(self.history) == self.history_len:
            nxt = self.current_stage + 1
            if nxt <= self.max_stage:
                for_next = sum(p == nxt for p in self.history)
                to_skip = sum(p == nxt + 1 for p in self.history)
                to_back = sum(p == self.current_stage - 1 for p in self.history)
                if for_next >= self.votes_to_promote:
                    self._move(nxt, "advance")
                elif to_skip == self.history_len:
                    self._move(nxt, "skip")
                elif to_back == self.history_len and self.current_stage > 0:
                    self._move(self.current_stage - 1, "back")
        return self.current_stage

    def _move(self, new, kind):
        self.events.append((kind, self.current_stage, new))
        self.current_stage = new
        self.history.clear()


def simplified_spoken_tracker(preds: list[int], max_stage: int) -> list[int]:
    """The transcript's simplified rule (24:12-25:02): start at 0, +1 when the next stage is
    predicted 2 of the last 3 times. No skip, no rollback. Kept as a documentation variant."""
    s, hist, out = 0, deque(maxlen=3), []
    for p in preds:
        hist.append(min(p, max_stage))
        if len(hist) == 3 and s + 1 <= max_stage and sum(h == s + 1 for h in hist) >= 2:
            s += 1
            hist.clear()
        out.append(s)
    return out
