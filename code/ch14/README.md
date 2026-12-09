# Chapter 14: System 2 and stage tracking

The chapter builds PiBehavior's stage machinery for MiniVLA on LIBERO-Goal: equal-time stage labels, a linear stage
head on the trained policy's frozen features, the voting tracker, a forward filter and a stage input token. The head
reads the stage on 85% of held-out frames (59% from the arm state alone); 97% of its errors fall on a neighbouring
stage, clustered at the boundaries. Called once every 10 frames, the voting tracker is wrong on 36.5% of calls,
because LIBERO-Goal's stages are shorter than its three-call history; the forward filter stays at 12.6%.

### Main chapter code

- [book chapter](../../book/chapters/14-system2.qmd) and its notebook
  [`notebooks/system2/14-system2.ipynb`](../../notebooks/system2/14-system2.ipynb)
- [`src/minivla/ch14.py`](../../src/minivla/ch14.py): `stage_labels`, `prefix_features`, `StageHead`,
  `fit_stage_head`, `VotingTracker`, `forward_filter`, `MiniVLAStage`
- [`exercise-solutions.ipynb`](exercise-solutions.ipynb): the number of stages, a paired 3,000-step run with and
  without a stage input (one seed: a teacher-forced stage adds nothing, a wrong one ruins the policy), and the voting
  rule tuned on training episodes

### Optional code

- [`stage_probe.py`](stage_probe.py): fits the stage heads on the chapter 10 checkpoint; writes
  [`artifacts/minivla/ch14_stage.json`](../../artifacts/minivla/ch14_stage.json), which the chapter reads
- [`test_ch14.py`](test_ch14.py): tests (`pytest code/ch14`), including parity of `VotingTracker` with the port of
  the pinned original
