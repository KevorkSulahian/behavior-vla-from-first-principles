# Chapter 17: Correlated flow matching

The chapter estimates MiniVLA's own 112 x 112 action correlation on LIBERO-Goal (adjacent steps correlate at 0.97 or
more, as on BEHAVIOR) and trains MiniVLA with white noise and with PiBehavior's beta = 0.5 correlated noise, paired,
two seeds, 3,000 steps. With white noise the velocity field barely reads the observation below t = 0.5 (a change of 3%
at t = 0.3 when the observation is swapped); with correlated noise about ten times more. The held-out chunk error is
unchanged at this scale.

### Main chapter code

- [book chapter](../../book/chapters/17-correlated-flow-matching.qmd) and its notebook
  [`notebooks/flow_matching/17-correlated-flow-matching.ipynb`](../../notebooks/flow_matching/17-correlated-flow-matching.ipynb)
- [`src/minivla/ch17.py`](../../src/minivla/ch17.py): `action_correlation`, `CorrelatedNoise`, `shortcut_share`,
  `train_short` (the paired short run used in chapters 17-20), `observation_dependence`
- [`exercise-solutions.ipynb`](exercise-solutions.ipynb): a beta sweep (dependence grows with beta; error flat up to
  0.5, worse at 1) and the dependence on cameras, words and state separately

### Optional code

- [`correlated_noise.py`](correlated_noise.py): the matrix, the shortcut calculation and the four paired runs; writes
  [`artifacts/minivla/ch17_correlated.json`](../../artifacts/minivla/ch17_correlated.json), which the chapter reads
- [`test_ch17.py`](test_ch17.py): tests (`pytest code/ch17`)
