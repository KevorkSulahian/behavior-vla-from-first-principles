# Chapter 23: Action compression, the executor, and MiniVLA in the simulator

The last building chapter closes the loop. `compress_actions` plays n planned LIBERO delta actions in fewer steps
while keeping their total motion exactly (integrate, resample the path, difference), and `MiniVLAExecutor` turns
MiniVLA's chunks into one action per simulator step, with RTC (chapter 21), compression and the finger-width retry rule
(chapter 16) as options. The chapter 10 policy, 1.5 million parameters trained from scratch on LIBERO-Goal, then runs
in the LIBERO simulator: 10 tasks x 10 initial states, the same episodes for every configuration.

### Main chapter code

- [book chapter](../../book/chapters/23-action-compression.qmd) and its notebook
  [`notebooks/inference/23-action-compression.ipynb`](../../notebooks/inference/23-action-compression.ipynb)
- [`src/minivla/ch23.py`](../../src/minivla/ch23.py): `compress_actions`, `MiniVLAExecutor`
- [`exercise-solutions.ipynb`](exercise-solutions.ipynb): which action channels saturate under compression, and how
  many paired episodes the speed-up's effect would need

### Optional code

- [`libero_eval.py`](libero_eval.py): the closed-loop evaluation (runs in the LeRobot environment; see its docstring);
  writes [`artifacts/minivla/ch23_libero.json`](../../artifacts/minivla/ch23_libero.json) and the frame strips in
  [`artifacts/minivla/ch23_rollouts/`](../../artifacts/minivla/ch23_rollouts) (the rule-picked ones are committed)
- [`compression_report.py`](compression_report.py): what compression costs on the demonstrations; writes
  [`artifacts/minivla/ch23_compression.json`](../../artifacts/minivla/ch23_compression.json)
- [`test_ch23.py`](test_ch23.py): tests (`pytest code/ch23`)
