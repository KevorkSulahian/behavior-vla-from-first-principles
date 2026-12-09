# Chapter 21: Real-time chunking

The chapter adds RTC's training-free guidance (Black, Galliker and Levine: soft-masked pseudoinverse guidance toward
the previous chunk's unexecuted actions) to MiniVLA's Euler sampler and replays every held-out LIBERO-Goal episode
open loop, calling the policy every 8 frames. With independent chunks the step at a handover is about nine times a step
inside a chunk (0.220 against 0.024; the demonstrations' own step is 0.027); RTC brings it to 0.066 (delay 0) and 0.043
(delay 2), and the executed actions agree better with the demonstrations (error 0.327 -> 0.29).

### Main chapter code

- [book chapter](../../book/chapters/21-rtc-context.qmd) and its notebook
  [`notebooks/inference/21-rtc-context.ipynb`](../../notebooks/inference/21-rtc-context.ipynb)
- [`src/minivla/ch21.py`](../../src/minivla/ch21.py): `rtc_weights`, `sample_actions_rtc`
- [`exercise-solutions.ipynb`](exercise-solutions.ipynb): actions executed per call (4, 8, 12) and the guidance cap

### Optional code

- [`rtc_replay.py`](rtc_replay.py): the open-loop replay; writes [`artifacts/minivla/ch21_rtc.json`](../../artifacts/minivla/ch21_rtc.json),
  which the chapter reads
- [`test_ch21.py`](test_ch21.py): tests (`pytest code/ch21`)
