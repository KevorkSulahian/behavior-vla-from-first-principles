# Chapter 22: Correlation-aware soft inpainting

The chapter implements PiBehavior's handover in MiniVLA's sampler: the next chunk's first 4 steps follow the path to
the 4 actions the previous chunk planned, released at t <= 0.3, and every correction is propagated to the free steps
through the noise correlation (M = Sigma_UO Sigma_OO^-1). On a MiniVLA trained with beta = 0.5 noise (3,000 steps)
and replayed open loop on held-out episodes: replacement alone leaves a seam of about twice a normal step after the
pinned steps (0.050); propagation removes it (0.022) and lowers the error against the demonstrations (0.400 -> 0.382);
the handover itself stays at 0.13 because of the release, against 0.062 for RTC on the same policy.

### Main chapter code

- [book chapter](../../book/chapters/22-correlated-inpainting.qmd) and its notebook
  [`notebooks/inference/22-correlated-inpainting.ipynb`](../../notebooks/inference/22-correlated-inpainting.ipynb)
- [`src/minivla/ch22.py`](../../src/minivla/ch22.py): `inpainting_matrix`, `sample_actions_inpaint`
- [`exercise-solutions.ipynb`](exercise-solutions.ipynb): the release time (pinning almost to the end gives the smoothest
  handover) and propagation on a white-noise policy

### Optional code

- [`inpaint_replay.py`](inpaint_replay.py): trains the correlated-noise policy (saved to
  `data/minivla/checkpoints/minivla_ch22_corr.pt`) and runs the replay; writes
  [`artifacts/minivla/ch22_inpaint.json`](../../artifacts/minivla/ch22_inpaint.json), which the chapter reads
- [`test_ch22.py`](test_ch22.py): tests (`pytest code/ch22`)
