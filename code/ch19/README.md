# Chapter 19: Multi-sample flow matching

The chapter computes MiniVLA's prefix once per frame and averages the flow-matching loss over K draws of (t, noise)
through the action stream only. On the laptop GPU fifteen draws cost under ten percent more per step. On the trained
policy the gradient variance falls as 1/K for a fixed batch and stops at a data floor (30% of the K = 1 total for the
action stream, 40% for the VLM) with fresh batches; the compute-optimal K is 14-18. Paired 3,000-step runs, two seeds:
the ten-step held-out error falls with K (0.44 -> 0.39-0.41), the one-step error does not.

### Main chapter code

- [book chapter](../../book/chapters/19-multi-sample-fm.qmd) and its notebook
  [`notebooks/flow_matching/19-multi-sample-fm.ipynb`](../../notebooks/flow_matching/19-multi-sample-fm.ipynb)
- [`src/minivla/ch19.py`](../../src/minivla/ch19.py): `multi_sample_flow_loss`, `multi_sample_loss_hook`,
  `gradient_variance`
- [`exercise-solutions.ipynb`](exercise-solutions.ipynb): evenly spread flow times (K = 4 stratified matches K = 15
  independent) and error against the number of Euler steps

### Optional code

- [`multi_sample.py`](multi_sample.py): cost, gradient variance and the paired runs; writes
  [`artifacts/minivla/ch19_multisample.json`](../../artifacts/minivla/ch19_multisample.json), which the chapter reads
  (`--timing-only` re-measures the cost)
- [`test_ch19.py`](test_ch19.py): tests (`pytest code/ch19`)
