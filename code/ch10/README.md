# Chapter 10: Flow matching from first principles

The chapter turns MiniVLA (chapter 09) into a policy: the flow-matching loss with PiBehavior's Beta(1.5, 1) times, an
Euler sampler that computes the prefix once and refines the action chunk with the expert alone, a chunk sampler over
the LIBERO-Goal demonstrations (episodes split by task, actions normalised with training statistics only), held-out
evaluation, and the training loop. It then trains MiniVLA and shows why squared error against one demonstration
rewards a single Euler step (the conditional mean) over a real ten-step sample.

### Main chapter code

- [book chapter](../../book/chapters/10-flow-matching.qmd) and its notebook
  [`notebooks/flow_matching/10-flow-matching.ipynb`](../../notebooks/flow_matching/10-flow-matching.ipynb)
- [`src/minivla/ch10.py`](../../src/minivla/ch10.py): the exported code (`flow_matching_loss`, `sample_actions`,
  `split_episodes`, `ChunkSampler`, `evaluate_chunks`, `train_minivla`)
- [`exercise-solutions.ipynb`](exercise-solutions.ipynb): the time schedule (Beta against uniform), and where the
  trained policy's samples disagree

### Optional code

- [`train_minivla.py`](train_minivla.py): the full training run (`python3 code/ch10/train_minivla.py`; 20,000 steps
  at batch 64, about half an hour on a laptop GPU). Writes `data/minivla/checkpoints/minivla_ch10.pt` (not in git) and
  [`artifacts/minivla/ch10_train.json`](../../artifacts/minivla/ch10_train.json), which the chapter reads
- [`test_ch10.py`](test_ch10.py): tests on a synthetic dataset (`pytest code/ch10`)

Needs the LIBERO-Goal cache (`python3 code/data/prepare_libero_goal.py`) for training; the tests do not.
