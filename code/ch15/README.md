# Chapter 15: Attention isolation

The chapter trains MiniVLA's stage head jointly with the policy, as PiBehavior does, with the stage fed in as an input
token, once with PiBehavior's block mask and once without it (3,000 steps each, paired, one seed). Without the mask the
head scores 99.8% on held-out frames given the true stage, copies a wrong stage, and in closed loop with the tracker
never brings an episode to its last stage. With the mask it scores 86.9% whatever stage it is given and reaches the
last stage in all 44 held-out episodes; the actions are equally good either way.

### Main chapter code

- [book chapter](../../book/chapters/15-attention-isolation.qmd) and its notebook
  [`notebooks/system2/15-attention-isolation.ipynb`](../../notebooks/system2/15-attention-isolation.ipynb)
- [`src/minivla/ch15.py`](../../src/minivla/ch15.py): `reachable`, `MiniVLAStageHead` (block mask on or off, joint
  stage head), `stage_head_loss`
- [`exercise-solutions.ipynb`](exercise-solutions.ipynb): a two-hop leak through the state token (used as a hint,
  hardly copied, so the wrong-input test nearly misses it) and the leak's cost to the actions in closed loop

### Optional code

- [`leak_experiment.py`](leak_experiment.py): the paired training runs and the three held-out tests; writes
  [`artifacts/minivla/ch15_leak.json`](../../artifacts/minivla/ch15_leak.json), which the chapter reads
- [`test_ch15.py`](test_ch15.py): tests (`pytest code/ch15`)
