# Chapter 12: Action chunks, delta actions, per-timestamp normalisation

The chapter measures the choices MiniVLA's chunk sampler made: LIBERO's actions are per-step end-effector
displacements whose spread is the same at every chunk position (accumulated from the chunk's start, the PiBehavior
way, it grows more than tenfold), and one training window in eight runs past its episode's end, where repeating the
last action invents motion because most episodes end with the arm still moving. It adds a valid-step mask and a
masked flow-matching loss.

### Main chapter code

- [book chapter](../../book/chapters/12-action-chunks.qmd) and its notebook
  [`notebooks/data/12-action-chunks.ipynb`](../../notebooks/data/12-action-chunks.ipynb)
- [`src/minivla/ch12.py`](../../src/minivla/ch12.py): `valid_steps`, `masked_flow_matching_loss`
- [`exercise-solutions.ipynb`](exercise-solutions.ipynb): does masking the padded steps change the trained policy?

### Optional code

- [`chunk_report.py`](chunk_report.py): the chapter's measurements for any chunk length
  (`python3 code/ch12/chunk_report.py --horizon 50`)
- [`test_ch12.py`](test_ch12.py): tests (`pytest code/ch12`)
