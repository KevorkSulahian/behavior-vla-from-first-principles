# Chapter 20: FAST auxiliary loss and total loss

The chapter gives MiniVLA PiBehavior's auxiliary task: the VLM stream predicts the chunk's FAST tokens (chapter 11's
tokenizer) one at a time, after the prefix, causally, and cut from the cache the actions read. Paired 3,000-step runs,
two seeds: at PiBehavior's weight of 0.05 the held-out action error does not change measurably (one seed better, one
worse), the FAST next-token accuracy reaches 10-12%, and the two losses' gradients on the shared VLM are nearly
orthogonal (cosine +0.03 to +0.05).

### Main chapter code

- [book chapter](../../book/chapters/20-fast-aux-loss.qmd) and its notebook
  [`notebooks/flow_matching/20-fast-aux-loss.ipynb`](../../notebooks/flow_matching/20-fast-aux-loss.ipynb)
- [`src/minivla/ch20.py`](../../src/minivla/ch20.py): `fast_token_table`, `MiniVLAFAST`, `fast_aux_loss`
- [`exercise-solutions.ipynb`](exercise-solutions.ipynb): FAST weights 0, 0.05, 0.5 and 1 (none hurts the actions)

### Optional code

- [`fast_aux.py`](fast_aux.py): tokens for every chunk and the paired runs; writes
  [`artifacts/minivla/ch20_fast.json`](../../artifacts/minivla/ch20_fast.json), which the chapter reads
- [`test_ch20.py`](test_ch20.py): tests (`pytest code/ch20`)
