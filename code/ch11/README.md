# Chapter 11: π0, π0.5 and FAST

The chapter writes FAST, the action tokenizer π0-FAST and PiBehavior use: a per-dimension quantile map, the DCT as
an orthonormal matrix, scale-and-round, frequency-first flattening, and byte-pair encoding written from scratch. Fitted
on LIBERO-Goal action chunks (16 steps x 7 actions), it turns 112 numbers into about twenty tokens with round-trip
errors of a few hundredths, and chunks that contain a gripper event cost about half again as many tokens.

### Main chapter code

- [book chapter](../../book/chapters/11-pi0-fast.qmd) and its notebook
  [`notebooks/flow_matching/11-pi0-fast.ipynb`](../../notebooks/flow_matching/11-pi0-fast.ipynb)
- [`src/minivla/ch11.py`](../../src/minivla/ch11.py): `dct_matrix`, `BytePairEncoder`, `FASTTokenizer`,
  `action_chunks`
- [`exercise-solutions.ipynb`](exercise-solutions.ipynb): rate and distortion on real chunks, and how redundant
  naive binning is

### Optional code

- [`fit_fast_tokenizer.py`](fit_fast_tokenizer.py): fit the tokenizer on training chunks, report it on held-out
  chunks, and save it for chapter 20 (`python3 code/ch11/fit_fast_tokenizer.py`)
- [`test_ch11.py`](test_ch11.py): tests on synthetic chunks (`pytest code/ch11`)
