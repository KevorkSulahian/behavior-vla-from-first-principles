# Chapter 08: Transformers from first principles

The chapter writes the transformer that every later MiniVLA chapter builds on: scaled dot-product attention, rotary
position embeddings, multi-head attention with shared key-value heads and a key-value cache, RMSNorm, the gated
feed-forward network, and the pre-norm block and stack. Each piece is checked against PyTorch, and a small model
trained to reverse a sequence shows why attention needs position information.

### Main chapter code

- [book chapter](../../book/chapters/08-transformers.qmd) and its notebook
  [`notebooks/transformers/08-transformers.ipynb`](../../notebooks/transformers/08-transformers.ipynb): all the code
  as it appears in the chapter, with the explanations
- [`src/minivla/ch08.py`](../../src/minivla/ch08.py): the layers the chapter exports (generated from the chapter's
  cells tagged `export`); later chapters use them with `from minivla.ch08 import Transformer`
- [`exercise-solutions.ipynb`](exercise-solutions.ipynb): solutions to the chapter's practice exercises (multi-query
  attention, length generalisation); its source is [`exercise-solutions.py`](exercise-solutions.py)

### Optional code

- [`train_reverse.py`](train_reverse.py): the chapter's training experiment as one standalone script
  (`python3 code/ch08/train_reverse.py`, a few seconds on a CPU)
- [`test_ch08.py`](test_ch08.py): tests for the layers and the script (`pytest code/ch08`)
