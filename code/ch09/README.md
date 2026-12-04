# Chapter 09: VLMs, PaliGemma, MoE intuition, action experts

The chapter builds **MiniVLA**, the book's own small vision-language-action model, on the transformer of chapter 08:
a patch encoder for two 64 x 64 cameras, a word-level instruction tokenizer, a state token, and four two-stream
layers in which the VLM tokens (width 128) and the action-expert tokens (width 64) keep separate weights and share one
attention, with the expert conditioned on flow time through zero-initialised AdaRMS. It checks π0's information-flow
rules on the real model, and finds that a freshly built MiniVLA ignores its cameras until training opens the gates.

### Main chapter code

- [book chapter](../../book/chapters/09-vlm-action-expert.qmd) and its notebook
  [`notebooks/transformers/09-vlm-action-expert.ipynb`](../../notebooks/transformers/09-vlm-action-expert.ipynb)
- [`src/minivla/ch09.py`](../../src/minivla/ch09.py): the exported code (`MiniVLA`, `MiniVLAConfig`,
  `TwoStreamBlock`, `PatchEmbedding`, `AdaRMSNorm`, `make_attn_mask`, `InstructionTokenizer`, `load_libero_goal`)
- [`exercise-solutions.ipynb`](exercise-solutions.ipynb): what the prefix cache saves, and knowledge insulation

### Optional code

- [`inspect_minivla.py`](inspect_minivla.py): build the model, run it on a LIBERO-Goal batch, check the cache, and
  time a denoising loop with and without it (`python3 code/ch09/inspect_minivla.py`)
- [`test_ch09.py`](test_ch09.py): tests (`pytest code/ch09`); they use random inputs, so they run without the data
