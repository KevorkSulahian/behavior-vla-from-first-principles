# MiniVLA: the code built in the book

The book builds a small vision-language-action model, **MiniVLA**, from scratch across its chapters, the way
Sebastian Raschka's [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) builds a GPT: every layer is
written out in a chapter, checked against a reference, and reused by the chapters after it. At the end it is trained
on LIBERO-Goal demonstrations and evaluated in the LIBERO simulator.

**Where the code lives.** The book chapters are the source. Code cells tagged `export` are collected into the package
[`src/minivla`](../src/minivla), one module per chapter, by `python3 scripts/export_code.py`; so
`from minivla.ch08 import Transformer` imports exactly the code chapter 08 shows. Each chapter also has a folder here:

| Folder | Chapter | What it builds | Standalone script |
|---|---|---|---|
| [`ch08`](ch08) | Transformers from first principles | attention, RoPE, multi-head attention with a KV cache, RMSNorm, gated FFN, blocks | [`train_reverse.py`](ch08/train_reverse.py) |
| [`ch09`](ch09) | VLMs and action experts | patch encoder, instruction tokenizer, two-stream layer with AdaRMS, the `MiniVLA` model and its prefix cache | [`inspect_minivla.py`](ch09/inspect_minivla.py) |
| [`ch10`](ch10) | Flow matching | the loss, the Euler sampler with the prefix cache, the LIBERO-Goal chunk sampler, evaluation, the training loop; trains MiniVLA | [`train_minivla.py`](ch10/train_minivla.py) |
| [`ch11`](ch11) | π0, π0.5 and FAST | the DCT as a matrix, byte-pair encoding from scratch, the FAST tokenizer fitted on LIBERO chunks | [`fit_fast_tokenizer.py`](ch11/fit_fast_tokenizer.py) |
| [`ch12`](ch12) | Action chunks | chunk statistics on LIBERO, a valid-step mask and the masked flow-matching loss | [`chunk_report.py`](ch12/chunk_report.py) |
| [`ch13`](ch13) | Task embeddings | an instruction intervention on the trained policy; a task-id variant of MiniVLA | [`instruction_probe.py`](ch13/instruction_probe.py) |
| [`ch14`](ch14) | System 2 and stage tracking | equal-time stage labels, a linear stage head on the policy's features, the voting tracker, a forward filter, a stage input token | [`stage_probe.py`](ch14/stage_probe.py) |
| [`ch15`](ch15) | Attention isolation | a two-block prefix mask, reachability through layers, a stage head trained jointly with the policy, with and without the mask | [`leak_experiment.py`](ch15/leak_experiment.py) |
| [`ch16`](ch16) | Gripper-retry heuristic | every grasp in the demonstrations, the data-driven closure table, the retry rule by table and by finger width | [`gripper_report.py`](ch16/gripper_report.py) |
| [`ch17`](ch17) | Correlated flow matching | the chunk correlation matrix, correlated noise, the shortcut calculation, the paired short training loop, an observation-dependence probe | [`correlated_noise.py`](ch17/correlated_noise.py) |
| [`ch18`](ch18) | Mixed-layer KV-cache attention | an identity-initialised mixer over the VLM layers' keys and values, trained into MiniVLA | [`kv_mix.py`](ch18/kv_mix.py) |
| [`ch19`](ch19) | Multi-sample flow matching | the prefix computed once and K flow draws through the action stream; gradient variance by source | [`multi_sample.py`](ch19/multi_sample.py) |
| [`ch20`](ch20) | FAST auxiliary loss | FAST tokens as causal prefix tokens cut from the actions' cache, the weighted joint loss, gradient agreement | [`fast_aux.py`](ch20/fast_aux.py) |
| [`ch21`](ch21) | Real-time chunking | RTC's soft mask and guided Euler sampler; an open-loop chunk-by-chunk replay of held-out episodes | [`rtc_replay.py`](ch21/rtc_replay.py) |
| [`ch22`](ch22) | Correlation-aware soft inpainting | PiBehavior's correction matrix and pinned-prefix sampler, against replacement and RTC on held-out replays | [`inpaint_replay.py`](ch22/inpaint_replay.py) |
| [`ch23`](ch23) | Action compression and closed loop | delta-action compression, the executor (RTC, compression, retry rule), MiniVLA in the LIBERO-Goal simulator | [`libero_eval.py`](ch23/libero_eval.py) |

Chapters 08-23 are complete: MiniVLA is built, trained on LIBERO-Goal and evaluated in the LIBERO simulator.

A chapter folder holds a README, the chapter's **exercise solutions** as an executed notebook (built from its `.py`
source by `python3 scripts/build_code_notebooks.py`), a **standalone script** that runs the chapter's main experiment
on its own, and **tests** (`pytest code/`).

## Data

[`data/prepare_libero_goal.py`](data/prepare_libero_goal.py) downloads the LIBERO-Goal demonstrations from the Hub
dataset `HuggingFaceVLA/libero` (only the 66 of 377 files that hold Goal episodes, about 6.4 GB; `--per-task 20`
halves it) and caches every frame at 64 x 64 as NumPy arrays under `data/minivla/` (about 1.2 GB):

```bash
python3 code/data/prepare_libero_goal.py
```

## Setup

From the repository root: `make setup` (creates `.venv/` with `uv`—CUDA 12.6 PyTorch on Linux), then activate it with
`source .venv/bin/activate` (or prefix commands with `uv run`) before running any chapter script or test. Folder names
`ch08`–`ch23` match the chapter filenames and `src/minivla/chNN.py` modules (while the rendered HTML sidebar numbers
chapters sequentially from 1). The chapter notebooks are in [`notebooks/`](../notebooks); `make notebooks` regenerates
them from the book.
