# Chapter 13: Task embeddings

The chapter asks whether the trained MiniVLA reads its instruction, on LIBERO-Goal, where all ten tasks share one
kitchen. Swapping in another task's instruction makes the policy worse than predicting the average action (error 1.09
against 0.32 with the right words), at every stage of the episode; with no instruction it hedges (0.79). It also adds
PiBehavior's alternative, one learned task embedding in place of the words.

### Main chapter code

- [book chapter](../../book/chapters/13-task-embeddings.qmd) and its notebook
  [`notebooks/data/13-task-embeddings.ipynb`](../../notebooks/data/13-task-embeddings.ipynb)
- [`src/minivla/ch13.py`](../../src/minivla/ch13.py): `chunk_error_given_instruction`, `MiniVLATaskID`
- [`exercise-solutions.ipynb`](exercise-solutions.ipynb): words against a task id, and sentences the model has never
  seen (it reads which words are present, hardly their order)

### Optional code

- [`instruction_probe.py`](instruction_probe.py): the intervention on the chapter 10 checkpoint; writes
  [`artifacts/minivla/ch13_instruction.json`](../../artifacts/minivla/ch13_instruction.json), which the chapter reads
- [`test_ch13.py`](test_ch13.py): tests (`pytest code/ch13`)
