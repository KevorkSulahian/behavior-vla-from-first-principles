# Chapter 18: Mixed-layer KV-cache attention

The chapter adds PiBehavior's identity-initialised layer mixer to MiniVLA's four-layer prefix cache (an exact no-op at
initialisation, 1,056 parameters) and trains MiniVLA with and without it, paired, two seeds, 3,000 steps. The mixer
stays within a few percent of the identity and the held-out error does not improve; its largest learned read is the
first action layer reading keys from the last VLM layer, the same place as in the released BEHAVIOR checkpoint, with a
sign that differs between seeds.

### Main chapter code

- [book chapter](../../book/chapters/18-mixed-layer-kv.qmd) and its notebook
  [`notebooks/flow_matching/18-mixed-layer-kv.ipynb`](../../notebooks/flow_matching/18-mixed-layer-kv.ipynb)
- [`src/minivla/ch18.py`](../../src/minivla/ch18.py): `KVMix`, `MiniVLAKVMix`
- [`exercise-solutions.ipynb`](exercise-solutions.ipynb): fine-tuning the chapter 10 checkpoint with the mixer (it
  stays at the identity) and an eight-layer MiniVLA (it moves further, toward later VLM layers, with no gain)

### Optional code

- [`kv_mix.py`](kv_mix.py): the four paired runs; writes [`artifacts/minivla/ch18_kvmix.json`](../../artifacts/minivla/ch18_kvmix.json),
  which the chapter reads
- [`test_ch18.py`](test_ch18.py): tests (`pytest code/ch18`)
