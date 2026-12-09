---
title: "Build a VLA From Scratch"
emoji: 🤖
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
short_description: MiniVLA in PyTorch & reproducing PiBehavior (2025 BEHAVIOR 1st place)
tags:
  - robotics
  - vla
  - flow-matching
  - transformers
  - libero
  - behavior-1k
  - book
---

# Build a VLA From Scratch

An executable, from-scratch book for building, understanding, and reproducing modern Vision-Language-Action (VLA) robot policies—anchored by the 1st-place solution of the 2025 BEHAVIOR Challenge (**PiBehavior**).

* **Part I:** The problem, R1Pro robot contract, coordinate frames, and imitation learning.
* **Part II (MiniVLA):** Build a 1.5M-parameter two-stream VLM + flow-matching action expert from scratch in PyTorch (`src/minivla/`, `code/ch08`–`ch23`), trained on LIBERO-Goal and reaching **76% closed-loop task success** (82% with 1.25× action compression).
* **Part III:** Forensic reproduction of PiBehavior's checkpoints, metrics (`q_score` vs. binary success), failure taxonomy, and leakage audit.
* **Part IV:** Model zoo (ACT, Diffusion Policy, SmolVLA, π0.5), paired SmolVLA ablations, JEPA/world-model design, and the GeCO OOD reproduction.
