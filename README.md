# behavior-vla-from-first-principles

An executable, provenance-first book for **building a Vision-Language-Action (VLA) policy from scratch** and reproducing the **1st-place solution of the 2025 BEHAVIOR Challenge** (Larchenko, Zarin, Karnatak; [code](https://github.com/IliaLarchenko/behavior-1k-solution), [paper](https://arxiv.org/abs/2512.06951)).

> The 2025 BEHAVIOR Challenge winning team reported a headline leaderboard score of **26%**, which is **q_score** (partial goal completion). Binary task success was 0.112 public / 0.124 private.

## Build MiniVLA from scratch (`src/minivla/` & `code/ch08`–`ch23`)

Across Part II of the book (module IDs `08–23`, rendered sequentially in the book sidebar), you build **MiniVLA**—a 1.5M-parameter two-stream VLM + flow-matching action expert—one chapter at a time, in the style of Raschka's *LLMs-from-scratch*:

* Every chapter's exported code cells are compiled into `src/minivla/chNN.py` (`python3 scripts/export_code.py --check` in CI).
* Every chapter has a standalone script, CPU unit tests, and executed exercise solutions in [`code/`](code/README.md).
* Trained from scratch on LIBERO-Goal demonstrations (~26 min on a single GPU) and evaluated in closed loop in the LIBERO simulator, MiniVLA reaches **76% task success** (82% with 1.25× action compression).

Standard math/ML prerequisites (linear algebra, Gaussians, Cholesky, backprop, vanilla transformers, flow matching) are linked to the best external books, blogs, and videos in [`book/prerequisites.qmd`](book/prerequisites.qmd) rather than re-explained here.

## Quick start
```bash
make setup                                          # uv env (.venv): Python 3.12, NumPy, PyTorch (CUDA 12.6 on Linux), Jupyter
source .venv/bin/activate                           # or prefix commands with `uv run`
make test                                           # Tier 0 CPU tests + MiniVLA unit tests
make book                                           # Render Quarto book -> book/_site/index.html
make book-check                                     # Verify notebook coverage and local links
python3 code/data/prepare_libero_goal.py            # Cache LIBERO-Goal at 64x64 (once, for MiniVLA training)
python3 code/ch10/train_minivla.py                  # Train MiniVLA checkpoint (~26 min on GPU; add --device cpu to smoke-test)
make code                                           # Export src/minivla from chapters + rebuild code/chNN notebooks
```

## Two tracks, never mixed
* **Track A, educational** (`src/minivla/`, `code/chNN/`, `src/behavior_course/`, `notebooks/`, `book/`): clean PyTorch implementations built from scratch and tested in CI.
* **Track B, historical** (`historical/`): the authors' JAX/openpi code at pinned commits (Python 3.11 policy server + Python 3.10 Isaac Sim 4.5 client). Saved checkpoint fingerprints and rollout records are included.

## Where the evidence lives
| File | What |
|---|---|
| `book/roadmap.qmd` | 4-part book overview and chapter status |
| `book/prerequisites.qmd` | Curated external prerequisites + 5 VLA numerical traps |
| `code/README.md` | Index of all MiniVLA chapters, scripts, tests, and solutions |
| `research/claims.yaml` | Technical claims with status, paper section, and pinned permalinks |
| `research/contradictions.md` | Documented disagreements between talk, paper, and code |
| `STATUS.md` | Detailed engineering log and experiment results |

Licence: Apache-2.0 for this repository's original material. See `THIRD_PARTY_NOTICES.md` for upstream components.
