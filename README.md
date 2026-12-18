# behavior-vla-from-first-principles

An executable, provenance-first book for **building a Vision-Language-Action (VLA) policy from scratch** and reproducing the **1st-place solution of the 2025 BEHAVIOR Challenge** (Larchenko, Zarin, Karnatak; [code](https://github.com/IliaLarchenko/behavior-1k-solution), [paper](https://arxiv.org/abs/2512.06951)).

> The 2025 BEHAVIOR Challenge winning team reported a headline leaderboard score of **26%**, which is **q_score** (partial goal completion). Binary task success was 0.112 public / 0.124 private.

## Research paper: *Residual Washout in Time-Unconditional Flow-Matching VLAs*

We evaluated GeCO's residual uncertainty score against standard flow matching (FM) across three orders of magnitude in parameters—**MiniVLA (1.5M)**, **SmolVLA (450M)**, and **$\pi_{0.5}$ (4.1B, 430M trainable action expert)**—in a pre-registered LIBERO study (`research/preregistration-early-warning.md`):

* **Residual washout & free `$r_1$` recovery:** On 400 new $\pi_{0.5}$ LIBERO-Long test episodes per method, GeCO's final residual $r_K$ washes out to chance (`0.51 [0.42, 0.60]` within-task failure AUROC), while the first-update residual $r_1 = \|f_\theta(x_1, o)\|_2$ recovers within-task warning (`0.65 [0.56, 0.73]`; paired $r_1 - r_K = +0.14\;[+0.03, +0.25]$), matching the FM loss (`0.64`) at zero extra compute. As an out-of-sample online alarm, $r_1$ keeps `97.5%` of successes and saves `40%` of failing steps vs. `13%` for a timer (`35%` vs. `9%` for a task-only prior on tasks that sometimes succeed).
* **Evaluation protocol & honest negatives:** Pooling across tasks lets a task-only prior score `0.81`, and whole-episode OOD scores inflate via episode length. Under the pre-registered within-task, fixed-horizon, out-of-sample protocol: GeCO's earlier $\pi_{0.5}$ control gain does not replicate (`+0.5 pts [-5.3, +6.3]`), GeCO loses `-42.0 pts` on SmolVLA LIBERO-Object, $\pi_{0.5}$'s residual is inverted on fixed-horizon OOD (`0.42`), SmolVLA within-task warning is inconclusive (`0.52`), and MiniVLA-to-SmolVLA escalation helps (`+5.6 pts`) but no more than random timing (`-1.2 pts [-5.4, +3.0]`, $p = 0.71$).
* **Paper & reproducibility:** Compiled preprint [`paper/arxiv/main.pdf`](paper/arxiv/main.pdf) · single-source LaTeX [`paper/body.tex`](paper/body.tex) · figure/macro generator [`paper/make_paper_figures.py`](paper/make_paper_figures.py) · pre-registration [`research/preregistration-early-warning.md`](research/preregistration-early-warning.md) · analysis [`experiments/prereg_early_warning/analyse.py`](experiments/prereg_early_warning/analyse.py) · results [`artifacts/prereg_early_warning/results.json`](artifacts/prereg_early_warning/results.json) · companion book chapter [`book/chapters/42-residual-washout-early-warning.qmd`](book/chapters/42-residual-washout-early-warning.qmd).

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
| `paper/` | Single-source manuscript (`body.tex`, `arxiv/main.pdf`, `tmlr/main.pdf`, auto-generated `generated/numbers.tex` & `figures/`) |
| `research/preregistration-early-warning.md` | Pre-registration (and Amendments 1–2) for the early-warning re-test; analysis in `experiments/prereg_early_warning/analyse.py` |
| `book/roadmap.qmd` | 4-part book overview and chapter status |
| `book/prerequisites.qmd` | Curated external prerequisites + 5 VLA numerical traps |
| `code/README.md` | Index of all MiniVLA chapters, scripts, tests, and solutions |
| `research/claims.yaml` | Technical claims with status, paper section, and pinned permalinks |
| `research/contradictions.md` | Documented disagreements between talk, paper, and code |
| `STATUS.md` | Detailed engineering log and experiment results |

Licence: Apache-2.0 for this repository's original material. See `THIRD_PARTY_NOTICES.md` for upstream components.
