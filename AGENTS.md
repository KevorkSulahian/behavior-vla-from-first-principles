# AGENTS.md: guide for coding agents working in this repository

This repository is an executable book that teaches vision-language-action (VLA) robot policies from first
principles and reproduces the 1st-place solution of the 2025 BEHAVIOR Challenge. Readers follow the book in
`book/` and run its code; many of them do so through a coding agent. This file tells that agent where things are
and which conventions to keep. `README.md` has the reader-facing overview; `STATUS.md` has the current state.

## Layout

| Path | What |
|---|---|
| `book/chapters/NN-*.qmd` | the book (Quarto). Numbers and figures are **computed at render** from files in the repo, never typed in |
| `notebooks/<part>/NN-*.ipynb` | one notebook per chapter, generated from the chapter by `scripts/build_notebooks.py` (`make notebooks`); edit the chapter, not the notebook |
| `src/behavior_course/` | Track A: small, readable re-implementations used by the book (`metrics/`, `viz/`, `flow/`, ...) |
| `historical/` | Track B: the winning team's code at pinned commits. Never mixed with Track A |
| `experiments/lerobot/` | the GPU experiments on LIBERO with SmolVLA (LeRobot 0.7): `run.py` (one run = train + evaluate), `run_queue.py`, `variants.py` (every model change as a patch), `train_variant.py`, `eval_variant.py`, `modal/app.py` (the same runs on Modal) |
| `experiments/results/phase2/<RUN>_<timestamp>/` | one folder per run (layout below) |
| `src/minivla/` | **generated**: the book's own model, MiniVLA, one module per chapter, exported from the chapters' cells tagged `export` by `scripts/export_code.py`. Never edit by hand |
| `code/chNN/` | per-chapter MiniVLA code (rasbt LLMs-from-scratch style): README, standalone script, `test_chNN.py`, `exercise-solutions.py` -> executed `.ipynb` (`scripts/build_code_notebooks.py`); `code/README.md` indexes them; `code/data/prepare_libero_goal.py` builds the data |
| `data/minivla/`, `artifacts/minivla/` | MiniVLA data cache and checkpoints (git-ignored) / small result files the chapters read (committed) |
| `experiments/prereg_early_warning/` | pre-registered early-warning re-test: `analyse.py` -> `artifacts/prereg_early_warning/results.json`, `run_local.py` |
| `paper/` | single-source research paper (`body.tex`, `arxiv/main.tex`, `tmlr/main.tex`, `make_paper_figures.py` -> `generated/numbers.tex` + `figures/`) |
| `submissions/` | the NeurIPS 2026 reproduction-hackathon Space for GeCO (`build_geco_space.sh`), the static book Space (`build_book_space.sh`), and the other hackathon entries (`geco-explainer/`, `geco-model/` card, `geco-trace/`) |
| `research/` | claims, sources, traceability. `tests/` | unit and notebook tests |

A run folder:

```
run.json                       run id, title, seed, steps, and the exact commands of every phase
train.log                      the full training log (loss every 50 steps: "step:5K ... loss:0.386")
train/checkpoints/<step>/pretrained_model/   model weights + config (git-ignored, large)
eval_<suite>/eval_info.json    per task: successes and video_paths, one entry per episode
eval_<suite>/videos/<suite>_<task>/eval_episode_<k>.mp4   one rollout video per episode (git-ignored)
eval_<suite>/ood_scores.json   (GeCO / FM-score runs) one score per planning call; GeCO runs also every step
```

## Commands

```bash
make setup && make test          # CPU environment and the Tier 0 tests (.venv/bin/python -m pytest -q tests/unit)
make book                        # render the book -> book/_site/index.html (one chapter: quarto render book/chapters/<file>.qmd)
python3 experiments/lerobot/run.py --list          # every run, with what it teaches
python3 experiments/lerobot/run.py A3              # train + evaluate one run on the local GPU (~3 h on a 16 GB laptop GPU)
python3 experiments/lerobot/run.py A3 --smoke      # 20 steps + 1 episode: check the plumbing first
python3 experiments/lerobot/run.py --resume-run <folder>   # continue a stopped run from its last checkpoint
python3 code/data/prepare_libero_goal.py         # MiniVLA: cache LIBERO-Goal at 64x64 (data/minivla/, once)
python3 code/ch10/train_minivla.py               # MiniVLA: train the checkpoint later chapters use (~30 min, GPU)
make code                                        # MiniVLA: export src/minivla from the chapters + rebuild code/chNN notebooks
python3 scripts/export_code.py --check           # MiniVLA: CI check that src/minivla matches the chapters
```

## Rule: after every training run, show the reader what happened

When a reader (or you, on their behalf) finishes a training run, do not stop at a success number. Visualize it,
with the book's own helpers, in the notebook or chapter they are working in. For a LeRobot run folder this is one
call, which does steps 1-4 below (step 5 depends on what the run logs):

```python
from behavior_course.viz.runs import show_run
show_run("experiments/results/phase2/<RUN>_<stamp>", baseline="experiments/results/phase2/A3_<stamp>")
```

For the small CPU trainings inside the labs (chapters 41-63), keep the per-step losses in a list and end with
`behavior_course.viz.lab`: `lab.training_curve({"name": losses})`, then a figure of what the trained model outputs
against its target (`lab.lines`, `lab.bars`, `lab.heatmap`, `lab.paired`). Every lab already does this; copy one
(chapter 42 or 50) when writing a new one.

The steps, for runs of other kinds or for a custom figure:

1. **Training curve**: loss against step from `train.log`, with `behavior_course.viz.runs.loss_curve(folder)`. The
   log prints the step rounded to thousands ("step:5K"), so the helper uses the absolute sample count
   ("smpl:80K") divided by the batch size, and drops the stretch a resumed run replays after a crash.
2. **Success with uncertainty**: per suite, with 95% Wilson intervals (`phase2_table()`), and against the baseline
   with matched episodes (`paired_vs_baseline(folder, baseline)`): a forest plot, not a bare table.
3. **Per-task success heatmap**: from `eval_<suite>/eval_info.json` (`episode_outcomes(folder)`).
4. **Rollouts, including failures**: pick episodes by a stated rule (best success, a typical failure, the most
   surprising case), never by eye; show a frame strip (ffmpeg, as in chapter 64) and, where the page can play it,
   the video. For many episodes, a filterable gallery page (`submissions/episode_gallery.py`).
5. **Any per-step signal the run logs** (OOD scores, stage predictions, gripper events): plot it over the episode
   next to the rollout.

The reference implementation is **the GeCO reproduction chapter, section 8 ("What the runs look like")** in
`book/chapters/41-geco-reproduction.qmd`: forest plot, ROC curves, score distributions, step-by-step curves,
per-task heatmap and a rule-picked rollout gallery. Copy its cells rather than inventing new styles.

Plot style: Plotly with `behavior_course.viz.plotly_template()` and the validated colour order
`behavior_course.viz.SERIES` (fixed order, never cycled; it is checked for colour-blind separation in light and dark
mode). One y-axis per chart, a legend for two or more series, hover labels on every chart.

## Building MiniVLA (chapters 08-23)

The building chapters write one small VLA from scratch, chapter by chapter, and train it on LIBERO-Goal. Progress and
the next chapter to do are at the top of `STATUS.md`.

* **The chapter is the source.** A cell that defines something later chapters reuse is tagged `#| tags: [export]`;
  run `python3 scripts/export_code.py` after editing such a cell, and commit `src/minivla/` with the chapter. Later
  chapters import it (`from minivla.ch10 import train_minivla`), never redefine it.
* **Each rebuilt chapter gets `code/chNN/`** (README, standalone script, tests that run without data, exercise
  solutions built with `python3 scripts/build_code_notebooks.py chNN`) and a row in `code/README.md`.
* **GPU or checkpoint results go through a file.** The chapter's script writes `artifacts/minivla/chNN_*.json`; the
  chapter reads it. Cells that need the LIBERO cache check `default_data_root().exists()` and fall back (CI has no
  data): test with `MINIVLA_DATA=/nonexistent`.
* **Write the explanation after seeing the output.** Several predictions written before running were wrong; every
  number in the prose must be one the page computes or reads.
* **Comparisons are paired:** same seed, batches, noise and times, changing one thing; one seed means say so.

## Conventions

* **Numbers come from files.** Book text may summarise, but every table and figure is computed from run folders or
  `artifacts/` at render. Label measured results REAL and analogues TOY_ANALOGUE.
* **Honest scale.** If a run trains for fewer steps, uses less data or fewer seeds than the work it reproduces, say
  so next to the result. One seed means the interval covers episode noise only.
* **Hyperparameters are chosen without the test set.** Tune on in-distribution or held-out data; report the test
  number once (chapter 64's step-size sweep is the worked example).
* **Track A and Track B never mix.**
* **Git**: the repository is public at https://github.com/KevorkSulahian/behavior-vla-from-first-principles.
  Commit straight to `main` and push; pull with `--rebase` before starting, since more than one agent works here.
  Everything pushed is public: never commit checkpoints, rollout videos, credentials or personal data.

## Hardware and safety

* The usual machine is a laptop GPU under WSL2 (16 GB VRAM, 32 GB RAM) that faults under long loads ("CUDA error:
  unknown error"). Run **one GPU job at a time**; `run.py` resumes from the last checkpoint after a fault. Do not
  start heavy rendering or a second job while a training or evaluation runs.
* Stop the queue after the current job with `touch experiments/results/phase2/STOP`; stop a job now by killing its
  process by PID (a `pkill -f` pattern inside a shell whose own command line contains the pattern kills the shell).
* Evaluation is CPU-bound (MuJoCo), so a low GPU utilisation during evaluation is normal.
* **Modal** (`experiments/lerobot/modal/app.py`): after launching, confirm the job really started (the app shows
  worker tasks and its log or volume advances) before reporting it as running. Long jobs go through the
  fire-and-forget `resume` entrypoint so a dropped laptop connection cannot stop them.

## Publishing

Anything that leaves this machine (a Hugging Face Space, a dataset, a trace) is scrubbed first
(`python3 submissions/scrub.py <dir>`, then `--check`) and published only with the owner's go-ahead.
