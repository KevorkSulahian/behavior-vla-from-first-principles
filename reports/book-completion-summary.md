# Book completion summary

**Date:** 2026-11-26 · **Scope:** the 40 configured chapters (Modules 00–40; Module 26 is taught in Chapter 27, Module 29b is Chapter 29) plus front and back matter. Tracks section E of `reports/book-improvement-checklist.md`.

## What was executed

| Check | Command | Result |
|---|---|---|
| Fresh environment | `uv sync --frozen` | created and used for the notebook run |
| Book render and notebook regeneration | `make book` | 47/47 pages rendered, 40 notebooks regenerated, no unresolved cross-references |
| Unit, property, regression and exercise tests | `make test` | 163 passed |
| Notebooks from fresh kernels (default CPU path) | `make test-slow` | 40 passed |
| Notebook coverage, local links and downloads | `make book-check` | 40 of 40 chapters have notebooks; all local links and downloads resolve |
| Rendered layout | headless Chromium over every chapter page | no horizontal overflow at 390 px or 1200 px; no broken images |

`make lint` reports 19 pre-existing findings in `scripts/figs_extra.py`, `scripts/diagnostics/render_dropout.py`, `scripts/make_figures.py`, `scripts/restructure_chapters.py` and `src/behavior_course/viz/__init__.py`. None of these files was changed by this work, and the findings are style issues (`zip()` without `strict=`, unused loop variables, import order). They are left for a separate cleanup.

## What was inspected from saved evidence

The historical chapters (24–36) run from checked-in records, not live simulation:

- checkpoint manifests and dummy-inference smoke records for checkpoints 2 and 4 (Chapter 24);
- simulator diagnostics and the render-dropout measurements behind C-SIM-006 (Chapters 25, 27);
- stage logs, goal traces and episode metrics for the radio and popcorn rollouts (Chapter 28). The camera measurements were checked against the local original videos; the printed values and figures remain usable without them;
- LIBERO trial records for π0.5 (`pi05_libero`, base model, not PiBehavior): 384/400 = 96.0% against 96.85% published (Chapter 29);
- saved toy ablations exp18/19/22/23 (Chapters 18–23, 33).

Pilot answer checks: perfectly correlated coordinates leave zero residual variance at the second Cholesky pivot, and identity shrinkage restores it (06); the asymmetric mix maps [10, 20, 30] to [30, 20, 30] and its transpose gives [0, 20, 40] (18); the first flagged head-camera frames are 0 (radio 242) and 1 (popcorn 59), with first stage advances at wrapper steps 60 and 2220 and zero terminal scores (28).

## Back matter reconciled

- **Roadmap:** reading path from Chapter 00; Modules 26 and 29 are folded into Chapter 27; Chapter 29 is Module 29b; module IDs and sidebar numbers are explained.
- **Glossary:** new terms used by the finished chapters, each linked to its chapter: covariate shift, mixed-layer KV, committed prefix, grounding, privileged input, Wilson interval, representation collapse.
- **Prerequisite graph:** the R1Pro node points to M27 instead of the retired M26; the evidence-lab order is stated.
- **Troubleshooting:** a CPU-only entry replaces the obsolete `setup-gpu` hint; instructions for running a downloaded notebook were added.

## Live experiments that remain open

| Item | Gate | Blocker |
|---|---|---|
| Renderer-valid BEHAVIOR trials and success numbers | H | C-SIM-006 render dropout on this laptop; needs a Linux GPU host |
| Paired closed-loop ablation on BEHAVIOR | I | same renderer requirement |
| Full-scale PiBehavior retraining | — | 8×H200 for weeks; disabled by default |
| Phase 2 class trainings (Chapters 37–40) | — | 9 of 10 smoke runs pass; C5 (batch 8) untested |
| World-model / LeWAM extension (Chapter 36) | J | locked by design until its gate checklist passes |

## Still pending

Reader pilots B1–B4. The pilot answers have been verified technically, but no reader has attempted the pilots yet, so the B items stay unchecked.
