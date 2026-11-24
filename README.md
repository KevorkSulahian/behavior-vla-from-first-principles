# behavior-vla-from-first-principles

An executable, provenance-first course for understanding and reproducing the **1st-place solution of the
2025 BEHAVIOR Challenge** (Larchenko, Zarin, Karnatak; [code](https://github.com/IliaLarchenko/behavior-1k-solution),
[paper](https://arxiv.org/abs/2512.06951)).

> The headline "26%" is **q_score** (partial goal completion). Binary task success was 0.112 public / 0.124 private.

## Quick start
```bash
make setup            # uv env: Python 3.12, NumPy, CPU PyTorch, Jupyter
make doctor           # read-only hardware probe -> reports/hardware_profile.md
make freeze           # clone the winning repo at the pinned commit (into historical/upstream, git-ignored)
make fetch-normstats  # one 18 MB real asset (checkpoint_2 norm_stats.json), sha256-checked
make test             # Tier 0 CPU tests      (make test-slow: execute notebooks)
make book             # Quarto book -> book/_site/index.html
make dashboard        # provenance dashboard -> artifacts/tables/provenance_dashboard.html
```

## Two tracks, never mixed
* **Track A, educational** (`src/behavior_course`, `notebooks/`, `exercises/`, `book/`): small, readable NumPy/PyTorch re-implementations, each labelled `TOY_ANALOGUE` where applicable.
* **Track B, historical** (`historical/`): the authors' JAX/openpi code at pinned commits. It needs a two-environment stack (Python 3.11 policy server + Python 3.10 Isaac Sim 4.5 client). **Not installed yet. It is approval-gated.**

## Where the evidence lives
| File | What |
|---|---|
| `research/claims.yaml` | every technical claim with status, transcript time, paper section, pinned permalink |
| `research/traceability.csv` | claim → lesson → code → test matrix |
| `research/contradictions.md` | 15 documented disagreements between transcript, paper and code |
| `research/snapshots/` | frozen commit hashes and upstream drift |
| `research/sources.yaml` | source registry with licences |
| `research/video_chapter_map.md` | video chapters → modules → claims |
| `STATUS.md` | current state, blockers, next task |

## Status
Work Package 1 is complete: Phase 0 evidence freeze and Modules 00–06. See `STATUS.md`.

Licence: Apache-2.0 for this repository's original material. See `THIRD_PARTY_NOTICES.md` for upstream components.
