# behavior-vla-from-first-principles

An executable, provenance-first course for understanding and reproducing the **1st-place solution of the
2025 BEHAVIOR Challenge** (Larchenko, Zarin, Karnatak; [code](https://github.com/IliaLarchenko/behavior-1k-solution),
[paper](https://arxiv.org/abs/2512.06951)).

> The headline "26%" is **q_score** (partial goal completion). Binary task success was 0.112 public / 0.124 private.

Start with [the reading roadmap](book/roadmap.qmd) and [Chapter 00](notebooks/foundations/00-reproducibility.ipynb). After setup, run `.venv/bin/jupyter lab notebooks` from the repository root. Open the notebook in its curriculum folder and select **Restart Kernel and Run All Cells**. Each rendered chapter also links to its notebook. Keep a downloaded copy in the same repository folder so figures and exercises resolve.

## Build a policy in five notebooks

Open [Lab 1](notebooks/reproduction/41-build-action-contract.ipynb), then follow the notebooks in order through conditioning, rolling execution, official metric logic and the reproduction capstone. The default labs run in the repository’s CPU environment with synthetic fixtures and saved historical evidence. Each lab can be restarted independently.

The [VLA workshop](notebooks/vla/46-vla-camera-adapter.ipynb) adds 18 CPU labs covering camera preprocessing through evaluation. Two exercises run locally included, licence-checked implementations from openpi and LeRobot. The [fine-tuning lab](notebooks/vla/60-vla-adaptation-freeze.ipynb) also includes the official ACT and SmolVLA training notebooks as optional GPU exercises. See [third-party notices](THIRD_PARTY_NOTICES.md).

## Quick start
```bash
make setup            # uv env: Python 3.12, NumPy, CPU PyTorch, Jupyter
make doctor           # read-only hardware probe -> reports/hardware_profile.md
make freeze           # clone the winning repo at the pinned commit (into historical/upstream, git-ignored)
make fetch-normstats  # one 18 MB real asset (checkpoint_2 norm_stats.json), sha256-checked
make test             # Tier 0 CPU tests      (make test-slow: execute notebooks)
make book             # Quarto book -> book/_site/index.html
make book-check       # verify rendered chapter, exercise, evidence, and download links
make dashboard        # provenance dashboard -> artifacts/tables/provenance_dashboard.html
```

## Two tracks, never mixed
* **Track A, educational** (`src/behavior_course`, `notebooks/`, `exercises/`, `book/`): small, readable NumPy/PyTorch re-implementations, each labelled `TOY_ANALOGUE` where applicable.
* **Track B, historical** (`historical/`): the authors' JAX/openpi code at pinned commits. It needs a two-environment stack (Python 3.11 policy server + Python 3.10 Isaac Sim 4.5 client). Saved checkpoint and rollout records are included. Live reproduction needs the separate historical stack.

## Where the evidence lives
| File | What |
|---|---|
| `research/claims.yaml` | every technical claim with status, transcript time, paper section, pinned permalink |
| `research/traceability.csv` | claim → lesson → code → test matrix |
| `research/contradictions.md` | documented disagreements between transcript, paper and code |
| `research/snapshots/` | frozen commit hashes and upstream drift |
| `research/sources.yaml` | source registry with licences |
| `research/video_chapter_map.md` | video chapters → modules → claims |
| `STATUS.md` | current state, blockers, next task |

## Status
The course covers Modules 00–63. Module 26 is taught in Chapter 27. Checkpoints 2 and 4 passed dummy inference. Saved BEHAVIOR rollouts show a render fault and zero final scores. The LIBERO reference run scored 384/400. See the [roadmap](book/roadmap.qmd) for evidence and open evaluation gates.

Licence: Apache-2.0 for this repository's original material. See `THIRD_PARTY_NOTICES.md` for upstream components.
