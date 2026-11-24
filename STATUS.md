# STATUS — 2026-11-25 (end of Work Package 1)

## Completed (each item tested where testable)
| # | WP1 item | Status | Evidence |
|---|---|---|---|
| 1 | Repository skeleton | DONE | tree per brief; `pyproject.toml`, `uv.lock`, `Makefile`, CI, pre-commit |
| 2 | Source registry | DONE | `research/sources.yaml` (12 core sources + 13 related works registered; related works marked VERIFY) |
| 3 | Freeze historical git revisions | DONE | `research/snapshots/2025-solution-version.txt`, `tests/regression/test_pins.py` |
| 4 | Contradiction ledger | DONE | `research/contradictions.md` (15 entries), 14 CONFLICT claims |
| 5 | Licences | PARTIAL | `THIRD_PARTY_NOTICES.md`. Gemma terms, Isaac Sim EULA, and BEHAVIOR assets are **not yet reviewed** (C-LIC-001 UNVERIFIED) |
| 6 | Setup script inspected safely | DONE | `historical/verification/setup_remote_audit.md` (not executed) |
| 7 | Hardware doctor | DONE | `make doctor` → `reports/hardware_profile.md` |
| 8 | Prerequisite graph | DONE | `book/prerequisite_graph.qmd` (Mermaid) |
| 9 | Modules 00–06 | DONE | `book/chapters/00–06` (25 lesson sections each), `notebooks/`, `exercises/` (starter/hints/solutions/tests) |
| 10 | CPU test suite | DONE | `make test`: 66 passed. `make test-slow`: 7 notebooks execute. `make lint`: clean |
| 11 | Quarto site | DONE | `make book` renders 13 pages, no cell errors |
| 12 | STATUS.md | DONE | this file |

Extras: provenance dashboard (`make dashboard`), 7 scripted figures plus `artifacts/figures/MANIFEST.yaml` (caption, alt text, provenance, data label),
one real asset verified (checkpoint_2 `norm_stats.json`).

## Claim registry
60 claims: 30 VERIFIED_CODE, 14 CONFLICT, 8 VERIFIED_PRIMARY_DOC, 4 VERIFIED_CHECKPOINT, 1 VERIFIED_TRANSCRIPT, 2 TOY_ANALOGUE, 1 UNVERIFIED.

## Currently working on
Nothing in progress. WP1 is closed.

## Blockers / approvals pending
See `research/blockers/2026-11-25-wp4-approvals.md`:
1. One checkpoint download, **12.646 GB** (gate > 5 GB).
2. Historical JAX env (Python 3.11) and simulator env (Python 3.10, Isaac Sim 4.5.0). Sizes still to be measured.
3. Docker + NVIDIA container toolkit absent. Installing them is system-level.
4. Datasets: 248 GB / 2.07 TB. Not needed until later modules.

## Next exact task
WP2, CPU-only, no approvals needed: Module 07 (calculus/optimisation), then Module 10 (flow matching, 1-D → 2-D → action chunk),
then Module 17 Part 1 (the 0.9999 synthetic shortcut), using the real 690-D matrix already on disk for Part 4.

## Commands to resume
```bash
cd ~/behavior-vla-from-first-principles
make setup && make freeze && make fetch-normstats
make test && make test-slow && make book
```

## No-silent-skips register (brief items not done in WP1)
| Item | Status | Reason |
|---|---|---|
| Modules 07–36 | DEFERRED_WITH_REASON | scheduled WP2–WP6 |
| Project-site blog page | DEFERRED_WITH_REASON | registered, not yet read |
| Related-work URLs (π0, π0.5, FAST, FM, RTC, DOT, SmolVLA, GR00T) | PARTIAL | registered; URLs from memory are marked VERIFY |
| Tedrake seminar timestamp | BLOCKED | recording not accessed (C-ACT-004) |
| Animations | DEFERRED_WITH_REASON | plotly slider animations embedded in book; MP4/GIF only if needed later |
| `optional-gpu.yml` tests | OPTIONAL | no GPU tests exist yet |
| GPU PyTorch for Track A | DEFERRED_WITH_REASON | CPU sufficient for M00–M06 |
