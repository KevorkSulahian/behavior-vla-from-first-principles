# Reproduction status (2026-12-04)

## Gates
| Gate | Meaning | Status | Evidence |
|---|---|---|---|
| A — Provenance | all core claims mapped | **PASS** | `tests/unit/test_provenance.py` |
| B — Foundations | prerequisite lessons render + tests pass | **PASS** (chapters 00-23 render; `make test`, `make test-slow`) | CI job tier0 |
| C — Algorithms | FM, attention, System 2, correlated noise, inpainting toys | **PASS** (toy experiments exp17-23, parity tests against the original source) | chapters 10-23, `experiments/results/exp*` |
| D — Historical env | pinned imports + simulator smoke | **PASS** (policy env in WSL; Isaac Sim 4.5 natively on Windows, driver 572.83) | `simulator/smoke/` |
| E — Checkpoint | one checkpoint loads | **PASS** (checkpoints 2 and 4, sha256-verified, dummy inference) | `models/manifests/`, chapter 24 |
| F — Closed loop | one simulator episode | **PASS, technical** (official-protocol episodes run end to end) | `experiments/results/rollout_*official*` |
| G — Metric | official vs independent q_score agree | **PASS** (parity test against the official TaskMetric) | `tests/`, chapter 31 |
| H — Small reproduction | ≥ 2 tasks run | **OPEN.** Radio and popcorn ran; every episode scores q = 0 because of render dropouts on this laptop (C-SIM-006). Needs a Linux GPU host | chapters 25, 27, 28 |
| I — Ablation | one paired ablation | **PASS on LIBERO, not on BEHAVIOR.** Phase 2: nine paired comparisons against the A3 baseline on matched episodes, plus a second baseline seed | chapter 38 |
| J — Course | all lessons complete | **PASS** (chapters 00-64) | `make book` |

## Verified historical facts (highlights)
* Pins: solution `ca556f74`, BEHAVIOR-1K `684a8305`, openpi **wensi-ai fork** `01177e02`.
* Radio = task 0 → checkpoint_2. Popcorn = task 40 → checkpoint_4 (alone).
* The real correlation matrix is 960×960 (padded). The non-trivial subspace is 660 (dim 6 is constant). Unshrunk λ_min ≈ 1e-6.
* The stage tracker's "skip" advances by one stage only. Rollback needs a unanimous 3/3 vote.
* The two-environment historical stack is Python 3.11 policy + Python 3.10 Isaac Sim 4.5.0 (C-SIM-001).

## What has been run
* Historical policy server + simulator, official protocol: 3 episodes (radio ×2, popcorn ×1), all q = 0 (C-SIM-006).
* π0.5 on LIBERO (`pi05_libero`, base model, not PiBehavior): 384/400 = 96.0% (published 96.85%).
* SmolVLA on LIBERO, Phase 2 (A3 two seeds, B1, B3, B4, B6-B9, C3, D1) and the GeCO reproduction (G0-G3, seed-2000 pair).
