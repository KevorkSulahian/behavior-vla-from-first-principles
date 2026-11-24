# Reproduction status (2026-11-25)

## Gates
| Gate | Meaning | Status | Evidence |
|---|---|---|---|
| A — Provenance | all core claims mapped | **PASS** (60 claims, 0 schema problems, 100% in traceability) | `tests/unit/test_provenance.py` |
| B — Foundations | prerequisite lessons render + tests pass | **PARTIAL**: M00–M06 render and pass. M07+ not written | `make book`, `make test`, `make test-slow` |
| C — Algorithms | FM, attention, System 2, correlated noise, inpainting toys | NOT STARTED (WP2/3) | — |
| D — Historical env | pinned imports + simulator smoke | BLOCKED (approval; container tooling absent) | `research/blockers/2026-11-25-wp4-approvals.md` |
| E — Checkpoint | one checkpoint loads | BLOCKED (12.65 GB, needs approval) | `models/manifests/` |
| F — Closed loop | one simulator episode | BLOCKED (D, E) | — |
| G — Metric | official vs independent q_score agree | NOT STARTED | — |
| H — Small reproduction | ≥ 2 tasks run | BLOCKED | — |
| I — Ablation | one paired ablation | NOT STARTED | — |
| J — Course | all lessons complete | PARTIAL (7 / 36 modules) | — |

## Verified historical facts (highlights)
* Pins: solution `ca556f74`, BEHAVIOR-1K `684a8305`, openpi **wensi-ai fork** `01177e02`.
* Radio = task 0 → checkpoint_2. Popcorn = task 40 → checkpoint_4 (alone).
* The real correlation matrix is 960×960 (padded). The non-trivial subspace is 660 (dim 6 is constant). Unshrunk λ_min ≈ 1e-6.
* The stage tracker's "skip" advances by one stage only. Rollback needs a unanimous 3/3 vote.
* The two-environment historical stack is Python 3.11 policy + Python 3.10 Isaac Sim 4.5.0 (C-SIM-001).

## Nothing below has been run
Historical policy server, simulator, checkpoint inference, rollouts, evaluation. No results exist. None are claimed.
