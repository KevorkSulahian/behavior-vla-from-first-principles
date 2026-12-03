# Ablations (2026-12-04)

Every ablation needs an experiment card (`experiments/cards/TEMPLATE.md`) before it runs.

| Where | What | Status |
|---|---|---|
| Toy (CPU) | exp17b correlated noise and β, exp19 multi-sample FM, exp22 correlation propagation | done; chapters 17, 19, 22, 33 |
| LIBERO (SmolVLA, Phase 2) | A3 baseline (seeds 1000 and 2000) against B1, B3, B4, B6, B7, B8, B9, C3, D1; 100 matched episodes per suite, McNemar and bootstrap, Holm across all twenty comparisons | done; chapters 33 and 38 |
| BEHAVIOR | eval tricks on vs off, same checkpoint and instances | wired up, blocked by render dropouts (C-SIM-006) |
