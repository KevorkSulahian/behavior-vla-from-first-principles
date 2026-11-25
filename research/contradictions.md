# Contradiction ledger

Each entry describes every version of a disputed fact. **Resolution rule:** the executable code at the
pinned commits is "what actually ran"; the other versions are kept as documentation variants.
Machine-readable twins: claims with `status: CONFLICT` in `claims.yaml`.

Pins: solution `ca556f74`, BEHAVIOR-1K `684a8305`, openpi (wensi-ai fork) `01177e02`,
paper arXiv 2512.06951**v2**, checkpoints HF `89545bc1`.

| # | Topic | Transcript | Paper (v2) | Code / checkpoint (what ran) | Claim |
|---|---|---|---|---|---|
| 1 | **Correlation matrix size** | 690 = 30×23 (29:48) | 690×690 (§5.1, Fig. 5) | 960×960: actions padded to 32 dims *before* the correlation is computed. The pad block is exact identity. Dim 6 has zero variance, so it is also identity. The non-trivial subspace is **30×22 = 660**. | C-CORR-001 |
| 2 | **Inpainting index sets** | "first four steps" | \|O\|=92, \|U\|=598 (§7.1.2) | \|O\|=4×32=128, \|U\|=832 (padded). This is equivalent to 92/598 on the real dims because the padding is block-identity. | C-INP-002 |
| 3 | **"Soft" inpainting** | "we don't force them to match" (61:03) | Hard constraint on O during each active step. "Soft" means it stops when t ≤ 0.3 (§7.1.3) | Same as the paper, plus an undocumented rule: propagation is skipped if max\|δ_U\| > 1.0 | C-INP-003 |
| 4 | **Per-timestamp normalization scope** | Per-timestamp stats for each step (15:15) | "velocities and gripper positions are excluded" (§4.5.2) | Applied to **all** dims (`NormalizeWithPerTimestamp`). Those dims are absolute, not delta, so their per-t stats are nearly flat. Whether that is "equivalent" is an open measurement (WP2). | C-ACT-003 |
| 5 | **Normalization attribution** | Russ Tedrake presentation (15:48) | Cites TRI LBM Team, arXiv:2507.05331 [17] | n/a | C-ACT-004 |
| 6 | **Stage tracker** | Start at 0; +1 when next stage is predicted 2 of the last 3 times (24:12–25:02) | + skip/catch-up + rollback (§7.3) | As in the paper. "Skip" (3/3 votes for s+2) advances only **one** stage. Rollback needs 3/3 votes for s−1. History is cleared on every change. Correction rules can also overwrite the stage. | C-STAGE-005 |
| 7 | **Radio rule** | — | Roll back 2 stages "if the final stage is reached without success" (§7.4.2) | If stage == 4, reset to 2 **unconditionally**. There is no success signal. | C-STAGE-006 |
| 8 | **Gripper retry rule** | Reopen if closed but "never closed in the same task at the same stage" (28:42) | Same idea, data-driven wording (§7.4.1) | Static hand-written per-task tables plus a −0.98 closed threshold. The script that derived the tables is not in the repo. | C-GRIP-001 |
| 9 | **Gripper ablation metric** | — | §7.4.1 "doubled our success rate" vs §9.3 "2.2× q-score, 13 tasks × 3 episodes" | n/a | C-GRIP-002 |
| 10 | **Headline metric** | 26% q_score; full success 11–12% (66:48–67:01) | q_score 0.2605/0.2599; binary 0.1120/0.1240 (Table 1) | README / HF card say "success rate" / "final score" | C-METRIC-002 |
| 11 | **Training schedule** | ~2 weeks/epoch on 8×H200, ~1 month (57:39) | 15 days multi-task + ~1 week per group, ~2 epochs (§6.4, §10) | Config: 200,000 steps, cosine 1e-4 → 1e-5 over 20k decay steps. These are defaults, not a log. | C-TRAIN-001 |
| 12 | **Task groups vs checkpoints** | — | 3 groups (best/good/bad) | 4 checkpoints (task 40 alone) | C-TRAIN-002 |
| 13 | **Knowledge insulation** | — | not mentioned | Model default `True`; shipped training config `False` | C-LOSS-002 |
| 14 | **OpenPI identity** | — | "Pi0.5 / openpi" | Submodule is the **wensi-ai/openpi** fork (`behavior` branch) | C-SRC-002 |
| 15 | **Dataset sizes** | — | — | HF usedStorage: 2.07 TB / 248 GB vs report's 1.95 TB / 260 GB | C-DATA-002 |

## Items the report flagged that are now resolved (not conflicts)

* **Time convention**: t=1 is noise and t=0 is data, with x_t = t·ε + (1−t)·a. Paper §3.3 and the code agree. The code comments that this is *opposite* to the π0 paper (C-FLOW-001).
* **FAST loss weight**: the class default is 0.1 and the shipped config uses 0.05. The paper says it was "reduced from 0.1". These are consistent (C-LOSS-001).
* **Stage labels**: the paper is ambiguous (§4.2.1 vs §6.1). The code is unambiguous: equal-time split of each episode (C-STAGE-002).
* **Stage classifier input**: the transcript says images + task. The code reads the VLM output at the *base task token*, which sits in the same attention block as the images. Stage and state tokens come later and cannot leak into it (C-STAGE-003, C-MASK-001).
* **Task IDs**: radio = 0 (checkpoint 2) and popcorn = 40 (checkpoint 4), read from pinned BEHAVIOR code (C-ENV-004/005).

## Added during Work Packages 2–4

| # | Topic | Documented | Observed today | Claim |
|---|---|---|---|---|
| 16 | **Policy env reproducibility** | `bash setup_remote.sh` / `uv sync` (no lock file shipped) | Nov 2026 resolution breaks the import (`chex` missing). Fixed by resolving with `--exclude-newer 2025-12-01` | C-ENV-007 |
| 17 | **Simulator env reproducibility** | `./setup.sh --new-env --omnigibson --bddl --joylo --eval --dataset` | Mixed numpy 1.26/2.2 install breaks scipy. Fixed by time-pinned re-resolution | C-SIM-003 |
| 18 | **Baseline list** | report: "ACT, Diffusion Policy, BC-RNN, WB-VIMA, OpenVLA, π0" | source adds 3D Diffusion Policy and names OpenVLA-**OFT** | C-BASE-001 |
| 19 | **q_score definition** | docs: satisfied/total (evaluation.md L173–175); paper §8.2.1 | code: success→1, else max over groundings of *newly* satisfied/total (task_metric.py L30–45) | C-METRIC-004 |
| 20 | **Windows-native simulator** | docs: Windows 10+ supported (setup.ps1) | Isaac Sim 4.5 crashes on driver 621.40: MSVCP140 14.29 clash (fixed with preload), then rtx.scenedb fault (start-up fixed with driver 572.83) | C-SIM-005 |
| 21 | **Camera observations** | authors: policy sees complete renders (training data; 80–90% popcorn success) | here: ~50% of frames lose opaque geometry under RTX Real-Time on Windows; PathTracing is clean but 0.18 fps | C-SIM-006 |
