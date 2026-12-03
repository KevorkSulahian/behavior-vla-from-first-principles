# STATUS: 2026-12-04

The current state is in this first section. Everything below "History" is the dated log kept since 2026-11-25.

## Where the book stands
* **Chapters 00-64 written and rendering** (`make book`). Chapters 00-31, 38 and 64 meet the depth standard
  (`reports/book-improvement-checklist.md`, section F); the 2026-12-04 pass covers 32-40 and adds a summary and
  sources to every lab (41-63).
* **Every lab shows what it computed** (`behavior_course.viz.lab`), and every chapter with a training run shows a
  run report (`behavior_course.viz.runs.show_run`), per the rule in `AGENTS.md`.
* **Tests:** `make test` (unit, property, regression, exercises) and `make test-slow` (every notebook from a fresh
  kernel) run in CI (`.github/workflows/cpu.yml`, job tier0).

## Experiments
| Track | Result | Where |
|---|---|---|
| Historical BEHAVIOR stack | checkpoints 2 and 4 load and infer; the simulator runs on Windows; every episode scores q = 0 because about half the camera frames lose their geometry on this laptop (C-SIM-006). Gate H stays open | chapters 24-28 |
| π0.5 on LIBERO (base model, not PiBehavior) | 384/400 = 96.0% vs 96.85% published | chapter 29 |
| PiBehavior-lite on SmolVLA/LIBERO (Phase 2) | A3 baseline (two seeds), B1, B3, B4, B6, B7, B8, B9, C3, D1 (with and without inpainting): 10k steps, 100 episodes per suite each. The seed gap (5-11 points) is as large as most single additions | chapter 38 |
| GeCO reproduction (NeurIPS 2026 hackathon) | G0-G3 plus the seed-2000 pair: GeCO's OOD score beats the baseline by +0.064 AUROC [+0.033, +0.095] over two seeds, a much smaller margin than the paper's | chapter 64, Space `herooooooooo/repro-generative-control-as-optimization` |

Runs registered but run only as 20-step plumbing checks (class exercises in chapters 37 and 39): A1, A2, B2, B5, C2,
C4, C5.

## Open
* Publishing the agent trace (dataset + `trace.html` in the Space) awaits the owner's go-ahead.
* Hackathon submission form (deadline 2026-12-13) once it opens.
* BEHAVIOR success numbers (Gate H) and a paired ablation on BEHAVIOR itself need a Linux GPU host (C-SIM-006).

## Resume
```bash
make setup && make test && make book
python3 experiments/lerobot/run.py --list      # every run; --resume-run <folder> continues a stopped one
```

---

# History

## 2026-11-25 (end of Work Package 1)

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

---
## UPDATE 2026-11-25 (WP2–WP4 in progress; PAUSED for user's GPU use)
Done since WP1 (all tested): Modules 07–24, 30, 31, 34 written; 25/27/28/32/33/35/36 written as data-driven
chapters (they show only saved results). Library + 121 tests incl. parity against ORIGINAL upstream source
(tracker, attention mask, interpolation, normalisation, correction rules, official TaskMetric q_score).
GPU toy experiments exp17a/17b/18/19/22/23 saved under experiments/results/.
Historical: policy env (py3.11, time-pinned to 2025-12-01 after drift) ✓; checkpoints 2 and 4 downloaded,
sha256-verified, load + dummy inference PASS (≈7 GB VRAM, 0.2–0.3 s/call); real KV coefficients extracted.
Simulator: WSL2 cannot run Isaac Sim (no NVIDIA Vulkan, C-SIM-004) → Windows-native env built in
C:\b1k + %USERPROFILE%\miniforge3 (user-level). Assets (36 GB) extracting to C:\b1k\BEHAVIOR-1K\datasets.
New conflicts: q_score code ≠ docs (C-METRIC-004), dependency drift (C-ENV-007, C-SIM-003).

### Paused (user is gaming — no GPU jobs until resumed)
Next exact steps on resume:
1. Check Windows setup tail error (TypeError in setup_windows_sim_2.log, likely torch-cluster step) and
   `C:\...\behavior\python.exe -c "import omnigibson"`.
2. Run simulator smoke on Windows; then `python3 historical/commands/run_rollout.py --task make_microwave_popcorn --instances 0`.
3. Radio + popcorn small eval (Gate H), paired eval-tricks ablation (Gate I), render book, final report.
Full 50-task eval: ~11.9 M sim steps (~9 days locally); cloud ≈ $330–$850 (RunPod 4090 $0.34–0.89/h) → needs explicit approval (> $50 cap).

## UPDATE 2026-11-25 (resumed) — simulator BLOCKED on this host (C-SIM-005, contradictions #20)
1. Setup "TypeError" was a verify-step artifact (cwd shadowed `bddl`); `import omnigibson` works. Script fixed.
2. Isaac Sim 4.5 on Windows crashed in MSVCP140 14.29 (Kit's bundled copy). Fixed env-locally with
   `simulator/windows/zz_b1k_msvcp_preload.pth` (also added to setup_windows_sim.ps1).
3. It then faults in `rtx.scenedb.plugin.dll` at renderer init, even with bare SimulationApp, multiGpu off,
   d3d12 requested, or a capped instance limit. Most likely cause: driver 621.40 is far newer than the
   drivers Isaac Sim 4.5 was validated on (570-series). Windows→WSL port 8000 forwarding verified OK.
**Needs a user decision:** (a) install an older NVIDIA driver (global change; affects games), or
(b) rent a Linux GPU host (policy + sim together; pilot ≈ a few $), or (c) stop at Gate E.
Gates F/G/H/I remain open until one of these is chosen.

## UPDATE 2026-11-25 (evening): simulator runs; rollouts fail because of RENDER DROPOUTS (C-SIM-006)
* Driver decision made by the user: NVIDIA 572.83 Studio installed. Isaac Sim 4.5 + OmniGibson now start on Windows
  (C-SIM-005 crash resolved). Smoke PASS (`simulator/smoke/sim_smoke_windows_popcorn.log`).
* Gate F (technical): closed-loop official-protocol episodes run end to end (`experiments/results/rollout_*official*`).
* **Gate H: FAILED so far.** 3 episodes, all q = 0 (radio ×2, popcorn ×1).
* **Root cause (diagnosed, not yet fixed):** about 45–48% of camera frames are missing the opaque scene geometry
  (walls, floor, robot grippers vanish; glass and what is seen through it remain). The same rate appears with
  **zero actions and no policy server** (`simulator/smoke/out_windows/turning_on_radio_full_alone`, 286/600 frames),
  so it is not VRAM pressure and not the model. An earlier "robot falls through the floor" reading was WRONG:
  the camera pose is unchanged across dropout frames.
  Detector: `scripts/diagnostics/render_dropout.py`. Figure: `artifacts/figures/render_dropout.png`.
* Ruled out: VRAM contention (sim alone 11.8 GB), turning Fabric off (`--no-flatcache` → GPU crash, camera reads Fabric).
* `serve_b1k.py --record` is broken upstream (`PolicyRecorder.infer()` lacks `initial_actions`). The two
  `*_diag_*` runs died after one model call and are diagnostic-only.
* Visualisation pass: 13 new figures (concepts, real training data, rollouts) in `scripts/figs_extra.py`,
  all 27 figures in MANIFEST.yaml, embedded in 12 chapters.

### Later the same evening: renderer probes (C-SIM-006)
* Dropouts are random per launch: baseline (same settings) 52%, 0%, 0%, 23%, 53%, 69% across 6 launches.
* PathTracing is always clean; at 1 spp / 2 bounces it runs 11.7–12 fps (vs 14 default) but looks darker/softer
  than the training renders.
* Switching PathTracing → RaytracedLighting ONCE clears a broken process (69% → 0%). Switching to PathTracing a
  second time crashed the GPU.
* `simulator/windows/eval_render_reset.py` (official eval.py via runpy + a one-time toggle) gave the first clean
  episode: 0/960 dropout frames, and the authors' policy walked to the radio and reached for it (stages 0→1→2,
  no rollbacks). It then lost the GPU (Vulkan device lost + JAX CUDA illegal address simultaneously) at step ~960.
  An identical rerun lost the GPU before step 1. **The toggle is not a usable fix on this laptop.**
* Proposed next (awaiting user): (1) LIBERO warm-up with openpi's pi05_libero checkpoint (MuJoCo, runs in WSL,
  ~5 GB VRAM). This is base π0.5, NOT PiBehavior, and is labelled as such. (2) Linux cloud pilot of popcorn +
  radio with the authors' exact stack (~$3–10, needs approval).

## UPDATE 2026-11-25 (night): LIBERO warm-up measured; Phase 2 built as class exercises
* **π0.5 on LIBERO (openpi `pi05_libero`, base model, NOT PiBehavior):** 10 trials/task, local. spatial 99/100,
  object 97/100, goal 98/100, libero_10 90/100 → 384/400 = 96.0% (published 96.85%). Chapter 29b, figure `libero_results`.
  This validates the π0.5 family and the serving/eval loop on this laptop; BEHAVIOR remains blocked by C-SIM-006.
* **Phase 2 (chapters 37–40)**, per the user: trainings are CLASS EXERCISES, not run here.
  `experiments/lerobot/run.py` registers A1–A3, B1/B2/B5/B8, C2–C5 with exact commands; `variants.py` implements B1
  (correlated noise), B2 (task-id prompts), B5 (multi-sample; equals stock at K=1 to 2.7e-5 in fp32), B8 (compression);
  B3/B4/B6/B7/B9 are specified challenges. `probe_features.py` probes vision/prefix/expert features.
  Chapter 40 is a JEPA / world-model think piece (no runs).
* Only 20-step plumbing smoke checks are run here. Findings baked into the launcher: rename map for smolvla_base
  cameras, LIBERO config auto-created, `lerobot[diffusion]` needed for A2, SmolVLA batch 16 (C2 OOM at 32),
  eval `n_action_steps=10` for every run.

### Resume here (2026-11-26)
1. A2 (Diffusion Policy) eval fails: LeRobot's LiberoEnv renders 360x360 but the dataset/training is 256x256, and
   Diffusion's spatial-softmax encoder is size-fixed. Fix: add `--env.observation_height=256 --env.observation_width=256`
   to every eval command in `experiments/lerobot/run.py`, then `python3 experiments/lerobot/run.py A2 --smoke`.
2. Rebuild the book (`make book`) and commit.
3. Optional, user-run from Windows while WSL is shut down: compact ext4.vhdx (~290 GB back to C:).
Smoke status: A1 A3 B1 B2 B5 C2 C3 C4 pass; C5 stopped (now batch 8, untested); A2 pending (above).
**Done 2026-11-26:** steps 1–2 above. Eval now renders 256x256 for every run; A2 smoke passes. Book rebuilt
(chapters 29b, 37–40 included, no warnings). Step 3 (vhdx compaction) dropped by the user.
Smoke status: A1 A2 A3 B1 B2 B5 C2 C3 C4 pass; C5 (batch 8) untested.
