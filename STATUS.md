# STATUS: 2026-12-15

The current state is in this first section. Everything below "History" is the dated log kept since 2026-11-25.

## GeCO early warning: pre-registered re-test (in progress, started 2026-12-15)

Chapter 38 (`book/chapters/42-residual-washout-early-warning.qmd`) was rebuilt on 2026-12-15 with stricter analysis.
It shows that the paper draft (`paper/arxiv`, `paper/tmlr`, untracked) over-claims:
- the π0.5 "within-task" AUROC pools all tasks: within a task r1 is 0.65 [0.40, 0.87], and a task-only prior
  matches the pooled 0.86;
- SmolVLA's within-task number rests on 3 failures;
- the π0.5 OOD fix disappears when episode length is held fixed;
- only one of three SmolVLA Goal pairs gains;
- escalation's +8 was the better of two thresholds tried on the test scenes.

What survives: π0.5 control +14 [+3, +25]; the washout mechanism; SmolVLA/MiniVLA OOD; the r1 alarm saving more steps
than a timer. The re-test settles the rest on new episodes, with the analysis fixed in advance:
`research/preregistration-early-warning.md` (commit cf78f23); analysis `experiments/prereg_early_warning/analyse.py`
and queue `run_local.py` (commit 7a7cc9a). Plan: `~/.claude/plans/plan-to-fix-the-snuggly-garden-*.md`.
The user wants **local commits only**: no push, no Space upload.

To-do (updated 2026-12-15 14:50 UTC):
- [x] 0. pre-registration + amendments 1-2 (cf78f23, 51cc59d, 2f6e2dc)
- [x] 1. π0.5 retrained by Lor and evaluated (`experiments/results/pi05_geco_retrain/`); results in `results.json`
- [x] 3. MiniVLA calibration (threshold 1.308) + three escalation arms: residual 174, random 177, baseline 160 of 250
- [x] 4a. `early_warning.py` episode index + `split()`
- [x] paper: `paper/STORY.md` agreed with Gemini + author decisions; single source `paper/body.tex` with
      `paper/{tmlr,arxiv}/main.tex`; numbers are macros in `paper/generated/numbers.tex` from
      `paper/make_paper_figures.py`; compiles with `~/.local/bin/tectonic -X compile main.tex` in each wrapper dir
- [x] Chapter 38: re-test section with π0.5 + escalation prose; verdict/discussion/summary updated
- [ ] 2. SmolVLA G0 done (86 min). **G2 PAUSED by the user (2026-12-15 ~14:55 UTC); its partial output was deleted.** Resume with the relaunch command below (finished jobs are skipped; G2 reruns from scratch, about 1.5-2 h)
- [ ] C10 (SmolVLA within-task), once G2 is done:
      1. `PYTHONPATH=src:. .venv/bin/python experiments/prereg_early_warning/analyse.py`
      2. `PYTHONPATH=src .venv/bin/python paper/make_paper_figures.py`
      3. replace the one `\PENDING` in `paper/body.tex` ("On SmolVLA: ...") and write the chapter's SmolVLA prose,
         using the wording fixed in `paper/STORY.md` §4
      4. add a SmolVLA line to the chapter's status callout
- [ ] finish: `make notebooks`, render chapter 38, run its notebook with nbconvert, screenshot figures, compile both
      PDFs, commit locally (no push), then ask Gemini for the number-by-number audit of the PDF
Local queue (started 2026-12-15 08:19 UTC, detached, about 9 h, one job at a time):
`setsid nohup .venv/bin/python experiments/prereg_early_warning/run_local.py > experiments/prereg_early_warning/local.log 2>&1 &`
- progress: `experiments/prereg_early_warning/local.log` and `local_status.json`; job output: `jobs.log`;
- stop after the current job: `touch experiments/prereg_early_warning/STOP`;
- relaunching skips finished jobs.

After results: `.venv/bin/python experiments/prereg_early_warning/analyse.py`, then render chapter 38.

## MiniVLA: complete (chapters 08-23)

The book is being given rasbt-style code (LLMs-from-scratch): one small vision-language-action model, **MiniVLA**,
built from scratch across the building chapters (08-23), trained on LIBERO-Goal and, in chapter 23, evaluated in the
LIBERO simulator. **All of chapters 08-23 are done** (2026-12-10). MiniVLA, 1.5 M parameters trained from scratch,
succeeds in 76% of 100 closed-loop LIBERO-Goal episodes. What could come next is listed under "Open" below.

How it works (details in `AGENTS.md`, "Building MiniVLA"):
* The chapter is the source. Cells tagged `#| tags: [export]` are collected by `python3 scripts/export_code.py` into
  `src/minivla/chNN.py` (each module star-imports the previous chapter's). CI fails if the package drifts
  (`export_code.py --check`). Never edit `src/minivla/` by hand.
* Every rebuilt chapter gets `code/chNN/`: `README.md`, a standalone script, `test_chNN.py` (runs without data),
  `exercise-solutions.py` (percent format) built into an executed `exercise-solutions.ipynb` by
  `python3 scripts/build_code_notebooks.py chNN`; a row in `code/README.md`; MiniVLA exercises in the chapter's
  Practice section with a link to the solutions.
* Results that need the GPU or the (git-ignored) checkpoint are written by the chapter's script to
  `artifacts/minivla/chNN_*.json` and read by the chapter, so the page renders without the data or the GPU.
* Before committing: `python3 scripts/export_code.py --check`, `.venv/bin/python -m ruff check src tests exercises
  scripts code`, `.venv/bin/python -m pytest -q`, `make notebooks`, render the chapter, and run its notebook with
  `MINIVLA_DATA=/nonexistent` (CI has no LIBERO data).

Data and checkpoints on this machine (git-ignored):
* `data/minivla/libero_goal_64/`: LIBERO-Goal, 428 episodes, 52,042 frames, two 64x64 cameras
  (`python3 code/data/prepare_libero_goal.py`; it locates episodes by parquet footer statistics because the dataset's
  `meta/episodes` file index is wrong).
* `data/minivla/checkpoints/minivla_ch10.pt`: the 20,000-step MiniVLA (chapter 10, 26 min on the laptop GPU).

Commits ( a98b58e, 71da0ff, a285b0f, f8a481b, 4972850, 36c3e55, 3d2cb1b, 8921588, 8f7c94b, c6d675f, 409d9f2, edc527c, bcaeb30, and the chapter 23 commit):
| Chapter | Builds | Measured |
|---|---|---|
| 08 | attention, RoPE, multi-head attention with GQA and a KV cache, RMSNorm, GeGLU, blocks | reversal task: 99.8% with RoPE, 31.8% without (bound 31.6%) |
| 09 | MiniVLA: patch encoder, word tokenizer, two-stream AdaRMS layers, prefix cache | cache = joint pass exactly; a fresh model ignores its cameras (zero gates) |
| 10 | flow-matching loss, Euler sampler, chunk sampler, evaluation, `train_minivla` | held-out flow loss lowest at step 4k then rises; 10-step sample error keeps improving (0.72 -> 0.35); 1 step beats 10 on squared error |
| 11 | DCT matrix, BPE, `FASTTokenizer` | 112 values -> ~21 tokens; 29 with a gripper event vs 18 |
| 12 | `valid_steps`, `masked_flow_matching_loss` | 12.3% of windows cross an episode end; masking changes held-out error 0.536 -> 0.532 |
| 13 | `chunk_error_given_instruction`, `MiniVLATaskID` | wrong instruction 1.09 vs 0.32 correct; task id ~ words; word order barely read |
| 14 | `stage_labels`, `prefix_features`, `StageHead`/`fit_stage_head`, `VotingTracker`, `forward_filter`, `MiniVLAStage` | linear probe on frozen ch10 features reads the stage 84.8% (arm state 59.0%), 97% of errors on a neighbour, clustered at boundaries; at 1 call / 10 frames (2.6 calls per stage) voting tracker wrong 36.5% vs filter 12.6%; stage input: true 0.301 ~ none 0.302, wrong stage 0.998 |
| 15 | `reachable`, `MiniVLAStageHead` (block mask on/off, joint stage head), `stage_head_loss` | paired 3k-step runs: no mask -> head 99.8% given the true stage, copies a wrong one 53.5%, closed loop 31.6% right and 0/44 episodes reach the last stage; block mask -> 86.9% whatever the input, 44/44; action error equal (0.286 vs 0.283). Two-hop leak via the state token: used as a hint (96.5%), hardly copied (2.8%) |
| 16 | `gripper_opening`, `gripper_closures`, `closure_table`, `gripper_retry_rule` | 12/428 demos retry; all 6 closures below 2.5 mm are failed grasps; data-driven table rule fires on 0 of them (they happen where grasping is normal), width rule on all 6 and no success; no false firings on held-out demos even with tracked stages |
| 17 | `action_correlation`, `CorrelatedNoise`, `shortcut_share`, `train_short` (paired loop for 17-20), `observation_dependence` | LIBERO chunks as smooth as BEHAVIOR's (shortcut leaves 12.6% / 37.3% / 50% at t=0.5); paired 3k-step runs, 2 seeds: observation dependence at t=0.3 0.03 (white) vs 0.34-0.40 (beta 0.5), held-out chunk error unchanged; beta sweep: error flat to 0.5, worse at 1 |
| 18 | `KVMix`, `MiniVLAKVMix` | identity exact (1,056 params); paired 3k-step runs, 2 seeds: mixer stays near identity, no error gain; largest read = action layer 0 <- last VLM layer keys (sign differs by seed); fine-tuned ch10 checkpoint: mixer stays at identity; 8 layers: moves toward later layers, no gain |
| 19 | `multi_sample_flow_loss`, `multi_sample_loss_hook`, `gradient_variance` | K=15 costs <10% more per step; fixed-batch gradient variance falls 1/K (VLM too), fresh batches hit a data floor (30% action / 40% VLM); K* 14-18; paired 3k-step runs, 2 seeds: 10-step error 0.44 -> 0.39/0.41 at K=15, 1-step not; stratified K=4 = K=15 |
| 20 | `fast_token_table`, `MiniVLAFAST`, `fast_aux_loss` | FAST tokens causal after the prefix, cut from the actions' cache (exact); paired 3k-step runs, 2 seeds: weight 0.05 no measurable change in action error (one seed +, one -), FAST accuracy 10-12%, gradient cosine with flow ~+0.03; weights up to 1 do not hurt |
| 21 | `rtc_weights`, `sample_actions_rtc` | open-loop replay of held-out episodes, a call every 8 frames: independent chunks step 0.220 at a handover vs 0.024 inside (demos 0.027); RTC 0.066 (delay 0) / 0.043 (delay 2), and error vs demo 0.327 -> 0.29; helps most with long overlaps |
| 22 | `inpainting_matrix`, `sample_actions_inpaint` | beta-0.5 MiniVLA (3k steps, `data/minivla/checkpoints/minivla_ch22_corr.pt`), replay pinning 4 steps: replace leaves a seam (0.050 vs 0.023), propagation removes it (0.022) and lowers error 0.400 -> 0.382; handover 0.13 (release at t<=0.3) vs RTC 0.062; pinning almost to the end gives 0.035 |
| 23 | `compress_actions` (delta actions: integrate, resample, difference), `MiniVLAExecutor` (RTC, compression, retry rule) | closed loop in LIBERO-Goal, 10 tasks x 10 initial states, paired: plain 76% [67, 83], RTC 74%, 1.25x compression 82% (+6, CI -6 to +19; successes ~21% shorter), retry rule 77% (fired in 10 episodes, rescued 1); compression at 1.25x clips 2% of demo motion |

Open (none started):
* Chapter 10's question in closed loop: does the step-4k checkpoint (lowest held-out flow loss) beat the final one?
  Needs intermediate checkpoints saved by `train_minivla`.
* More episodes (all 50 initial states per task) and a second sampling seed would resolve the few-point differences
  of chapter 23 (its second exercise estimates about 1,000 paired episodes for the speed-up's +6 points).
* Optional: MiniVLA code for chapters 02-07 (math foundations).
* The simulator runs in the LeRobot environment: `MUJOCO_GL=egl LIBERO_CONFIG_PATH=envs/lerobot/libero_config
  PYTHONPATH=src envs/lerobot/.venv/bin/python code/ch23/libero_eval.py` (about 15 s per episode; a background job
  is stopped after 2 h, so run one configuration at a time with `--configs`; results merge into the JSON).

Lessons from 08-23: write the prose **after** seeing the outputs (six pre-written predictions turned out wrong);
`lab.lines` takes at most six series; the GPU often has about 8.6 GB in use by a Windows-side process (not ours).
LIBERO-Goal episodes are short (median 105 frames, 10 Hz), so rules tuned for BEHAVIOR's long tasks can fail here
(chapter 14's voting tracker); measure before carrying a claim over. Render one chapter with the venv Python:
`cd book && PATH=../.venv/bin:$PATH QUARTO_PYTHON=../.venv/bin/python quarto render chapters/<file>.qmd`.
To look at figures: `playwright` is pip-installed in `.venv` (not in pyproject) with the cached browser
`CHROMIUM=~/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome`; screenshot `.js-plotly-plot` elements.

## Where the book stands
* **Chapters 00-64 written and rendering** (`make book`). The depth pass (`reports/book-improvement-checklist.md`,
  section F) is complete for every chapter, with a summary and sources in every lab (41-63). Final verification
  (2026-12-04): full render, 222 unit tests, all 64 notebooks from fresh kernels, links and downloads, no page overflow
  at 390 or 1200 px (`scripts/check_overflow.py`). Section B (reader pilots) needs real readers and stays open.
* **Tests:** `make test` and `make test-slow` run in CI (`.github/workflows/cpu.yml`, job tier0), plus
  `scripts/export_code.py --check` and ruff over `code/`.

## Experiments
| Track | Result | Where |
|---|---|---|
| Historical BEHAVIOR stack | checkpoints 2 and 4 load and infer; every episode scores q = 0 on this laptop (render dropouts, C-SIM-006). Gate H stays open | chapters 24-28 |
| π0.5 on LIBERO (base model) | 384/400 = 96.0% vs 96.85% published | chapter 29 |
| PiBehavior-lite on SmolVLA/LIBERO | A3 (two seeds), B1, B3, B4, B6, B7, B8, B9, C3, D1: 10k steps, 100 episodes per suite each | chapter 38 |
| GeCO reproduction (hackathon) | two seeds: +0.064 AUROC [+0.033, +0.095] over the FM-loss baseline; Goal-only normalisation retrain (G0n, G2n): GeCO 0.917 vs 0.854, gap +0.063; Table 5 filter rows calibrated | chapter 64, Space |
| MiniVLA (this book's own model) | trained on LIBERO-Goal (chapter 10); 76% in closed loop on LIBERO-Goal (100 episodes, chapter 23) | chapters 08-23, `artifacts/minivla/` |

## NeurIPS 2026 ML Intern hackathon (GeCO, arXiv 2603.17834)
* **Submitted 2026-12-09** through the form. Verdict: verified on a VLA at the paper's absolute level; the paper's
  margin does not carry over.
* Entries, all public under `herooooooooo`: reproduction Space `repro-generative-control-as-optimization`, explainer
  Space `geco-ood-explained` (build entry), model `smolvla-geco-libero-goal` (open artifact), trace dataset
  `repro-generative-control-as-optimization-trace`. Sources in `submissions/`.
* Resubmitted after the explainer README was added (owner confirmed, 2026-12-10). Nothing open.
* Publishing rules: scrub (`submissions/scrub.py`, then `--check`) and owner's go-ahead; do not link
  github.com/KevorkSulahian from Hub pages (the Hub account is pseudonymous).

## Resume
```bash
make setup && make test && make book
python3 code/data/prepare_libero_goal.py          # MiniVLA data (once)
python3 code/ch10/train_minivla.py                # MiniVLA checkpoint (once, ~30 min on a GPU)
make code                                         # export minivla + rebuild code/chNN solution notebooks
python3 experiments/lerobot/run.py --list         # the SmolVLA runs
```

---

# History

## 2026-12-04 snapshot

### Where the book stands
* **Chapters 00-64 written and rendering** (`make book`). Chapters 00-31, 38 and 64 meet the depth standard
  (`reports/book-improvement-checklist.md`, section F); the 2026-12-04 pass covers 32-40 and adds a summary and
  sources to every lab (41-63).
* **Every lab shows what it computed** (`behavior_course.viz.lab`), and every chapter with a training run shows a
  run report (`behavior_course.viz.runs.show_run`), per the rule in `AGENTS.md`.
* **Tests:** `make test` (unit, property, regression, exercises) and `make test-slow` (every notebook from a fresh
  kernel) run in CI (`.github/workflows/cpu.yml`, job tier0).

### Experiments
| Track | Result | Where |
|---|---|---|
| Historical BEHAVIOR stack | checkpoints 2 and 4 load and infer; the simulator runs on Windows; every episode scores q = 0 because about half the camera frames lose their geometry on this laptop (C-SIM-006). Gate H stays open | chapters 24-28 |
| π0.5 on LIBERO (base model, not PiBehavior) | 384/400 = 96.0% vs 96.85% published | chapter 29 |
| PiBehavior-lite on SmolVLA/LIBERO (Phase 2) | A3 baseline (two seeds), B1, B3, B4, B6, B7, B8, B9, C3, D1 (with and without inpainting): 10k steps, 100 episodes per suite each. The seed gap (5-11 points) is as large as most single additions | chapter 38 |
| GeCO reproduction (NeurIPS 2026 hackathon) | G0-G3 plus the seed-2000 pair: GeCO's OOD score beats the baseline by +0.064 AUROC [+0.033, +0.095] over two seeds, a much smaller margin than the paper's | chapter 64, Space `herooooooooo/repro-generative-control-as-optimization` |

Runs registered but run only as 20-step plumbing checks (class exercises in chapters 37 and 39): A1, A2, B2, B5, C2,
C4, C5.

### Open
* Publishing the agent trace (dataset + `trace.html` in the Space) awaits the owner's go-ahead.
* Hackathon submission form (deadline 2026-12-13) once it opens.
* BEHAVIOR success numbers (Gate H) and a paired ablation on BEHAVIOR itself need a Linux GPU host (C-SIM-006).

### Resume
```bash
make setup && make test && make book
python3 experiments/lerobot/run.py --list      # every run; --resume-run <folder> continues a stopped one
```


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
