---
title: "Reproduction: GeCO OOD detection on a VLA"
emoji: 🤖
colorFrom: blue
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
short_description: GeCO OOD claim (arXiv 2603.17834) tested on SmolVLA
---

# Reproduction: Generative Control as Optimization (GeCO), Table 5

**Paper:** Zhang, Huang, Liu, Zhu, Mou, Zhao. *Generative Control as Optimization: Time Unconditional Flow Matching
for Adaptive and Robust Robotic Control.* arXiv [2603.17834](https://arxiv.org/abs/2603.17834), 2026. The authors'
code is not released ("Code soon" on the [project page](https://hrh6666.github.io/GeCO/)), so this is a
reimplementation from the paper's text.

**Claim tested (Table 5):** a policy trained on LIBERO-Goal with GeCO's time-unconditional flow matching flags
LIBERO-Spatial planning calls as out-of-distribution from the final field norm alone: **AUROC 0.93**, against **0.53**
for a flow-matching-loss baseline (Diff-DAgger style). The paper pairs this OOD claim with "seamless scaling to
pi0-series VLA models" as a "plug-and-play replacement for standard flow-matching heads", but its OOD experiment uses
a non-VLA policy (a DiT-style transformer on frozen DINOv2 + T5 features). We test whether the claim carries over
to a VLA, using the paper's own VLA recipe (fixed time input) on SmolVLA.

## Verdict: falsified (on a VLA, at the paper's settings)

With the paper's settings (at most 10 optimisation steps per planning call), GeCO's OOD score is at chance on
SmolVLA, and the baseline is far stronger than in the paper. The learned field does have GeCO's key property (small
at expert actions, larger on unseen scenes), but 10 steps of the paper's step-size schedule cannot reach it; run
longer, the score improves (0.46 → 0.66 → 0.75 at 10 / 30 / 100 steps) and still does not beat the baseline, while
100 steps lower task success (73% → 55%). The paper's own model was not tested (not released), so its 0.93 may hold
for that model; the claim does not transfer to a VLA as specified.

| Closed loop, LIBERO-Goal (ID) vs LIBERO-Spatial (OOD) | AUROC [95% CI] | OOD flagged at 90% ID kept | Goal success |
|---|---|---|---|
| Paper: GeCO | 0.93 | 82.4-84.0% (at 89.7-90.0% ID kept) | — |
| Paper: baseline (FM loss, t = 1) | 0.53 | 14.4% (at 27.8% ID kept, not 90%) | — |
| **Ours: GeCO, 10 steps (paper's setting)** | **0.455 [0.388, 0.524]** | 0% | 73% |
| Ours: GeCO, 30 steps | 0.657 [0.597, 0.719] | 3% | 74% |
| Ours: GeCO, 100 steps | 0.752 [0.714, 0.787] | 14% | 55% |
| **Ours: baseline (FM loss, t = 1)** | **0.787 [0.752, 0.821]** | 27% | 84% |

Intervals: bootstrap over episodes (2,000 resamples, the 20-call subsample redrawn each time), 20 planning calls
sampled at random per episode as in the paper (all calls when an episode has fewer: successful Goal episodes are
short, so they carry less weight), 100 ID and 100 OOD episodes. Weighting every episode equally instead gives
0.505 / 0.715 / 0.757 for GeCO at 10 / 30 / 100 steps and 0.813 for the baseline: the same ordering. Neither policy solves any Spatial episode (expected: unseen layouts and instructions).

**Why (the proof):** `code/experiments/lerobot/geco_diagnose.py` scores 400 demonstration frames per suite with both
models and the same noise, following GeCO's optimisation for 100 steps (`results/G1_*/geco_diagnose.json`). The
residual is still ≈ 30 after 10 steps when the paper's threshold (scaled to our chunk) is ≈ 0.7; its AUROC there is
0.52, rising to 0.81 / 0.85 at 30 / 100 steps, against 0.87 for the baseline on the same frames. A closed-form check
shows that even an *ideal* GeCO field keeps ~15% of the starting error after the paper's 10 steps, so the score at
that point mostly measures the noise draw. Kind of problem: the stated hyperparameters do not let the method converge
on a VLA, and the paper's comparison depends on a baseline that is weak only for its architecture.

## What is different from the paper (scale and setup)

| | Paper | Ours |
|---|---|---|
| Model | DiT-style 1D transformer policy (12 layers, width 384) on frozen DINOv2-base + T5-base features; not a VLA | SmolVLA (450M; SmolVLM2 frozen, 100M flow-matching action expert trained), from `lerobot/smolvla_base` |
| Training | not stated for this policy (LIBERO policies: 30k steps) | **10k steps**, batch 16 (≈ 3 epochs of LIBERO-Goal), one seed per model |
| Action chunk | 16 (8 executed) | 50 (10 executed) |
| Stopping threshold | 0.4 | 0.71 (= 0.4 × sqrt(350/112), the norm grows with chunk size) |
| Episodes per suite | 500 | **100** (10 per task) |
| Step sizes η_k | not stated for Table 5. App. A.3 (general sampler, DiT): 0.1 / 0.05 / 0.02 / 0.01 with K_max 30, τ 0.4. App. E (real-robot VLA): 0.25 decaying to 0.02, K_max 10, τ 1.5 | **our choice: A.3**, truncated at K_max = 10 (Table 5's K_max); App. E tested offline |
| α₀ (onset of the target decay) | **conflicting**: App. A.4 says 0.1; Sec. 4.4 / Table 6 call α = 0.8 best | 0.1 (App. A.4) |
| λ, K_max for OOD | λ = 4; K_max = 10 (Sec. 4.3) | same; K_max 30 and 100 added as diagnostics |
| Padded action dims | none (the DiT's action size is the real one) | **SmolVLA pads 7 → 32 dims and trains only 7**; in G1 the 25 padded dims of x carried (1-γ)ε and were moved by untrained outputs at inference (found in an independent review); G2 holds them at 0 |
| Online filters | moving average / leaky bucket over the residuals of the refinement steps **inside one planning call** (App. D) | G1 recorded only the final residual per call, so its filters and Time Saved cannot be computed; runs from G2 on record every step |

The book chapter in `index.html` gives the full method, every deviation with its reason, the diagnosis, and threats
to validity.

## Contents

| Path | What |
|---|---|
| `index.html` | the full report (method from first principles, results, diagnosis, discussion) |
| `trace.html` | the agent session as a readable timeline: messages, replies, every tool call (expandable), search |
| `code/run_geco.sh` | **one script, start to finish**: data → train G0 and G1 → closed-loop evals → K_max evals → offline diagnosis → report |
| `code/experiments/lerobot/` | the implementation: `variants.py` (`patch_geco`, `patch_fm_score`), `run.py`, `train_variant.py`, `eval_variant.py`, `geco_diagnose.py`, `geco_report.py`, `modal/app.py` |
| `code/src/behavior_course/metrics/geco.py` | AUROC, operating point, bootstrap, filters, time saved |
| `code/experiments/lerobot/modal/requirements.txt` | **environment**: exact package versions (lerobot 0.7.0, torch 2.11.0+cu128, Python 3.12); the Modal image is defined in `modal/app.py` |
| `results/` | per-run `eval_info.json` (success), `ood_scores.json` (one score per planning call), `run.json` (exact commands), `geco_diagnose.json`, `geco_report.json` |
| `logs/` | full output of every run, including failures: the first Modal evaluation crashed on a missing LIBERO config (retries are in the eval logs, fixed and re-run), smoke runs in `logs/smoke/` |

Hardware: Modal, L40S for training (≈ 50 min per model), L4 for evaluation and diagnosis. Personal data (email,
local paths, workspace names) was removed from logs with `scrub.py`.

## Agent

Built with **Claude Code** (Anthropic), with the human directing scope and reviewing results. Read the session in
`trace.html`; the raw log is in the linked Hub dataset (both scrubbed of personal data).
