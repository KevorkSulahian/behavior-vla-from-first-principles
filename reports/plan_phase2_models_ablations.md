# Phase 2 plan: model zoo, PiBehavior ablations, VLA anatomy (then a JEPA / world-model think piece)

Status (2026-11-25, later): **BUILT AS CLASS EXERCISES.** Per the user's decision, the Part A–C trainings are run by
learners during the course, not now. What exists: `experiments/lerobot/{run.py, train_variant.py, eval_variant.py,
variants.py, prepare_assets.py, probe_features.py, check_multisample.py}`, chapters 37–40, figures, tests. The B5 patch is
verified equal to stock SmolVLA at K=1 (float32, 2.7e-5). Only short plumbing smoke checks are run here.
Reference result already measured: π0.5 `pi05_libero` 99/100 spatial, 97/100 object (chapter 29b).

Original plan text follows. Local GPU only (RTX 4090 Laptop, 16 GB). Benchmark: LIBERO (runs locally; BEHAVIOR is
blocked by C-SIM-006). Every run gets a folder in `experiments/results/`, an experiment card in `experiments/cards/`,
a book section and figures. Labels: `BASELINE_MODEL`, `PIBEHAVIOR_LITE_ABLATION`, `VLA_ANATOMY`.

## Why LIBERO and why a smaller backbone
* π0/π0.5 fine-tuning needs >22.5 GB (openpi README), even with LoRA. That does not fit here. Inference does (Module 29b).
* SmolVLA (0.45B, LeRobot) has the same *shape* as π0: a VLM (SmolVLM-2) plus a flow-matching action expert that
  reads the VLM's KV. It trains on 16 GB. So the PiBehavior additions are re-implemented on SmolVLA
  ("PiBehavior-lite"). They are ported mechanisms, NOT the authors' runs, and are labelled that way.

## Part A: model zoo on LIBERO (what each family learns)
| Run | Model | Params | How it is trained | What it learns / why it is in the zoo |
|---|---|---|---|---|
| A0 | π0.5 (openpi `pi05_libero`) | 3B | eval only (PI checkpoint) | upper reference; Module 29b |
| A1 | ACT | ~80M | from scratch, L1 + CVAE | action chunking + transformer, no language: one model per task suite |
| A2 | Diffusion Policy | ~250M | from scratch, DDPM noise prediction | multimodal actions through denoising (contrast with flow matching) |
| A3 | SmolVLA | 0.45B | fine-tune `smolvla_base` | small VLA: VLM + flow-matching expert, language-conditioned |
| A4 | π0 (LeRobot) | 3.3B | eval of a released LIBERO checkpoint if one exists; else skipped | π0 vs π0.5 (no discrete state tokens / knowledge insulation) |

Protocol: same LIBERO suites, same 50 fixed initial states, report successes/n with Wilson 95% CI. Published
numbers are references, not targets. Note: SmolVLA results depend strongly on eval settings (flow steps,
actions executed per query). These are recorded per run.

## Part B: PiBehavior-lite, one addition per run (what each trick adds)
Base = A3 recipe (SmolVLA fine-tune, fixed seed, fixed steps). Each row changes ONE thing. Paired evaluation on the same
initial states. Training-time additions need a retrain. Inference-time ones reuse one checkpoint.

| Run | Addition (paper §) | Train or infer | Implementation sketch | What we measure / visualise |
|---|---|---|---|---|
| B0 | baseline | train | stock SmolVLA | success, loss curves |
| B1 | correlated noise ε~N(0, βΣ+(1-β)I) (§ corr. FM) | train + infer | Cholesky of LIBERO action covariance over the chunk | success; smoothness/jerk; noise samples figure |
| B2 | task embeddings instead of text (§ task emb.) | train | learned embedding per task id fed as prefix tokens | success; does the VLM language path matter? |
| B3 | stage head + voting tracker (§ System 2) | train + infer | equal-time stage labels, extra head on VLM, tracker at eval | stage accuracy; tracker traces |
| B4 | FAST auxiliary loss (§ FAST aux) | train | FAST tokens as an AR side task on the VLM | success; does the VLM learn action structure? (probe) |
| B5 | multi-sample flow matching K=15 (§ multi-sample) | train | 15 noise/time draws per VLM forward | grad variance, wall-clock, success |
| B6 | mixed-layer KV (§ KV mixing) | train | learned 3-layer mixing of VLM KV for the expert | learned coefficients heatmap |
| B7 | inpainting / RTC context (§ inpainting) | infer | keep 4 actions, correlated inpainting | boundary jumps, success |
| B8 | action compression 26→20 (§ compression) | infer | cubic resample executed actions | speed vs success |
| B9 | gripper correction rules (§ eval tricks) | infer | LIBERO-adapted rule | success delta |
| B10 | all of the above | train + infer | combined | does the sum beat the parts? |

## Part C: VLA anatomy, which part to train (intuition about physical AI)
Same data, same budget, change only what is trainable or how it starts:
| Run | Vision encoder | Language model | Action expert | Question |
|---|---|---|---|---|
| C1 | frozen | frozen | trained | Is a generic VLM already enough? (SmolVLA default) |
| C2 | trained | frozen | trained | Does adapting the eyes help most? |
| C3 | frozen | trained | trained | Or adapting the "reasoning"? |
| C4 | trained | trained | trained | Full fine-tune (risk: forgetting, overfit) |
| C5 | random init | random init | trained | What does internet pre-training buy? |
| C6 | VLM only, no actions | (aux tasks: FAST tokens / stage) | – | Can the VLM learn robot-relevant structure without the action head? Then freeze it and train the expert (two-stage). |
Probes on every C run: linear probes from frozen features to object positions, gripper state, task stage and
success. Attention-map overlays on camera frames. CKA similarity of the VLM before and after fine-tuning (what changed, and where).

## Compute budget (estimates, to be replaced with measured numbers after B0)
* SmolVLA fine-tune on LIBERO: ~20k steps × batch 32. Expect ~3–4 h per run on this GPU (to be measured).
* Eval: 4 suites × 10 tasks × 10 trials = 400 episodes ≈ 2 h. Full protocol (50 trials) ≈ 10 h.
* Part A ≈ 12 h, Part B ≈ 7 retrains × 3.5 h + evals ≈ 45 h, Part C ≈ 6 × 3.5 h + probes ≈ 25 h → **~3–4 days of GPU**.
* Reduced protocol, if needed: two suites (spatial and object), 10 trials, 10k steps → about one third of the cost.
  Single seed: differences below ~5 points are noise at these n (see Wilson intervals).

## Part D: JEPA and world models (think piece, no runs)
A written chapter-style analysis: what V-JEPA / V-JEPA 2(-AC), Dreamer-style latent world models and video-generation
world models would add to a VLA like PiBehavior. It covers: predicting in latent space vs pixels, planning with a learned model
(MPC/CEM) vs a reactive policy, where memory and progress estimation (the authors' own future-work list,
transcript 86:53–86:59) would come from, and what the cheapest decisive experiment would be. Module 36 stays locked
for implementation.

## Order
1. Finish LIBERO π0.5 warm-up (running).
2. Part A (A1–A3) gives the infrastructure, plus B0 = A3.
3. Part C (C1–C5), since C1 = B0: one-variable changes, cheap.
4. Part B training-time rows, then inference-time rows on the best checkpoint.
5. Part D write-up.
