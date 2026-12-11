# Prompt for Lor: Paired π0.5 (3B) FM vs. GeCO on LIBERO-Long

Clone/pull `https://github.com/KevorkSulahian/behavior-vla-from-first-principles` (`main`) first. Our reference SmolVLA GeCO implementation lives in `experiments/lerobot/variants.py` (`patch_geco`, `geco_scale`, `geco_step_sizes`), our metrics live in `src/behavior_course/metrics/geco.py`, and our local MiniVLA Stage 1 pilot results live in `artifacts/geco_minivla/summary.md`.

## Confirmation Gate (STOP BEFORE SPENDING COMPUTE)
Before launching any GPU training or full evaluation:
1. Inspect the environment, GPU type, and `lerobot` / `openpi` `pi05_base` support.
2. Reply with your exact plan, trainable parameter count, estimated runtime, and estimated dollar cost, and **wait for my explicit confirmation** before starting any paid run.

## Goal
Run a clean, paired comparison of **Standard Flow Matching (`FM`)** vs. **GeCO (time-unconditional flow matching, arXiv 2603.17834)** on a 3B **`π0.5` (`pi05_base`)** VLA fine-tuned on **`LIBERO-Long` (`libero_10`)**, measuring:
1. **Within-task online failure prediction** on `libero_10` (clean AND visually perturbed `cam_noise` `std=18/255`): does GeCO's per-call residual predict failing episodes early (fixed horizons `@5`, `@8`, `@10`, `@15` calls, zero length bias) better than the FM-loss baseline?
2. **Cross-suite OOD detection**: `libero_10` (ID) vs. `libero_spatial` (OOD).

## Budget & Compute Guardrails
- Keep total cost **under $25–$30**.
- **Freeze the 2B PaliGemma VLM backbone** and fine-tune **only the 300M Action Expert** (or LoRA on the expert + VLM projections) in `bf16` so each 5,000-step run finishes in ~35–45 min on 1× L40S/A100.
- Use **few-shot `libero_10`**: **20 demonstrations per task** (200 episodes total, using `libero_10`-only normalization statistics—NO normalization leak from `libero_spatial`).
- **Smoke-test first (after confirmation):** Run 50 training steps + 1 LIBERO episode for both `FM` and `GeCO` and verify finite loss, exact padded-dim masking, and valid JSON logging before launching full runs.
- Run **2 independent seeds (`seed=1000`, `seed=2000`)** first (4 trained models total: `FM_s1000`, `GeCO_s1000`, `FM_s2000`, `GeCO_s2000`).

## Exact Method Specification
Base model: **`lerobot/pi05_base`** (or openpi `pi05_base` in LeRobot). Do NOT start from `pi05_libero` (already saturated at 90–96% on LIBERO).

### 1. `FM` Baseline (`FM_s1000`, `FM_s2000`)
- Standard flow-matching training on `libero_10` (5,000 steps, batch 16–32, AdamW cosine schedule, `n_action_steps=10`, `real_dims=7`).
- Inference: 10 Euler steps from `t = 1` to `t = 0`.
- Per-call score logged to `ood_scores.json`: **FM-loss baseline** (Diff-DAgger style, matching `G0` in `experiments/lerobot/variants.py`).

### 2. `GeCO` Variant (`GeCO_s1000`, `GeCO_s2000`)
- **Critical zero-padding rule:** `π0.5` pads 7-dim LIBERO actions to 32 dims. Hold padded dims `[:, :, 7:] = 0.0` in **both** training noise/inputs and every inference step.
- **Training:** Draw `gamma ~ U(0, 1)`, `x = gamma * a + (1 - gamma) * eps`, scale `c(gamma) = 4.0` if `gamma <= 0.1` else `4.0 * (1 - gamma) / 0.9`, target `v* = (eps - a) * c(gamma)`, fixed time input **`t = 0.0`**. Train MSE on the first 7 real dims only.
- **Inference:** Start from masked noise `x_0`, run `K_max = 10` steps with **Appendix E geometric step sizes** (`eta[k] = 0.25 * (0.02 / 0.25) ** (k / 9)`), update `x = mask(x - eta[k] * f(x, t=0))`, early stop if `||f[:, :, :7]||_2 < tau` (`tau = 0.4 * sqrt(chunk_size * 7 / 112)`).
- Per-call score logged: final residual norm `||f(x_K)[:, :, :7]||_2` AND the list of per-step norms `[r_0, ..., r_K]`.

## Evaluations (50 episodes/suite = 5 initial states × 10 tasks, PAIRED across FM & GeCO)
For each of the 4 trained models, evaluate on:
1. `eval_libero_10` (ID clean, 50 episodes)
2. `eval_libero_10_noisy` (ID + mild camera Gaussian noise `std=18/255`, 50 episodes)
3. `eval_libero_spatial` (OOD, 50 episodes)

## Required Outputs
Save one folder per run (`pi05_FM_s1000`, `pi05_GeCO_s1000`, `pi05_FM_s2000`, `pi05_GeCO_s2000`) containing:
- `run.json` (exact CLI, seed, trainable parameter count, wall-clock time, GPU type)
- `train.log`
- Per eval folder (`eval_libero_10`, `eval_libero_10_noisy`, `eval_libero_spatial`):
  - `eval_info.json` (per-task `successes` list of bools + overall `pc_success`)
  - `ood_scores.json` (`{"kind": "fm_loss" | "geco", "calls": [[episode_idx, final_score, steps_used, step_norms], ...]}`)

Print a summary table at the end with:
1. Success rate on `libero_10` (clean & noisy)
2. Cross-suite OOD AUROC (`libero_10` vs. `libero_spatial`, per-call and per-episode-mean)
3. **Within-task early-warning failure AUROC** on `libero_10` (clean & noisy) at fixed horizons `@5`, `@8`, `@10`, `@15` calls
4. **Online HITL @95% ok kept:** % of failing episodes caught early and % of wasted failure steps saved (3-call moving average).
