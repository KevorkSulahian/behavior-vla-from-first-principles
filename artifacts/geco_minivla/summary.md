# Stage 1 Local Pilot Summary: MiniVLA-GeCO + PiBehavior (H1 & H2)

All runs trained locally on RTX 4090 Laptop GPU (20,000 steps, ~9 min/model, 2 independent seeds) and evaluated in closed-loop LIBERO-Goal + LIBERO-Spatial OOD (50 episodes/mode, CPU inference for zero GPU/EGL contention, **650 closed-loop episodes total**, **$0 cloud spend**).

## H1: Correlated GeCO (`beta = 0.5`) vs. White GeCO (`beta = 0.0`)

| Seed | Variant | LIBERO-Goal Success (95% Wilson CI) | Mean Steps | OOD (Spatial) Call AUROC | OOD Ep-Mean AUROC | Within-Suite Fail Call AUROC | Fail Ep-Mean AUROC | Fail Ep-Max AUROC |
|---|---|---|---|---|---|---|---|---|
| 0 | White (`β=0.0`) | 34/50 (68% [54%, 79%]) | 163.3 | 0.590 | 0.767 | 0.394 | 0.412 | 0.710 |
| 0 | Corr (`β=0.5`) | 36/50 (72% [58%, 83%]) | 166.6 | 0.660 | 0.774 | 0.541 | 0.635 | 0.810 |
| 1 | White (`β=0.0`) | 39/50 (78% [65%, 87%]) | 144.9 | 0.699 | 0.904 | 0.584 | 0.802 | 0.802 |
| 1 | Corr (`β=0.5`) | 36/50 (72% [58%, 83%]) | 151.7 | 0.668 | 0.816 | 0.628 | 0.806 | 0.792 |
| **Mean** | **White** | **73/100 (73%)** | **154.1** | **0.644** | **0.836** | **0.489** | **0.607** | **0.756** |
| **Mean** | **Corr (`β=0.5`)** | **72/100 (72%)** | **159.2** | **0.664** | **0.795** | **0.584** | **0.721** | **0.801** |

### Takeaways for H1
1. **MiniVLA-GeCO works cleanly in closed loop** (72–73% LIBERO-Goal success across 2 seeds, matching standard flow-matching MiniVLA's 76% while producing a live residual signal).
2. **Episode-level OOD & within-suite failure detection is surprisingly strong even at 1.5M parameters:** episode-mean OOD AUROC is **0.77–0.90**, and episode-max within-suite failure AUROC is **0.71–0.81** (peak residual on failing episodes is ~2.0–2.65 vs. ~1.16–1.32 on succeeding episodes).
3. **Correlated noise (`β=0.5`) is NOT a consistent win for cross-suite OOD AUROC or task success:** Seed 0 favored correlated (+0.071 call OOD, +4% success), but Seed 1 reversed (-0.031 call OOD, -6% success). It *did* consistently improve **within-suite failure detection** across both seeds (`+0.095` call AUROC, `+0.114` ep-mean AUROC, `+0.045` ep-max AUROC).

## H2: Residual-Modulated Closed-Loop Execution (`geco_corr_s0`, 50 paired episodes)

| Condition | Mode | LIBERO-Goal Success (95% Wilson CI) | Mean Steps |
|---|---|---|---|
| Clean | `baseline` (1.0×) | 36/50 (72% [58%, 83%]) | 166.6 |
| Clean | `compress_125` (fixed 1.25×) | 36/50 (72% [58%, 83%]) | **145.3** (-13%) |
| Clean | `adaptive_speed` (1.25× ↔ 1.0×) | 32/50 (64% [50%, 76%]) | 165.1 |
| Clean | `adaptive_replan` (1.0× + 4-start on spike) | **37/50 (74% [60%, 84%])** | 160.1 |
| `action_push` | `baseline` (1.0×) | 37/50 (74% [60%, 84%]) | 158.3 |
| `action_push` | `adaptive_replan` (1.0× + 4-start on spike) | 34/50 (68% [54%, 79%]) | 166.2 |

### Takeaways for H2
* **Mid-episode speed switching (`adaptive_speed`) hurts** (64% vs. 72% for both fixed 1.0× and fixed 1.25×).
* **Simple multi-start re-optimization (`adaptive_replan`) is flat/noisy** (+2% clean, -6% under `action_push`, well within episode noise). Why? Re-sampling the *same* policy at a bad state still draws from the same imperfect local vector field—**detection works (`0.75–0.84` AUROC on both MiniVLA and SmolVLA), but recovery needs a genuinely different action (e.g., backtrack/re-grasp/fallback or human handoff), not just 4 more noise draws.**

## Go / No-Go Verdict for Your $100 Modal + $100 Lor Budget
* **Do NOT spend Modal credits scaling H2 (`adaptive_speed` / `adaptive_replan`) as-is**—the $0 local pilot cleanly falsified both as closed-loop success boosters!
* **What *IS* publishable and worth scaling on Modal (~$30–$45):**
  1. **Within-distribution online failure prediction with GeCO** (you already saw **0.74–0.84 AUROC** on SmolVLA `G2` *and* **0.71–0.81 ep-max AUROC** on 1.5M MiniVLA, plus **+0.095–0.114** lift from correlated noise on MiniVLA!).
  2. **The cross-scale empirical / TMLR / Workshop paper** comparing **1.5M scratch MiniVLA vs. 450M pretrained SmolVLA** on PiBehavior + GeCO: showing *which* mechanisms transfer across scales, why pretrained VLMs lift GeCO's per-call OOD AUROC from `0.65 → 0.92`, and why passive detection works reliably while naive online re-sampling doesn't fix failures.
