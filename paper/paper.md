# Residual Washout in Large Flow-Matching VLAs: Early-Step Trajectory Scoring for Online Failure Warning and OOD Detection

*(Readable Markdown companion to `paper/main.tex`; all numbers computed directly from `experiments/results/pi05_geco/`, `experiments/results/phase2/`, and `artifacts/geco_minivla/`.)*

## Abstract
Time-unconditional flow matching (GeCO) trains a robot policy's velocity field so expert action chunks become zeros of an optimization landscape, promising both adaptive refinement and zero-cost out-of-distribution (OOD) detection via the final residual norm $\|f(x_K)\|_2$. Evaluating GeCO against standard flow matching (FM) across a 2,000× parameter ladder—**MiniVLA (1.5M, scratch)**, **SmolVLA (450M)**, and **$\pi_{0.5}$ (3B, 430M trainable Action Expert)**—on LIBERO reveals three findings:

1. **Consistent closed-loop control gains:** GeCO beats standard FM by **+10 pts** on SmolVLA LIBERO-Goal (87% → 97%), **+10 pts** on SmolVLA LIBERO-Long (22% → 32%), and **+14.0 pts** on 3B $\pi_{0.5}$ LIBERO-Long (25.0% → 39.0%, 2 seeds).
2. **Residual washout & complexity inversion at 3B scale:** Using GeCO's *final* residual $r_K$ at $K=10$, the expressive 430M Action Expert drives even failing and OOD states toward the stopping floor, degrading within-task failure AUROC from `0.892 → 0.571` (s1000) and `0.842 → 0.612` (s2000), and inverting cross-suite OOD (`Long → Spatial`) to `0.231` AUROC despite 0% OOD task success.
3. **Zero-cost early-step fix (`r_1..2` / `ma(r_1..K)`):** Scoring the early refinement trajectory restores within-task `@10` AUROC to **0.867** (beating FM-loss's `0.835`), fixes OOD inversion to **0.669** (`0.735` at $k=2$), and catches **81.5% of failing rollouts early** at 95% OK retention (**51.0%** wasted failure steps saved vs. FM's `45.9%` / `29.7%`). The same $k=1..2$ peak replicates on 450M SmolVLA (`0.938` within-task, `0.996–1.000` OOD).
4. **Detection ≠ recovery:** Across 750 paired MiniVLA-GeCO runs, reflex rules (`adaptive_speed` 64%, `replan_hi` 72%, `recover_lift` 68%) fail to beat baseline (72%), whereas GeCO-routed escalation (`1.5M → 450M`) raises success to **80% (+8 pts)** while keeping **49.4%** of steps on the 1.5M model.

![Residual Washout Curve](figures/fig1_residual_washout.png)

![Control Gain and Online HITL](figures/fig2_control_and_hitl.png)

![Detection vs Recovery](figures/fig3_detection_vs_recovery.png)
