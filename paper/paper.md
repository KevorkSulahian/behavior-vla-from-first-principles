# Residual Washout in Large Flow-Matching VLAs: Early-Step Residual Scoring for Online Failure Warning and OOD Detection

*(Readable Markdown companion to `paper/main.tex`; all numbers computed directly from `experiments/results/pi05_geco/`, `experiments/results/phase2/`, and `artifacts/geco_minivla/`.)*

## Abstract
Time-unconditional flow matching (GeCO) trains a robot policy's velocity field so expert action chunks become zeros of an optimization landscape, promising both adaptive refinement and zero-cost out-of-distribution (OOD) detection via the final residual norm $\|f(x_K)\|_2$. Evaluating GeCO against standard flow matching (FM) across a 2,000× parameter ladder (**MiniVLA 1.5M**, **SmolVLA 450M**, and **$\pi_{0.5}$ 3B** with a 430M trainable Action Expert) on LIBERO reveals four findings:

1. **Consistent closed-loop control gains:** Under matched budgets,\* GeCO beats standard FM by **+10 pts** on SmolVLA LIBERO-Goal (87% → 97%), **+10 pts** on SmolVLA LIBERO-Long (22% → 32%), and **+14.0 pts** on 3B $\pi_{0.5}$ LIBERO-Long (25.0% → 39.0%, 2 seeds).
2. **Residual washout & complexity inversion at 3B scale:** Using GeCO's *final* residual $r_K$ at $K=10$, the expressive 430M Action Expert drives even failing and OOD states toward the stopping floor, degrading within-task failure AUROC from `0.892 → 0.571` (s1000) and `0.842 → 0.612` (s2000), and inverting cross-suite OOD (`Long → Spatial`) to `0.231` AUROC despite 0% OOD task success.
3. **Zero-cost first-update residual fix ($S(o) = r_1 = \|f_\theta(x_1, o)\|_2$):** Reading the single residual right after the first refinement update (which equals GeCO's Appendix D moving-average filter in **6,857 of 6,859 (99.97%)** logged $\pi_{0.5}$ calls, requiring zero retraining, zero extra compute, and no filtering hyperparameters) restores within-task `@10` AUROC to **0.867** (beating FM-loss's `0.835`), fixes OOD inversion to **0.669** (`0.712` at $k=2$), and catches **81.5% of failing rollouts early** at 95% OK retention (**51.0%** wasted failure steps saved vs. FM's `45.9%` / `29.7%`). The same $k=1..2$ peak replicates on 450M SmolVLA (`0.938` within-task, `0.996–1.000` OOD).
4. **Detection ≠ recovery:** Across 750 paired MiniVLA-GeCO runs, reflex rules (`adaptive_speed` 64%, `replan_hi` 72%, `recover_lift` 68%) fail to beat baseline (72%), whereas GeCO-routed escalation (`1.5M → 450M`) raises success to **80% (+8 pts)** while keeping **49.4%** of steps on the 1.5M model.

*\*Training-budget note: We fine-tuned SmolVLA for 10,000 steps across suites and $\pi_{0.5}$ for 5,000 steps on 200 LIBERO-Long demonstrations (batch size 16) with its vision-language backbone frozen. These budgets may have limited absolute success; a longer training run under otherwise identical conditions would help isolate the effect of training duration.*

![Residual Washout Curve](figures/fig1_residual_washout.png)

![Control Gain and Online HITL](figures/fig2_control_and_hitl.png)

![Detection vs Recovery](figures/fig3_detection_vs_recovery.png)

## Future Work: Tiered Routing and Compute Headroom
Our MiniVLA-to-SmolVLA escalation result points toward a follow-up systems direction: **uncertainty-aware model routing** and **dynamic compute headroom**. On mobile manipulators, perception, tracking, mapping, and control share tight onboard resources (Pohland et al., *Offload or Overload*, `arXiv:2603.18284`, showed that a full foundation-model robotic stack exceeds a 32 GB Jetson Orin), while remote GPU offloading adds ~10–15 ms of network overhead (Physical Intelligence on Modal, 2026). Recent work on *VLA Handover* (Nishio, `arXiv:2611.08987`) demonstrated that switching from onboard SmolVLA to server-side $\pi_{0.5}$ on LIBERO reduces server requests by 49–77% while lifting success by 11–22 percentage points over the small model alone.

In the proposed three-tier architecture below, a lightweight onboard policy (MiniVLA 1.5M) handles routine motion and emits $r_1$ at every planning call, escalating moderate uncertainty to SmolVLA (450M) and persistent/high uncertainty to $\pi_{0.5}$ (3B+). Because $r_1$ is available after the first refinement step, a resource scheduler can use rising $r_1$ trends to anticipate escalation, pre-reserving inference capacity before failures become irreversible and releasing capacity as $r_1$ drops to preserve onboard compute headroom for perception, tracking, and motion planning.

![Future Work: Three-Tier VLA Routing & Predictive Compute Headroom](figures/fig4_tiered_routing.png)
