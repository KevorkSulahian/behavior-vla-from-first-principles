# Independent review of the GeCO reproduction (chapter 64, Space README), 2026-12-02

Reviewer: Lor (agent). Scope: re-derive the numbers, test the claim "GeCO beats the FM-loss baseline", audit the
step-size selection and the padding fix, list objections a judge would raise, and re-run G0/G2 with seed 2000.
Repository state reviewed: `main` at `9e341b6`; rebased onto `87bcf15` (the G3 and CI commits change neither
`geco.py` nor `geco_report.py`, and every number below reproduces on both). Line numbers refer to `87bcf15`.

## 1. Every number re-derived

`PYTHONPATH=src python3 experiments/lerobot/geco_report.py --g0 …/G0_20261130T222645Z --geco …/G1_20261130T222906Z --geco …/G2_20261201T214434Z`
reproduces every AUROC, interval, equal-weight AUROC, "OOD flagged" and success figure in chapter 64 and
`submissions/geco-space/README.md` (lines 40-49) exactly. The offline numbers quoted in the text (residual median
16.5 → 2.8, field at the expert 0.96 vs 0.82, offline 0.93 vs 0.87, sweep distances 10.02 / 10.05) match
`geco_diagnose_schede.json` (G1, G2) and `geco_diagnose_schede_sweep.json`. No arithmetic errors found.

## 2. Paired bootstrap: G2 (`_k10_e`) minus G0, same 100 initial states per suite

Script: `research/review-lor-seed2000/paired_bootstrap.py` (2000 replicates; each replicate draws one set of ID
and one set of OOD episode indices and applies it to both runs; 20 calls per episode redrawn per replicate, as in
`geco.detection_table`). Output: `paired_G2e_vs_G0_seed1000.json`.

| statistic | G2 | G0 | diff | paired 95% CI | P(diff ≤ 0) | unpaired 95% CI |
|---|---|---|---|---|---|---|
| AUROC (J = 20, the paper's protocol) | 0.832 | 0.787 | +0.045 | **[−0.003, +0.086]** | 0.035 | [−0.014, +0.095] |
| AUROC, equal weight per episode | 0.857 | 0.813 | +0.044 | [+0.009, +0.077] | 0.006 | [−0.001, +0.088] |
| OOD flagged at 90% ID kept | 44.0% | 27.3% | +16.7 pt | **[−2.8, +28.9] pt** | 0.053 | [−5.2, +30.9] pt |

**With the paper's protocol, the 95% interval of the difference does not exclude zero, for either AUROC or OOD
flagged.** Only the equal-weight AUROC (a secondary statistic of ours, not the paper's) excludes zero. Pairing
helps little: the two policies drive different trajectories from the same initial state, so per-episode scores are
only weakly correlated. The J-subsampling itself is a minor source of variance (sd 0.004 AUROC).

The same test for the padding fix alone (G2_e minus G1_e, `paired_G2e_vs_G1e_seed1000.json`): AUROC +0.033
[−0.015, +0.069], equal-weight +0.025 [−0.007, +0.058], OOD flagged +17.7 pt [−0.5, +29.5]. The fix's effect on
detection is not resolved either; its clear effect is on task success (59% → 82%).

## 3. Was the step size chosen without OOD information?

* **The selection code is clean.** `geco_diagnose.py:229` picks `min(id_dist_median)`; `id_dist_median` comes only
  from Goal frames (`:225-227`). The OOD residual enters only `ood_auroc`, which is printed, not used.
* **But the selection was not blind in time.** The App. E closed-loop evaluations were launched before the sweep
  existed: G1 `_k10_e` resumed at 2026-12-02 04:33 UTC (`geco_g1_e_resume.log`), G2 `_k10_e` launched 05:23 UTC
  (`geco_g2_e_launch.log`), and the sweep code was committed at 06:49 UTC (`ccd411a`). App. E was adopted from the
  paper's text (a legitimate prior), and the sweep is a post-hoc consistency check, not a pre-registered selection.
  Chapter 64 line 63 ("The step sizes were chosen on in-distribution data alone") and README line 74 read as if
  the sweep made the choice.
* **The criterion barely separates the candidates.** "e" wins at 10.024 against geom:0.2:0.02:10 at 10.047 (0.2%),
  const:0.15 at 10.94. The per-frame sweep values are not saved (`geco_diagnose.py:239` drops `sweep|` keys), so
  the tie can't be bootstrapped. Another ID-only criterion, the ID residual median (also printed), would pick
  const:0.25 (offline OOD AUROC 0.904 instead of 0.933). The candidate list itself was written after App. E was
  known to work.
* What does hold: every schedule with early steps ≥ 0.1 and ≤ 0.3 gives offline OOD AUROC 0.87-0.94, so the
  conclusion "A.3 is too small, larger steps work" doesn't depend on the exact pick.

## 4. Padding fix, `patch_geco(zero_pad=True)` (`experiments/lerobot/variants.py`)

The padded dims are 0 everywhere they need to be:
* training: `eps = mask(...)` (`:826`); actions are zero-padded by SmolVLA's `prepare_action`, so
  `x = g·a + (1−g)·eps` (`:829`) and the target (`:830`) are 0 on dims 7-31;
* inference: the starting chunk (`:860`, `mask(x0)`, also for the new warm-start and best-of-N paths) and every
  update (`:843`);
* offline: `geco_diagnose.score_geco` and `sweep_geco` apply the same mask, and `a_star` is zero-padded.
The G2 train and eval logs print `zero_pad=True`, and the train command has `--geco-zero-pad`.

I found no other leak of the noise level: the time input is fixed at 0 (`t_input`), γ is drawn uniform inside the
patched forward (LeRobot passes `time=None`), the loss is cut to the 7 real dims in LeRobot, and steps past an
episode's end are copies of the last action (masked from the loss), not noise. What remains is intrinsic to GeCO:
‖x_γ‖ on the real dims depends on γ, as in the paper.

## 5. What a judge would object to

1. **"Beats the baseline" isn't supported at 95%** (section 2). The chapter's callout (line 57) says GeCO "beats"
   the baseline; the paired interval includes 0 for both of the paper's statistics. Suggest "matches or modestly
   exceeds (+0.045 AUROC, paired 95% CI −0.003 to +0.086)".
2. **"Verified" is generous.** Table 5's claim is a 0.93 vs 0.53 separation and 82-84% OOD flagged at 90% ID kept.
   On SmolVLA: 0.83 vs 0.79, and 44% flagged. The paper's online filters (App. D) flag 100% of ID episodes on our
   scale, so Time Saved isn't reproduced at all. "Partially reproduced: GeCO's residual works as an OOD score on a
   VLA, but neither the paper's margin nor its operating point carries over" is closer to the evidence.
3. **Forking paths.** Four GeCO configurations (G1/G2 × A.3/E) were evaluated closed-loop against one baseline
   configuration, and the best is reported as the headline. The baseline got no analogous search (one t = 1 sample
   per call; Diff-DAgger averages many timesteps).
4. **One training seed per model** (chapter line 666 says so). The seed-2000 re-run (section 6) is the first check
   of training noise.
5. **Scale.** 100 episodes per suite (paper 500), 10k training steps (paper's LIBERO policies 30k), a 50-step chunk
   (paper 16), τ never triggers (all calls use all 10 steps), so "adaptive early exit" isn't exercised.
6. Offline diagnostics use Goal training frames as ID (already noted in the chapter).

7. τ never fires: with App. E step sizes the smallest final residual is 1.32 (Goal) against τ = 0.71, so every
   call runs all 10 steps. App. E's own VLA threshold is τ_opt = 1.5, which we don't use (we use App. A.3's 0.4,
   rescaled).

## 6. Seed-2000 re-run (`SEED2000.md`)

G0 0.761 [0.726, 0.798], G2 0.849 [0.810, 0.885]. Paired difference **+0.088 [+0.041, +0.131]**, OOD flagged
+26.3 pt [+12.3, +44.2]: with this seed both intervals exclude zero. The mean over the two seeds is +0.064 AUROC
[+0.033, +0.095] and +20.9 pt flagged [+9.5, +32.1].

## Bottom line

The conclusion doesn't break, but seed 1000 alone didn't support it. With one seed, the paper's protocol gave a
difference whose 95% interval touched zero. A second training seed reproduces the direction with a larger
margin, and the two-seed average excludes zero. Suggested wording: "On SmolVLA, GeCO's residual is a better OOD
score than the FM-loss baseline by about 0.06 AUROC (two training seeds, 100 episodes per suite); the paper's 0.93
vs 0.53 and its online filters do not carry over." Also correct the step-size selection story (section 3) and keep
"verified" scoped to "GeCO beats the FM-loss baseline", not to Table 5's numbers.
