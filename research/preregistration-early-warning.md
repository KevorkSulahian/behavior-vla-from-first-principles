# Pre-registration: GeCO early warning, re-tested on fresh episodes

Written 2026-12-15, before any of the runs below. It is committed before the first run starts. The analysis
code is `src/behavior_course/metrics/early_warning.py` (imported as `EW`); the context is book Chapter 38
(`book/chapters/42-residual-washout-early-warning.qmd`).

## Why

The first analysis of the GeCO cross-scale runs read every number off the same few episodes it reported. Rebuilt
with stricter rules (Chapter 38), the open questions are:

1. Does the first-update residual $r_1$ warn of failure **within a task**? π0.5 gave 0.65 [0.40, 0.87] on 54 pairs.
2. Does the online $r_1$ alarm stop failing episodes earlier than a timer and a task prior, with its threshold set
   on other episodes?
3. Does escalating from MiniVLA-GeCO to SmolVLA on a residual spike beat a handoff at random calls of the same
   frequency and timing?

## Data: exploration vs test

The episodes already analysed are the **exploration** set: they are used only to set thresholds. All claims are
decided on **test** episodes that did not exist when this was written.

| Model | Exploration (existing) | Test (new) | Where it runs |
|---|---|---|---|
| π0.5 FM and GeCO, seeds 1000/2000 | LIBERO-Long episodes 0-4 per task | episodes 5-24 per task (200 per model); Spatial 10 per task | Lor, L40S |
| SmolVLA G0 (FM) and G2 (GeCO, App. E, K10), seed 1000 | LIBERO-Goal episodes 0-9 per task | episodes 10-24 per task (150 per model) | local GPU |
| MiniVLA-GeCO `geco_corr_s0` | scenes 0-4 (all analyses so far); calibration scenes 5-14 (new, threshold only) | scenes 15-39 (250 per arm) | local |

The new evaluations run episodes 0-24 (π0.5, SmolVLA) with the same evaluation seed. The overlapping episodes
check determinism against the existing files and are then dropped.

## Fixed analysis (no choices left after seeing test data)

* **Score:** GeCO $r_1$ (residual after the first refinement update, `k=1`); FM: the Diff-DAgger loss. The episode
  score is the mean over the **first 10 planning calls**. MiniVLA logs only the final residual of each call, so it
  uses that residual.
* **Primary:** the within-task failure AUROC (`EW.stratified_auroc`, failure = positive, strata = task x model seed),
  with a 95% bootstrap interval (2,000 resamples of episodes within seed).
  **Decision:** within-task warning is supported if the lower bound exceeds 0.5; refuted if the upper bound is below
  0.6; otherwise inconclusive.
* **Secondary:**
  * the pooled failure AUROC next to the task prior, taken from the *exploration* episodes of the same model;
  * the OOD AUROC (Long vs Spatial, first 10 calls);
  * the online alarm (`EW.alarm`, 3-call moving average, keep = 0.95). Its threshold is calibrated on the
    *exploration* episodes of the same model (`calibrate=`), then applied to the test episodes. Report successes
    kept, failures stopped early and failing steps saved, overall and for failures in tasks the model solves at
    least once in the test set, against a timer (call count) and the task prior, calibrated the same way.
* **Task success** (π0.5 FM vs GeCO, SmolVLA G0 vs G2): `EW.paired_difference` on the test episodes; the π0.5 seeds
  are pooled.

## Escalation (MiniVLA → SmolVLA G2n)

* **Calibration:** plain `geco_corr_s0` on scenes 5-14 (100 episodes). The threshold is the **70th percentile of
  the per-episode maximum call residual among successful calibration episodes**, so that about 30% of successful
  episodes would hand off. Computed by script, rounded to 3 decimals, written to
  `artifacts/geco_minivla/prereg_threshold.json`.
* **Test, scenes 15-39, three arms on the same scenes:**
  1. baseline: MiniVLA only;
  2. residual: hand off for the rest of the episode at the first call whose residual exceeds the threshold;
  3. random: hand off at a call taken from the residual arm's handoff calls, shuffled across the 250 episodes
     (`numpy.random.default_rng(0).permutation`; never if the drawn episode did not hand off).
* **Primary contrast:** residual vs random, paired by scene, exact McNemar test and paired 95% interval. Secondary:
  each arm vs baseline, and the share of steps run by MiniVLA.

## Reporting

Every number above is reported whatever it shows, in Chapter 38 under "A pre-registered re-test", next to the
exploration numbers. A deviation from this document (a crash, a run cut short) is listed there with its reason.

## Amendment 1 (2026-12-15, before any π0.5 test episode was run)

Lor reported that the four original π0.5 checkpoints no longer exist: the cloud VM was deleted after the first
run, and only the JSON and log files were kept. The four models are **retrained** with the identical command
(`run_all.py` defaults, same seeds); LeRobot training is not bit-deterministic, so these are new models.
Consequences, fixed before their evaluation:

* **Exploration set for π0.5:** episodes 0-4 per task of the retrained models' 25-episode LIBERO-Long run. We have not
  seen them; they set the alarm thresholds and the task prior. **Test set:** episodes 5-24, as before. Spatial:
  episodes 5-9 of the 10-episode run.
* The determinism check (re-run episodes 0-4 against the original files) no longer applies. Instead, the original
  and retrained models are compared on episodes 0-4, paired by scene, as a measure of run-to-run variation. It is
  descriptive only.
* Results go to `experiments/results/pi05_geco_retrain/<run>/`, so the original files are not overwritten. The
  original three evaluations (`n=5`) are not re-run; the 25- and 10-episode runs contain those scenes.
* Training logs of the retrained runs (`train.log`, `run.json`, `train_meta.json`) are part of the deliverable, for
  the training curves.

## Amendment 2 (2026-12-15, after the π0.5 test results, before the SmolVLA and random-handoff results)

An independent audit (Gemini) of `analyse.py` against this document found three gaps. All are fixed; none changes a
pre-registered metric or decision rule:

1. **SmolVLA alarm baselines.** The timer and task-prior alarms specified above were computed for π0.5 only. They are
   now computed for SmolVLA too, before its results exist.
2. **Aggregation over seeds.** This document did not say how alarm rates combine over the two π0.5 seeds. The code
   averaged per-seed rates and thresholds. It now pools over episodes (each seed weighted by its count) and reports
   the per-seed thresholds as applied. On the π0.5 results already seen this moved r1's saved steps from 40.0% to
   40.2%; both versions are disclosed.
3. **Baselines on each method's episodes.** The timer and task prior are now computed on the FM episodes as well as
   the GeCO episodes, so each detector is compared with baselines on its own episodes.
