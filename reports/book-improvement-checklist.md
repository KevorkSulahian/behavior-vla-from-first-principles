# Book improvement checklist

**Status:** Depth rework in progress (section F). Chapter 09 approved as the template; chapter 00 rewritten. Final verification (E) must be re-run after the rework. Reader pilots (B1–B4) pending.

## How we’ll work

- [x] Foundations (00–07) and the remaining checklist selected for implementation.
- [x] For each approved item, make the change, verify it, and report what changed and what passed.
- [x] Track verified items individually. The request to finish the remaining todos authorized the rest as a batch.

## A. Establish the reading path

- [x] **A1. Reconcile the README, roadmap, and book contents.** A new reader can find the starting point, distinguish the educational and historical tracks, and see which results are available. Account for module 26 using repository evidence or record the gap as unresolved.
- [x] **A2. Reconcile chapter and notebook coverage.** Every configured chapter has a downloadable notebook or an explicit prose-only designation. A repeatable check identifies future gaps.
- [x] **A3. Verify the notebook reading experience.** From a documented fresh environment, open a representative notebook, execute it in order, view its figures, locate its evidence, and reach its exercise. Record repairs needed across the book.

## B. Pilot three chapters

Each pilot counts toward its corresponding chapter in C. Check both entries when the pilot passes.

- [ ] **B1 · Chapter 06, Cholesky.** Test whether a reader can move from a hand calculation to a sampling experiment and explain a failure case.
- [ ] **B2 · Chapter 18, mixed-layer KV.** Test whether showing the central operation inline helps a reader implement it, change it, and diagnose an axis error.
- [ ] **B3 · Chapter 28, radio and popcorn.** Test whether a reader can reach a defensible conclusion from saved episode evidence on a CPU-only machine.
- [ ] **B4 · Review the pilots together.** Inspect rendered pages and fresh-kernel notebooks, collect reader feedback on the closing tasks, and agree on patterns for the remaining chapters.

## C. Complete the chapters one by one

Each chapter has three checkboxes. Use the two indented boxes to track the editorial passes independently. Check the chapter itself once both passes and its closing task meet the completion criteria. This applies to all 40 chapters, including the Chapter 06 pilot.

**Depth and sources.** Identify what a reader needs to understand the topic on its own. Expand thin explanations with a derivation, worked example, annotated record, or decision exercise suited to the chapter. Find relevant papers, technical blogs, talks, videos, or documentation. Read or watch the material used, explain its specific contribution in original prose, link directly to it, and credit its creators both where it is used and in the end-of-book references. For a video, link the relevant timestamp when available.

**Paper and transcript references.** Credit Larchenko, Zarin, and Karnatak for the paper that inspired the book in the introduction and bibliography. Review every chapter occurrence of `larchenko2025behavior`, `transcript`, and prose such as “the authors” or “in the talk.” Teach established ideas directly and cite sources for those ideas. Remove boilerplate credits and generic reference lists that repeatedly invoke the paper or transcript. Retain a local attribution when explaining a specific implementation in the authors’ codebase or a novel contribution of their work. Link to the pinned code or the precise paper section or transcript passage that supports the claim. Verify novelty before describing a technique as an invention; a project-specific use can be attributed through its code. Preserve the underlying provenance records.

### Foundations

- [x] **00 · Reproducibility.** Trace a disputed claim from transcript through paper to pinned code. Assign a status and cite the evidence.
  - [x] Depth, external sources, links, and credits reviewed.
  - [x] Paper, code, and transcript attributions reviewed.
- [x] **01 · BEHAVIOR and R1Pro.** Annotate an observation and action vector. Predict the physical effect and units of changing one component.
  - [x] Depth, external sources, links, and credits reviewed.
  - [x] Paper, code, and transcript attributions reviewed.
- [x] **02 · Frames and control.** Transform a point between camera and robot frames, round-trip it, and diagnose an inverse-direction error.
  - [x] Depth, external sources, links, and credits reviewed.
  - [x] Paper, code, and transcript attributions reviewed.
- [x] **03 · Imitation learning.** Fit a toy policy and explain how low demonstration error can coexist with poor rollout behavior after a perturbation.
  - [x] Depth, external sources, links, and credits reviewed.
  - [x] Paper, code, and transcript attributions reviewed.
- [x] **04 · Linear algebra.** Calculate one policy-shaped matrix output by hand and detect a transpose error that passes a shape check.
  - [x] Depth, external sources, links, and credits reviewed.
  - [x] Paper, code, and transcript attributions reviewed.
- [x] **05 · Probability and covariance.** Compute a small covariance matrix and predict what changes when one column is shuffled.
  - [x] Depth, external sources, links, and credits reviewed.
  - [x] Paper, code, and transcript attributions reviewed.
- [x] **06 · Cholesky (pilot B1).** Derive a 2D factor, generate correlated samples, verify empirical covariance, and explain a singular-input failure.
  - [x] Depth, external sources, links, and credits reviewed.
  - [x] Paper, code, and transcript attributions reviewed.
- [x] **07 · Calculus and optimization.** Check an action-loss gradient numerically, take an update, and explain why an oversized step increases loss.
  - [x] Depth, external sources, links, and credits reviewed.
  - [x] Paper, code, and transcript attributions reviewed.

### Policy architecture, training, and inference

- [x] **08 · Transformers.** Calculate one query’s attention weights and predict the output change after editing a mask entry.
  - [x] Depth, external sources, links, and credits reviewed.
  - [x] Paper, code, and transcript attributions reviewed.
- [x] **09 · VLM and action expert.** Trace observation and noisy-action tokens through a minimal forward pass to predicted action velocity.
  - [x] Depth, external sources, links, and credits reviewed.
  - [x] Paper, code, and transcript attributions reviewed.
- [x] **10 · Flow matching.** Connect interpolation, target velocity, and integration in one trajectory. Diagnose a reversed integration sign.
  - [x] Depth, external sources, links, and credits reviewed.
  - [x] Paper, code, and transcript attributions reviewed.
- [x] **11 · π0 and FAST.** Encode and decode an action sequence, measure reconstruction error, and explain the two policy training targets.
  - [x] Depth, external sources, links, and credits reviewed.
  - [x] Paper, code, and transcript attributions reviewed.
- [x] **12 · Action chunks.** Extract an episode-end chunk, identify padded steps, and verify normalization and inversion on valid steps.
  - [x] Depth, external sources, links, and credits reviewed.
  - [x] Paper, code, and transcript attributions reviewed.
- [x] **13 · Task embeddings.** Hold an observation fixed, switch the task ID, and explain how conditioning changes the prediction.
  - [x] Depth, external sources, links, and credits reviewed.
  - [x] Paper, code, and transcript attributions reviewed.
- [x] **14 · System 2.** Trace stage evidence and tracker state through an ambiguous sequence. Identify the first distinguishing observation.
  - [x] Depth, external sources, links, and credits reviewed.
  - [x] Paper, code, and transcript attributions reviewed.
- [x] **15 · Attention isolation.** Perturb a protected token, measure the effect, and locate the path opened by relaxing one mask restriction.
  - [x] Depth, external sources, links, and credits reviewed.
  - [x] Paper, code, and transcript attributions reviewed.
- [x] **16 · Gripper retry.** Annotate a retry timeline and predict the next command when a signal crosses a rule boundary.
  - [x] Depth, external sources, links, and credits reviewed.
  - [x] Paper, code, and transcript attributions reviewed.
- [x] **17 · Correlated flow matching.** Estimate a chunk covariance, compare noise draws, and state the scope of the existing toy ablation.
  - [x] Depth, external sources, links, and credits reviewed.
  - [x] Paper, code, and transcript attributions reviewed.
- [x] **18 · Mixed-layer KV (pilot B2).** Implement a three-layer mix inline, verify identity initialization, and use an asymmetric matrix to catch a source/destination swap.
  - [x] Depth, external sources, links, and credits reviewed.
  - [x] Paper, code, and transcript attributions reviewed.
- [x] **19 · Multi-sample flow matching.** Measure how gradient variance changes with repeated noise draws and distinguish those draws from independent demonstrations.
  - [x] Depth, external sources, links, and credits reviewed.
  - [x] Paper, code, and transcript attributions reviewed.
- [x] **20 · FAST auxiliary loss.** Backpropagate each loss separately and identify which parameters receive gradients when the auxiliary weight changes.
  - [x] Depth, external sources, links, and credits reviewed.
  - [x] Paper, code, and transcript attributions reviewed.
- [x] **21 · Real-time chunking.** Build an observation-to-execution timeline and measure the discontinuity introduced by a delayed handoff.
  - [x] Depth, external sources, links, and credits reviewed.
  - [x] Paper, code, and transcript attributions reviewed.
- [x] **22 · Correlated inpainting.** Compute a two-coordinate correction, verify the fixed prefix, and predict the free coordinate as correlation crosses zero.
  - [x] Depth, external sources, links, and credits reviewed.
  - [x] Paper, code, and transcript attributions reviewed.
- [x] **23 · Action compression.** Compare a smooth action with a brief gripper event and identify when compression loses an important transition.
  - [x] Depth, external sources, links, and credits reviewed.
  - [x] Paper, code, and transcript attributions reviewed.

### Historical reproduction and evaluation

Use saved evidence on the default lab path. Put prerequisites and compute costs beside optional live-run instructions.

- [x] **24 · Checkpoint reproduction.** Verify an asset identifier, input contract, and inference output. State what the smoke run establishes.
  - [x] Depth, external sources, links, and credits reviewed.
  - [x] Paper, code, and transcript attributions reviewed.
- [x] **25 · Simulator smoke.** Compare a usable render with a dropout and identify the earliest evidence that makes an episode unsuitable for policy evaluation.
  - [x] Depth, external sources, links, and credits reviewed.
  - [x] Paper, code, and transcript attributions reviewed.
- [x] **27 · First rollout.** Reconstruct one episode from reset to termination and cite the first observable failure.
  - [x] Depth, external sources, links, and credits reviewed.
  - [x] Paper, code, and transcript attributions reviewed.
- [x] **28 · Radio and popcorn (pilot B3).** Align frames, stages, and goal traces for two cases. Defend a failure interpretation and name evidence that could change it.
  - [x] Depth, external sources, links, and credits reviewed.
  - [x] Paper, code, and transcript attributions reviewed.
- [x] **29 · LIBERO warm-up.** Recompute a result and its interval from episode records. Identify which BEHAVIOR interfaces still need testing.
  - [x] Depth, external sources, links, and credits reviewed.
  - [x] Paper, code, and transcript attributions reviewed.
- [x] **30 · Baselines.** Inspect two candidate policies’ observation and action contracts and justify accepting, adapting, or excluding each comparison.
  - [x] Depth, external sources, links, and credits reviewed.
  - [x] Paper, code, and transcript attributions reviewed.
- [x] **31 · Metrics.** Calculate episode `q_score`, binary success, and aggregate results from predicate traces, including a partial-credit episode.
  - [x] Depth, external sources, links, and credits reviewed.
  - [x] Paper, code, and transcript attributions reviewed.
- [x] **32 · Failure taxonomy.** Label two clear cases and one ambiguous case, with evidence, confidence, and the next observation needed.
  - [x] Depth, external sources, links, and credits reviewed.
  - [x] Paper, code, and transcript attributions reviewed.
- [x] **33 · Ablations.** Reconstruct one comparison from run records, check matched conditions and seeds, and write the strongest supported conclusion.
  - [x] Depth, external sources, links, and credits reviewed.
  - [x] Paper, code, and transcript attributions reviewed.
- [x] **34 · Leakage audit.** Trace a privileged field through preprocessing and demonstrate detection when a toy policy accesses it.
  - [x] Depth, external sources, links, and credits reviewed.
  - [x] Paper, code, and transcript attributions reviewed.
- [x] **35 · Capstone.** Submit one reproduced measurement, one sourced historical claim, one failure diagnosis, and one evidence-backed limitation against a published rubric.
  - [x] Depth, external sources, links, and credits reviewed.
  - [x] Paper, code, and transcript attributions reviewed.
- [x] **36 · Locked extension.** Use a concise gate checklist to decide whether the prerequisites are met and identify the route into Chapter 40.
  - [x] Depth, external sources, links, and credits reviewed.
  - [x] Paper, code, and transcript attributions reviewed.

### Extensions

- [x] **37 · Model zoo.** Choose a model under a compute budget and data contract, and identify a comparison the records cannot support.
  - [x] Depth, external sources, links, and credits reviewed.
  - [x] Paper, code, and transcript attributions reviewed.
- [x] **38 · PiBehavior-lite.** Run a tiny configuration from batch to parameter update, change one mechanism, and record the comparison.
  - [x] Depth, external sources, links, and credits reviewed.
  - [x] Paper, code, and transcript attributions reviewed.
- [x] **39 · VLA anatomy.** Trace a shared batch through two configurations and explain changes in representations, trainable parameters, and gradients.
  - [x] Depth, external sources, links, and credits reviewed.
  - [x] Paper, code, and transcript attributions reviewed.
- [x] **40 · JEPA and world models.** Run a CPU-sized prediction illustration and specify a proposed experiment with a baseline, collapse diagnostic, and decision criterion.
  - [x] Depth, external sources, links, and credits reviewed.
  - [x] Paper, code, and transcript attributions reviewed.

## D. Apply the completion check to every chapter

- [x] Explain why the mechanism works, develop a worked example, and explore a boundary case. Where external material adds depth, summarize its specific contribution in original prose, link and credit the creator in the chapter, and include the source in the end bibliography.
- [x] The opening gives the reader a concrete question and the prerequisites needed to answer it.
- [x] The central calculation, implementation, or evidence inspection appears beside its explanation in the chapter.
- [x] The reader makes a prediction or decision, checks it against an observable result, and interprets what happened.
- [x] The closing task has a checkable answer, test, evidence requirement, or rubric. Reuse existing starters, hints, and solutions where applicable.
- [x] Identify toy results, historical measurements, and proposed experiments at the point of use.
- [x] The rendered page is readable. For executable chapters, the generated notebook runs from a fresh kernel on the documented default path.

## E. Final book verification

- [x] Render the complete book and regenerate the distributable notebooks.
- [x] Run the default CPU notebook path and applicable repository tests.
- [x] Check chapter navigation, figure paths, cross-references, exercise links, and evidence links in both editions.
- [x] Reconcile the glossary, prerequisite graph, troubleshooting guide, and roadmap with the finished chapters.
- [x] Publish a completion summary identifying what was executed, what was inspected from saved evidence, and which live experiments remain open.

## Completion record

- **Execution.** A fresh environment created with `uv sync --frozen` validated and executed 40 notebooks on CPU. The repository’s default test suite passed 163 tests. On 2026-11-26, `make book` rendered 47/47 pages; `make test-slow` passed 40 fresh-kernel notebooks; `make book-check` verified links and downloads for 40 chapters; no chapter overflowed at 390 px or 1200 px. `make lint` has 19 pre-existing findings in files outside this work. The short Module 36 notebook contains a design gate.
- **Pilot answer checks.** For 06, perfectly correlated coordinates leave zero residual variance at the second pivot; identity shrinkage restores a positive pivot. For 18, the asymmetric mix maps [10, 20, 30] to [30, 20, 30]; its transpose yields [0, 20, 40]. For 28, the first flagged head-camera frames were 0 (radio 242) and 1 (popcorn 59); their first logged stage advances occurred at wrapper steps 60 and 2220. The saved terminal scores are zero in both cases.
- **Evidence inspected.** The historical chapters read checked-in checkpoint manifests, inference smoke records, simulator diagnostics, stage logs, episode metrics, LIBERO trial records and saved toy ablations. The Chapter 28 camera measurements were checked against the local original videos. Its printed measurements and figures remain usable without the videos.
- **Live work.** Renderer-valid BEHAVIOR trials, paired closed-loop comparisons, full retraining and proposed extension experiments remain open under their respective gates. The educational notebooks run on CPU using recorded evidence.
- **Reader pilot.** The three answer checks above have been exercised technically. B1–B4 retain their reader acceptance criteria. The reader has not attempted the pilots yet.

## F. Depth rework (reopened 2026-11-26)

User review found the C-section depth passes were not done to standard: explanations too short, too few researched sources, weak worked examples, and project-internal bookkeeping presented as teaching content (e.g. Chapter 00's Pitfalls and Practice are about claim IDs and link hygiene). The C checkboxes above overstate the state of the chapters until this section is complete.

**Standard per chapter.** Teach the topic in depth from researched sources (papers, technical blogs, documentation, well-known videos), each read and linked at the point of use with its specific contribution stated; tie mechanism claims to pinned code lines; use worked examples that compute something real and teach the mechanism (predict, run, interpret); end with a short summary and a "Sources and further reading" list.

**Videos.** For each chapter topic, run a web search (e.g. "<topic> explained video") and take the top, most-viewed or best-known video results it returns. Cite them from the search listing (title, creator, link). Do not open youtube.com pages directly. Add a timestamp only when the listing shows one. Look first for the well-known teaching channels and search for them by name per topic: Andrej Karpathy (Neural Networks: Zero to Hero, Intro to LLMs), 3Blue1Brown, Yannic Kilcher, Umar Jamil, StatQuest, Steve Brunton (control and dynamics), and lecture series such as Stanford CS231n/CS224n/CS25, MIT 6.S191 and Berkeley CS285 (robot learning). Prefer the creator's own site when it hosts the video page (e.g. 3blue1brown.com). Most chapters should have at least one such video.

- [x] **09 · VLM and action expert (template chapter, approved by the user 2026-11-28).** Rewritten: SigLIP patching, PaliGemma prefix-LM, parameter-budget calculation from pinned configs, two-stream attention implemented and verified, two routes from image to action, MoE vs modality experts table, AdaRMS zero-init gate, knowledge insulation (shipped config off), per-decision compute budget, 9 new bibliography entries. Rendered and notebook passes from a fresh kernel. Videos added from web-search listings (ViT and CLIP by Yannic Kilcher, PaliGemma from scratch by Umar Jamil, IBM's MoE explainer, Sergey Levine on TWIML), inline and in a Videos list. Signed off as the pattern.
- [x] **00 · Reproducibility.** Rewritten to the template: evidence ladder; git object model with a blob hash computed by hand and matched to git; submodule pin and fork URL; defaults vs config vs README (knowledge insulation, batch size, C-TRAIN-001); 690 vs 960 resolved by calculation and a padded-Cholesky test; float non-associativity; Henderson-style ten-seed split experiment and bootstrap CI (Agarwal); the claim ledger explained briefly. 5 new bibliography entries; videos: MIT Missing Semester git lecture, Computerphile floating point (Tom Scott), Joelle Pineau EPFL talk.
- [x] Apply the agreed pattern to the remaining 38 chapters, one at a time, and re-run section E afterwards. Progress (one commit per chapter):
  - [x] 01 · BEHAVIOR and R1Pro
  - [x] 02 · Frames and control
  - [x] 03 · Imitation learning
  - [x] 04 · Linear algebra (adds `scripts/derive_correlation_summary.py` and `artifacts/tables/real_action_correlation_summary.json` so later chapters use real statistics on the default path)
  - [x] 05 · Probability and covariance
  - [x] 06 · Cholesky (pilot chapter extended, not replaced)
  - [x] 07 · Calculus and optimisation
  - [x] 08 · Transformers
  - [x] 09 · VLM and action expert (template)
  - [x] 10 · Flow matching
  - [x] 11 · π0 and FAST (summary file extended with per-timestamp std and quantiles)
  - [x] 12 · Action chunks (corrects the random-walk claim: real sigma grows almost linearly; documents that LeRobot's is_pad flag is unused)
  - [x] 13 · Task embeddings (adds `scripts/derive_task_summary.py` and `artifacts/tables/challenge_tasks_summary.json`)
  - [x] 14 · System 2 (finding: the voting tracker is fragile to neighbour-stage errors; an HMM filter is not, in simulation)
  - [x] 15 · Attention isolation (multi-hop reachability through 18 layers)
  - [x] 16 · Gripper retry
  - [x] 17 · Correlated flow matching (shortcut computed on the real temporal correlation; attribution to the report's own claims)
  - [x] 18 · Mixed-layer KV (pilot extended: ELMo, probing, GR00T/SmolVLA precedents; identity-init demonstration)
  - [x] 19 · Multi-sample FM (law of total variance; compute-optimal K from the real cost ratio)
  - [x] 20 · FAST auxiliary loss (new claim C-LOSS-003: `freeze_vision_backbone` does not freeze SigLIP)
  - [x] 21 · Real-time chunking (RTC paper read; source registry entries S-RTC, S-FAST, S-FM, S-SMOLVLA, S-GR00T updated)
  - [x] 22 · Correlated inpainting (seam experiment with exact Gaussian velocity on the real temporal correlation)
  - [x] 23 · Action compression (tracking lag under speed-up; time budget; SAIL)
  - [x] 24 · Checkpoint reproduction (parameter accounting leaves ~0.18 B unexplained, set as an exercise; checkpoints 2 and 4 compared from saved extracts)
  - [x] 25 · Simulator smoke (dropout characterised: clustered spells, threshold gap, ~47% blind decisions)
  - [x] 13, 18 revisited with real checkpoint-4 parameters
  - [x] 27 · First rollout (time split; stage oscillation)
  - [x] 28 · Radio and popcorn (pilot corrected: rollbacks are the tracker's, not the radio rule; evidence limits)
  - [x] 29 · LIBERO warm-up (Wald vs Wilson, binomial test, task-clustered bootstrap, power)
  - [x] 30 · Baselines (what each family is; leaderboard gap tested)
  - [x] 31 · Metrics (partial credit vs binary sample sizes; Goodhart variants)
  - [x] 32 · Failure taxonomy (all 21 LIBERO-Object failures of A3 labelled with evidence; Cohen's kappa)
  - [x] 33 · Ablations (McNemar by hand, Holm, power simulation)
  - [x] 34 · Leakage audit (split, scene-overlap and normaliser audits of our own runs; finding: GeCO normalises with whole-dataset statistics)
  - [x] 35 · Capstone (results classified by kind of reproduction)
  - [x] 36 · Extensions (gate table from evidence; pre-registration and forking paths on the six GeCO configurations)
  - [x] 37 · Model zoo (first-frame task identification over all 1,693 demonstrations)
  - [x] 38 · PiBehavior-lite
  - [x] 39 · VLA anatomy (probes on the pretrained model, A3 and C3; control-task caveat)
  - [x] 40 · JEPA and world models (best-of-K against proposal correlation; a measured D3 analogue from the GeCO runs)
  - [x] Labs 41–63: a summary and a sources list for each
  - [x] Re-run section E (2026-12-04): `make book` renders all pages; `pytest` 222 passed, 1 skipped; `pytest -m slow`
    executes all 64 chapter notebooks from fresh kernels; `make book-check` verifies links and downloads for 64
    chapters; `scripts/check_overflow.py` finds no page overflow at 390 px or 1200 px across 71 pages, after fixing
    long MathJax formulas, cross-reference chips and reference URLs in `book/styles.css`; GitHub CI (cpu) green.
