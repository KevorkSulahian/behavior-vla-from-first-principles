# Master Research-and-Implementation Plan for Reproducing the 2025 BEHAVIOR Challenge Winning VLA

## Research ground truth and scope

The primary narrative source is the timestamped transcript you uploaded. I can access that text and search it in full; I have **not watched the YouTube recording itself**. The transcript covers the complete technical walkthrough from the BEHAVIOR/OmniGibson overview through data, π₀.₅ adaptation, System 2, correlated flow matching, mixed-layer attention, training tricks, inference tricks, leaderboard analysis, autonomous rollouts, failure analysis, and the closing discussion of future work. fileciteturn1file2 fileciteturn1file9

The central reproduction target is the 2025 Robot Learning Collective solution built on Physical Intelligence's π₀.₅. The published implementation replaces free-form language conditioning with 50 learned task embeddings, uses 224×224 RGB observations and proprioception, predicts 30-step delta-action chunks, adds timestamp-dependent normalization, stage-conditioned System 2 logic, correlated flow-matching noise, trainable mixing of VLM KV caches, 15 action-expert samples per expensive VLM forward pass, FAST auxiliary supervision, correlation-aware chunk inpainting, action compression, and grasp-retry heuristics. The repository also provides four specialized final checkpoints and pins BEHAVIOR-1K and OpenPI as submodules. citeturn595688view0turn347860search0

The official dataset currently reports 10,000 episodes at 30 FPS and approximately 1.95 TB. Its dataset card describes nine video streams because RGB, depth, and segmentation streams are represented separately; the winning policy uses the three RGB camera views and omits the extra visual modalities. The smaller author's RGB-only training dataset is intended to reduce storage substantially, while the original repository describes it as roughly 260 GB. citeturn595688view4turn595688view0

The final model repository contains four checkpoints mapped to fixed task-ID subsets; checkpoint 4 is exclusively task ID 40. The learning repository should derive the human-readable task mapping from the pinned BEHAVIOR code at build time instead of assuming a remembered mapping. citeturn595688view5

The challenge ranking metric is **q_score**, the mean fraction of goal predicates satisfied, averaged first across evaluation episodes for each task and then across the 50 tasks. Binary task success is a separate metric. This distinction matters because the paper reports approximately 0.260 q_score and about 0.112–0.124 binary success, while the GitHub README uses the phrase “26% success rate.” The teaching materials should explicitly correct this terminology everywhere. citeturn909403view4turn595688view0 The transcript independently states that the ~26% score includes partial completion and that complete task success was approximately 11–12%. fileciteturn1file1

The published paper gives several implementation details beyond the simplified spoken explanation. Stage classification uses a 15-class linear head over a 2048-dimensional VLM representation, with invalid stage indices masked for tasks having fewer stages. Task and stage information are fused into five task-related tokens. citeturn909403view0 The paper also specifies per-timestamp normalization equations and excludes velocities and gripper positions from that normalization. citeturn909403view1

Correlated flow matching operates on a flattened \(30\times23=690\)-dimensional action chunk. The training-set correlation/covariance matrix is shrunk toward the identity with \(\beta=0.5\), Cholesky factorized, and used to transform standard Gaussian noise. citeturn909403view2 The transcript's pedagogical example uses adjacent temporal correlation of 0.9999 to demonstrate why an action-denoising model can exploit temporal smoothing as a shortcut. fileciteturn1file2

The inference method predicts 30 actions, executes 26, retains four for overlap, propagates overlap corrections into the remaining 26 future actions through the correlation structure, and applies the constraint only in the earlier part of denoising. The paper makes this precise: the overlap corresponds to 92 dimensions, the remaining trajectory to 598 dimensions, and the propagation matrix is

\[
M_{\mathrm{corr}}
=
\Sigma_{\mathcal U\mathcal O}
\Sigma_{\mathcal O\mathcal O}^{-1}.
\]

Inpainting is applied while \(t>0.3\), corresponding to the first 70% of the reverse trajectory under their time convention. citeturn909403view3 The transcript describes the same mechanism qualitatively and emphasizes that later observations may legitimately cause the newly predicted chunk to deviate. fileciteturn1file7

The action-compression scheme executes the trajectory represented by 26 predicted steps in 20 simulator steps through cubic interpolation, giving the quoted 1.3× nominal speedup. fileciteturn1file0

Full-scale training is far outside an ordinary laptop-scale learning exercise. The transcript reports eight H200 GPUs and roughly two weeks for one pass through the dataset, while the paper describes large-scale parallel evaluation and states that a complete 500-episode evaluation would take around ten days on a single machine; their evaluation infrastructure scaled across 20 RTX 4090 systems and completed a full run in under two days. fileciteturn1file2 citeturn909403view4 This makes **checkpoint rollout reproduction**, **small exact-component experiments**, and **toy ablations** the appropriate first goals. Full retraining should remain an explicitly gated research experiment.

Physical Intelligence's original π₀ introduced a VLM plus continuous flow-matching action expert, while π₀.₅ extended the recipe toward broader open-world generalization and mobile manipulation. citeturn436556search7turn436556search0 The original Flow Matching paper formulates learning as vector-field regression along probability paths that can subsequently be integrated with numerical ODE solvers. citeturn436556academia8 Russ Tedrake's April 25, 2025 Stanford seminar is the talk referenced by the video for the action-sequence normalization idea; Stanford's event page confirms the talk and topic, while the exact timestamp containing the normalization discussion should be verified by the coding agent from the seminar recording or slides before quoting it. citeturn595688view7turn436556youtube9

## Important discrepancies the course must teach explicitly

A high-quality reproduction should treat discrepancies as a lesson in research engineering instead of quietly choosing one version.

| Topic | Transcript / README | Paper / implementation evidence | Required treatment |
|---|---|---|---|
| Leaderboard result | “26%” often described casually as success | q_score ≈ .26; binary success ≈ .11–.12 | Use **q_score** and **binary success** as distinct metrics everywhere. citeturn909403view4 |
| Stage tracker | Spoken explanation says start at zero, advance one stage after next-stage prediction appears 2 of last 3 times. fileciteturn1file5 | Paper includes additional skip/catch-up and rollback behavior | Build tests from the actual pinned source, and document the spoken simplified rule separately. |
| Stage prediction inputs | Transcript says stage prediction sees images + task embedding only. fileciteturn1file5 | Paper likewise states the classifier uses images + task ID, while its broader attention diagram includes state/stage tokens elsewhere in the model. citeturn909403view0turn909403view1 | Distinguish the **stage classifier computation** from the **prefix attention structure used for action prediction**. |
| Action mask | Spoken explanation gives block-level intuition | README/paper provide a more exact FAST/action-expert mask | Generate the exact mask from code and visualize it token by token. citeturn595688view0turn909403view1 |
| Training steps | README exposes a 200,000-step command | Later author clarification says the original broad training stage was around one epoch/~50k steps and README values serve as defaults/examples | Record exact checkpoint provenance where recoverable and avoid presenting README CLI defaults as historical competition settings. |
| Full dataset | Transcript says three camera videos plus depth and instance segmentation | HF card reports nine camera/video streams total | Explain modality decomposition and inspect feature names programmatically. citeturn595688view4 |
| Soft inpainting | Spoken explanation emphasizes allowing deviation | Paper says the overlap is hard constrained during each active inpainting step and becomes “soft” because constraints stop for the final 30% of denoising | Teach both meanings carefully and map them to code. citeturn909403view3 |
| Correlation matrix | Sometimes casually called covariance or correlation | Actions are normalized; paper computes a second-moment/sample covariance structure and treats it as action correlation structure | Define both terms mathematically and inspect the exact implementation. citeturn909403view2 |
| Model control compatibility | Referenced VLAs may appear architecturally comparable | R1Pro has a specific 23-D action/control interface and observation contract | Every baseline needs a verified embodiment adapter; a generic checkpoint is never assumed to control R1Pro directly. |
| Hardware | Paper reports inference testing on a desktop RTX 4090 with 24 GB | Your discussed laptop configuration is believed to have 16 GB | Agent must run `nvidia-smi` and profile before selecting a local inference path. |
| Repository setup | README offers `bash setup_remote.sh` | The script performs system-level setup operations | Agent must inspect it and reproduce changes safely in a container/VM before any host modification. |

This discrepancy-first approach is especially important because the original README itself currently says “26% success rate,” whereas the competition definition and paper clearly distinguish the q_score from binary completion. citeturn595688view0turn909403view4

## Copy-paste master prompt for Codex or another coding agent

The block below is designed to be pasted directly into a coding agent. It is intentionally strict about provenance, expensive operations, safety, reproducibility, and pedagogical quality.

```text
You are the lead research engineer, robotics educator, ML engineer, technical writer,
reproducibility engineer, and curriculum designer for a long-running project.

PROJECT NAME
============
behavior-vla-from-first-principles

MISSION
=======
Build a complete interactive, executable, beginner-friendly learning repository that
teaches me enough robotics, mathematics, machine learning, transformers, flow matching,
simulation, data engineering, and evaluation to understand and reproduce the 2025
BEHAVIOR Challenge winning solution by Ilia Larchenko, Gleb Zarin, and Akash Karnatak.

The repository must serve two goals simultaneously:

A. EDUCATIONAL REIMPLEMENTATION
I independently implement the important concepts from first principles using small,
understandable PyTorch examples and toy simulations.

B. HISTORICAL REPRODUCTION
I run the authors' actual JAX/OpenPI/PiBehavior implementation, published checkpoints,
and pinned BEHAVIOR/OmniGibson environment as faithfully as practical.

Keep those tracks visually and structurally separate throughout the project.

SOURCE OF TRUTH
===============
Primary narrative source:
- User-provided timestamped transcript:
  "How We Trained a Robot to Do 50 Household Tasks in Simulation
   (BEHAVIOR Challenge 1st place).txt"

Primary technical sources:
- Winning code:
  https://github.com/IliaLarchenko/behavior-1k-solution
- Technical report:
  https://arxiv.org/abs/2512.06951
- Project site:
  https://robot-learning-collective.github.io/winning-behavior-1k-challenge
- Winning checkpoints:
  https://huggingface.co/IliaLarchenko/behavior_submission
- Official 2025 challenge:
  https://behavior.stanford.edu/challenge/archive/2025/
- Official BEHAVIOR-1K:
  https://github.com/StanfordVL/BEHAVIOR-1K
- Official demonstrations:
  https://huggingface.co/datasets/behavior-1k/2025-challenge-demos
- Authors' 224x224 RGB dataset:
  https://huggingface.co/datasets/IliaLarchenko/behavior_224_rgb
- OpenPI:
  https://github.com/Physical-Intelligence/openpi

Primary related references to verify and register:
- π0 paper/blog
- π0.5 paper/blog
- FAST
- Flow Matching for Generative Modeling
- Real-Time Action Chunking
- DOT Policy
- SmolVLA
- NVIDIA GR00T release contemporaneous with the 2025 video
- Attention Is All You Need
- Sparsely-Gated Mixture-of-Experts
- Russ Tedrake:
  "A Careful Examination of Multitask Transfer in TRI's Large Behavior Models
   for Dexterous Manipulation", Stanford Robotics Center, Apr 25 2025

Never describe yourself as having watched the YouTube video.
The transcript is the primary source for the video's spoken content.

ABSOLUTE RULE: VERIFY BEFORE IMPLEMENTING
=========================================
For every reproduction component:

1. Locate the claim in the transcript.
2. Locate corresponding paper section/equation.
3. Locate corresponding source code symbol.
4. Record the exact repository commit.
5. Create a permanent GitHub permalink when possible.
6. Record relevant configuration values.
7. Write a tiny test demonstrating your interpretation.
8. Only then implement the teaching version.

If transcript, paper, README, code, checkpoint metadata, challenge docs, or current
software interfaces disagree:
- create a CONFLICT entry;
- describe each version precisely;
- inspect the pinned implementation;
- prefer executable historical code for "what actually ran";
- preserve other explanations as historical/documentation variants;
- never silently resolve a contradiction.

CLAIM STATUS SYSTEM
===================
Every material technical statement in lessons must carry one of:

VERIFIED_CODE
VERIFIED_PRIMARY_DOC
VERIFIED_TRANSCRIPT
VERIFIED_CHECKPOINT
CONFLICT
TOY_ANALOGUE
PROPOSED_ABLATION
OPTIONAL_EXTENSION
UNVERIFIED

Store these in:
research/claims.yaml

A claim record must contain:
- id
- claim
- status
- transcript_timestamp
- paper_section
- paper_equation
- repo
- commit
- file
- symbol
- permalink
- external_source
- verified_date
- verifier_notes
- lesson_ids
- tests
- open_questions

TRACEABILITY MATRIX
===================
Maintain:
research/traceability.csv

Required columns:
claim_id
concept
transcript_timestamp
paper_section
equation
repo
commit
file
symbol
permalink
lesson
educational_code
historical_code
unit_test
integration_test
figure
exercise
verification_status
conflict_notes

The repository is incomplete until every major lesson maps back to primary evidence.

PHASE 0 — EVIDENCE FREEZE
=========================
Before writing lessons:

A. Clone the winning repository with submodules.
B. Record:
   git rev-parse HEAD
   git submodule status --recursive
   git status
C. Save output in:
   research/snapshots/2025-solution-version.txt
D. Verify the current historical repository state before pinning it.
   The observed source currently exposes:
   - BEHAVIOR-1K submodule short revision 684a830
   - OpenPI submodule short revision 01177e0
   Resolve the full hashes yourself from git.
E. Capture LICENSE files for:
   - winning repository
   - OpenPI
   - BEHAVIOR
   - datasets
   - weights
   - any reused assets
F. Generate THIRD_PARTY_NOTICES.md.
G. Record software/version drift between the pinned 2025 stack and current upstream
   BEHAVIOR/OpenPI.

Do not update submodules until the historical environment is preserved.

SETUP SAFETY
============
Inspect setup_remote.sh as source code before execution.

Never:
- run unknown sudo commands directly;
- modify /usr libraries silently;
- alter global git configuration silently;
- replace CUDA symlinks on the host silently;
- delete user data;
- reformat disks;
- overwrite existing environments;
- enable cloud resources without explicit approval.

Prefer:
1. Docker/container;
2. disposable VM;
3. dedicated conda/uv environment.

If historical CUDA/Isaac dependencies require host changes:
- show exact commands;
- explain purpose;
- explain rollback;
- request explicit approval.

REPOSITORY ARCHITECTURE
=======================
Create this structure:

behavior-vla-from-first-principles/
├── README.md
├── LICENSE
├── THIRD_PARTY_NOTICES.md
├── Makefile
├── pyproject.toml
├── uv.lock
├── .python-version
├── .gitignore
├── .pre-commit-config.yaml
├── .github/
│   └── workflows/
│       ├── cpu.yml
│       └── optional-gpu.yml
│
├── book/
│   ├── _quarto.yml
│   ├── index.qmd
│   ├── roadmap.qmd
│   ├── prerequisite_graph.qmd
│   ├── glossary.qmd
│   ├── troubleshooting.qmd
│   ├── reproducibility.qmd
│   ├── chapters/
│   └── references.bib
│
├── notebooks/
│   ├── foundations/
│   ├── math/
│   ├── transformers/
│   ├── flow_matching/
│   ├── system2/
│   ├── inference/
│   ├── data/
│   └── evaluation/
│
├── src/
│   └── behavior_course/
│       ├── math/
│       ├── robotics/
│       ├── data/
│       ├── attention/
│       ├── flow/
│       ├── system2/
│       ├── inpainting/
│       ├── compression/
│       ├── metrics/
│       ├── visualization/
│       └── adapters/
│
├── exercises/
│   ├── starter/
│   ├── tests/
│   ├── hints/
│   └── solutions/
│
├── tests/
│   ├── unit/
│   ├── property/
│   ├── integration/
│   ├── smoke/
│   └── regression/
│
├── historical/
│   ├── README.md
│   ├── manifests/
│   ├── patches/
│   ├── commands/
│   └── verification/
│
├── simulator/
│   ├── configs/
│   ├── smoke/
│   ├── rollout/
│   └── adapters/
│
├── experiments/
│   ├── configs/
│   ├── cards/
│   ├── results/
│   └── analysis/
│
├── artifacts/
│   ├── figures/
│   ├── animations/
│   ├── videos/
│   └── tables/
│
├── research/
│   ├── claims.yaml
│   ├── traceability.csv
│   ├── sources.yaml
│   ├── contradictions.md
│   ├── source_notes/
│   └── snapshots/
│
├── data/
│   ├── README.md
│   ├── manifests/
│   ├── cards/
│   ├── synthetic/
│   └── samples/
│
├── models/
│   ├── README.md
│   ├── manifests/
│   └── cards/
│
└── reports/
    ├── reproduction_status.md
    ├── hardware_profile.md
    ├── ablations.md
    └── final_capstone.md

LEARNING INTERFACE
==================
Use Quarto as the main local course/book interface because it supports:
- Markdown prose;
- LaTeX math;
- executable Jupyter cells;
- citations;
- code folding;
- cross references;
- embedded SVG;
- Plotly;
- notebook execution;
- static HTML output.

Use Jupyter notebooks for exploratory and interactive exercises.

Use Plotly or ipywidgets only where interactivity adds pedagogical value.
Use Matplotlib for reproducible static plots.
Use Mermaid or hand-authored SVG for architecture diagrams.

All visuals must have:
- caption;
- alt text;
- source/provenance;
- synthetic/real-data label;
- generation script where applicable.

Prefer original diagrams.
If adapting a published figure, inspect its license and attribute it clearly.

TWO ISOLATED SOFTWARE TRACKS
============================
TRACK A: EDUCATIONAL PYTORCH
- modern stable Python;
- PyTorch;
- NumPy;
- SciPy;
- pandas;
- matplotlib;
- plotly;
- pytest;
- Jupyter;
- Quarto.
Purpose:
small readable implementations and exercises.

TRACK B: HISTORICAL JAX REPRODUCTION
- exact Python/JAX/OpenPI stack required by the pinned winning repository;
- exact pinned BEHAVIOR submodule;
- compatible OmniGibson / Isaac stack.

Do not merge environments.
Document commands independently.

HARDWARE DISCOVERY FIRST
========================
Create:
make doctor

It must collect:
- uname -a
- Ubuntu version
- CPU model/core count
- free RAM
- free disk space
- NVIDIA driver
- nvidia-smi
- GPU model
- VRAM
- CUDA-visible devices
- Docker availability
- Python/uv version

Write:
reports/hardware_profile.md

Treat the user's RTX 4090 laptop VRAM as unknown until nvidia-smi confirms it.

COMPUTE TRACKS
==============
CPU TRACK
Can complete:
- almost all math lessons;
- toy robotics;
- covariance/correlation;
- Cholesky;
- QKV;
- masks;
- tiny transformers;
- toy flow matching;
- stage tracker;
- inpainting math;
- compression;
- metric calculations;
- quizzes/tests.

LOCAL GPU TRACK
After hardware verification:
- medium toy neural nets;
- dataset sample analysis;
- flow matching ablations;
- small transformer experiments;
- possibly checkpoint inference if profiling permits;
- possibly simulator alone.

CLOUD TRACK
Use only after approval:
- high-memory checkpoint experiments;
- simulator/policy separation;
- meaningful fine-tuning;
- multi-instance evaluation.

FULL-SCALE RETRAINING TRACK
Disabled by default.
Historical evidence indicates eight H200 GPUs and approximately multi-week training.
Treat full reproduction training as a research-budget project.

COST AND DOWNLOAD GATES
=======================
Default policy:

Any single download > 5 GB:
STOP and request approval.

Any cumulative new download > 20 GB:
STOP and request approval.

Full ~2 TB dataset:
always request explicit approval.

~260 GB resized dataset:
always request explicit approval.

Any cloud resource:
show:
- provider;
- exact GPU;
- number of GPUs;
- current hourly price verified from provider;
- expected minimum duration;
- cost formula;
- hard shutdown policy;
- estimated total cost.

Default cloud authorization:
$0 until approved.

After user approves a trial:
hard cap each run at $10 unless user explicitly raises it.
hard cap cumulative experimentation at $50 unless user explicitly raises it.

Never launch a long-running instance without:
- automatic shutdown;
- spend cap;
- artifact persistence plan.

CHECKPOINT DOWNLOAD POLICY
==========================
Before checkpoint download:
1. query Hugging Face file metadata;
2. calculate exact total bytes;
3. show available disk;
4. identify checkpoint required for selected task;
5. request approval if threshold exceeded.

Start with ONE checkpoint.

Do not download all four by default.

CURRICULUM PREREQUISITE GRAPH
=============================
Create a graph with these dependency chains:

Programming/Numpy
  -> vectors and matrices
  -> probability
  -> covariance/correlation
  -> Gaussian vectors
  -> Cholesky
  -> correlated flow matching
  -> correlation-aware inpainting

Calculus
  -> derivatives
  -> gradients
  -> gradient descent
  -> vector fields
  -> ODEs
  -> flow matching

Linear algebra
  -> dot products
  -> matrix multiplication
  -> Q/K/V
  -> attention
  -> attention masks
  -> transformers
  -> VLM
  -> action expert
  -> mixed-layer KV cache

Robotics
  -> joints/DOF
  -> coordinate frames
  -> proprioception
  -> control
  -> trajectories
  -> action chunks
  -> delta actions
  -> normalization
  -> R1Pro embodiment

Imitation learning
  -> behavior cloning
  -> covariate shift
  -> long-horizon error accumulation
  -> recovery data
  -> System 2
  -> failure analysis

LESSON STANDARD
===============
Every single lesson must contain all of:

1. Why this matters for the winning solution
2. Learning objectives
3. Prerequisites
4. Plain-English intuition
5. Everyday analogy where useful
6. Notation dictionary
7. Units and tensor shapes
8. Step-by-step mathematics
9. Hand-computed numerical example
10. Code implementation
11. Mapping to exact PiBehavior source
12. Interactive visual
13. Common mistakes
14. Debugging section
15. Checks for understanding
16. Starter exercise
17. Progressive exercise
18. Challenge exercise
19. Hints
20. Public tests
21. Instructor/reference tests
22. Solution
23. Short quiz
24. Source citations
25. Acceptance criteria

MATH TEACHING RULES
===================
Assume I am a capable programmer with low mathematical confidence.

Never jump from equation A to equation C.

For every equation:
- name every symbol;
- state dimensions;
- state units when meaningful;
- explain what operation happens;
- explain why it is legal;
- substitute actual numbers;
- calculate a tiny example by hand;
- show equivalent NumPy;
- show equivalent PyTorch;
- show the corresponding production-code concept.

Example style:

If teaching covariance, begin with three tiny samples such as:
x = [1, 2, 3]
y = [2, 4, 6]

Compute means manually.
Subtract means manually.
Multiply deviations manually.
Average manually.
Interpret positive covariance.
Convert to correlation.
Only afterward move to matrices.

If teaching Cholesky:
start with a 2x2 SPD matrix.
Compute L by hand.
Sample z=[...].
Calculate epsilon=Lz manually.
Plot many samples.
Show their empirical covariance.
Then scale to the 690x690 PiBehavior case.

If teaching attention:
use 3 tokens and 2-dimensional embeddings.
Write Q, K, V matrices explicitly.
Compute QK^T.
Scale.
Mask.
Softmax.
Multiply by V.
Only afterward introduce multi-head attention.

If teaching flow matching:
start with one scalar data point and one scalar noise point.
Construct x_t.
Derive target velocity.
Perform Euler integration by hand.
Then use a 2D toy distribution.
Then use an action sequence.
Then connect to PiBehavior.

CURRICULUM
==========

MODULE 00 — RESEARCH REPRODUCIBILITY
Topics:
- primary vs secondary sources;
- code as evidence;
- commit hashes;
- pinned dependencies;
- artifact provenance;
- claims vs hypotheses;
- historical reproduction vs current compatibility.

Deliverable:
interactive source/provenance dashboard.

Exercise:
trace one claim from transcript -> paper -> source -> test.

Gate:
100% of core source registry populated.

MODULE 01 — BEHAVIOR, OMNIGIBSON, ISAAC SIM, R1PRO
Teach:
- what BEHAVIOR-1K is;
- 2025 challenge protocol;
- task instances;
- simulation;
- physics timestep vs policy frequency;
- R1Pro;
- mobile base;
- trunk;
- two 7-DOF arms;
- parallel grippers;
- three RGB policy cameras;
- state/action contract;
- Standard vs privileged track.

Build:
an original annotated R1Pro action-space diagram.

Create a table derived from pinned code giving exact ordering of all 23 controlled dimensions.

Never guess that ordering.

MODULE 02 — COORDINATE FRAMES AND ROBOT CONTROL
Teach:
- world frame;
- robot/base frame;
- joint frame;
- camera frame;
- rotation intuition;
- homogeneous transformations;
- positions vs velocities;
- absolute vs delta commands;
- controllers.

Exercises:
- transform points between frames;
- simulate 2-link arm;
- convert world/base velocity examples.

MODULE 03 — TELEOPERATION DATA AND IMITATION LEARNING
Teach:
- expert demonstrations;
- behavior cloning;
- supervised learning formulation;
- sequence data;
- covariate shift;
- compounding error;
- why perfect demonstrations lack recovery behavior.

Use the paper's failure-analysis observation that data collection rolled back failed
substeps, producing idealized trajectories, as a case study.

Toy project:
train a small imitation policy in a 2D navigation environment and deliberately push it
off-distribution.

MODULE 04 — LINEAR ALGEBRA FOR VLA
Teach from zero:
- scalar;
- vector;
- matrix;
- tensor;
- shape;
- transpose;
- dot product;
- matrix multiplication;
- identity;
- inverse;
- linear transformation;
- eigenvalue intuition;
- positive definiteness.

Build interactive matrix multiplication visualization.

MODULE 05 — PROBABILITY, GAUSSIANS, COVARIANCE, CORRELATION
Teach:
- random variables;
- expectation;
- variance;
- covariance;
- standard deviation;
- correlation;
- covariance matrix;
- multivariate Gaussian;
- independent vs correlated variables.

Interactive:
drag correlation rho from -0.99 to .99 and watch samples rotate.

MODULE 06 — CHOLESKY AND CORRELATED SAMPLING
Teach exact derivation.
Implement NumPy first.
Implement PyTorch second.
Validate empirical covariance over many samples.

Exercise:
recover a target 3x3 correlation matrix.

Capstone:
construct synthetic 30-step correlated actions.

MODULE 07 — CALCULUS, GRADIENTS, AND OPTIMIZATION
Teach:
- slope;
- derivative;
- partial derivative;
- gradient;
- chain rule;
- loss;
- SGD;
- Adam;
- variance of stochastic gradients.

Visual:
loss landscapes and gradient arrows.

This prepares the learner for the 15-sample action-expert trick.

MODULE 08 — TRANSFORMERS FROM FIRST PRINCIPLES
Teach:
- token;
- embedding;
- positional information;
- Q/K/V;
- attention score;
- scaling;
- softmax;
- causal mask;
- bidirectional mask;
- self-attention;
- cross-attention;
- MLP;
- residual;
- normalization;
- multi-head attention;
- KV cache.

Implement a tiny transformer manually.

MODULE 09 — VLMs, PALIGEMMA, MOE, ACTION EXPERTS
Teach:
- vision encoder;
- image patches;
- language model;
- VLM;
- PaliGemma in π0.x;
- action expert concept;
- MoE intuition;
- distinction between shared attention and traditional encoder-decoder cross-attention.

Compare conceptual architectures:
- classic cross-attention;
- intermediate-layer cross-attention;
- π0/π0.5 action expert;
- PiBehavior mixed-layer KV attention.

Do not claim architecture equivalence where none exists.

MODULE 10 — FLOW MATCHING FROM FIRST PRINCIPLES
Teach:
- distribution;
- samples;
- interpolation;
- vector field;
- velocity target;
- training loss;
- flow time;
- ODE;
- Euler integration;
- denoising intuition.

Build:
1D flow matching notebook.
2D moons/Gaussians example.
action-sequence example.

Visual:
animated trajectories from noise -> data.

Use the original Flow Matching paper as the mathematical foundation.

MODULE 11 — π0, π0.5, FAST
Teach:
- π0 architecture;
- flow-matching action prediction;
- π0.5 pre/post-training design;
- action expert;
- FAST tokenizer;
- DCT intuition;
- quantization;
- BPE intuition;
- why PiBehavior uses FAST as an auxiliary training target.

Reproduce a tiny educational FAST-style action tokenizer.
Clearly label it TOY_ANALOGUE unless it exactly invokes the official implementation.

MODULE 12 — ACTION CHUNKS, DELTA ACTIONS, TIMESTAMP NORMALIZATION
Start from:
30 actions × 23 dimensions.

Explain:
- one-second horizon at 30 Hz;
- absolute action;
- current q;
- delta action;
- why farther timesteps naturally have wider delta distributions;
- per-timestep mean/std.

Hand example:
3-step, 1-joint chunks from 4 demonstrations.

Compute:
mu_0, sigma_0
mu_1, sigma_1
mu_2, sigma_2

Show how normalization balances scales.

Then map to paper equations and exact implementation.

Verify exceptions:
velocities and gripper positions.

Trace the idea to Russ Tedrake's talk.
Record exact timestamp if verified.
If timestamp cannot be verified, label that attribution accordingly.

MODULE 13 — 50 TASK EMBEDDINGS
Teach:
- language prompt conditioning;
- embedding lookup;
- task IDs;
- why a fixed 50-task benchmark allows a one-token task identity;
- what capability is sacrificed by removing arbitrary language.

Implement:
tiny multitask network with learnable task embeddings.

Visual:
embedding-space projection after toy training.

Do not infer semantic meaning from embedding plots without evidence.

MODULE 14 — SYSTEM 2 AND STAGE TRACKING
This module must distinguish four layers:

A. Label generation
- each task has fixed stage count;
- 5–15 stages;
- demonstration divided temporally.

B. Stage classifier
- exact paper/code input;
- output size;
- invalid-stage masking.

C. Stage conditioning
- exact embedding/fusion mechanism;
- sine/cosine component;
- learned task/stage component;
- five resulting task-related tokens.

D. Runtime tracker
- reproduce exact pinned-code state machine.

Create:
- finite-state diagram;
- timeline visualization;
- radio ambiguity animation;
- popcorn ambiguity animation.

Important:
The transcript describes a simple rule:
advance by one when next stage is predicted 2 of last 3 times.

The technical report contains additional tracker behavior.
Inspect exact code and create regression tests for:
- normal advance;
- noisy prediction;
- large predicted jump;
- skip/catch-up;
- rollback;
- history reset.

Create target-leakage tests.

MODULE 15 — ATTENTION ISOLATION
Build the PiBehavior attention matrix from scratch.

Token groups:
- image/task;
- stage/state;
- FAST;
- flow-matching actions.

Visualize matrix cells.

Write tests answering:
"Can token group X attend to Y?"

Create an exercise where an intentionally incorrect mask leaks the stage target and obtains
suspiciously perfect performance.

Then fix the mask.

MODULE 16 — GRIPPER RETRY HEURISTIC
Use transcript and code to establish exact rule.

Teach:
- demonstration support;
- out-of-distribution state;
- heuristic recovery;
- relationship between data coverage and policy behavior.

Implement tiny state-machine analogue.

Historical lesson:
paper reports a targeted experiment with a large gain on selected tasks.
Present exact experiment scope before presenting the number.

MODULE 17 — CORRELATED FLOW MATCHING
This is a flagship module.

Part 1: reproduce the video's synthetic concept.

Use:
one action dimension;
30 timesteps;
adjacent temporal correlation near 0.9999.

Generate:
- green action signal;
- independent noise;
- interpolated noisy action;
- smoothing shortcut visualization.

Quantify:
MSE before smoothing;
MSE after smoothing;
conditioning dependence.

Part 2:
reduce correlation and show why local smoothing still creates shortcuts.

Part 3:
sample correlated noise with same structure.

Show that the same smoothing shortcut gives less information.

Part 4:
PiBehavior scale:
30 × 23 = 690.

Explain every dimension of the 690×690 matrix.

Visualize:
- full heatmap;
- individual 30×30 temporal blocks;
- selected cross-joint blocks.

Use real training data only after authorized download.
Until then use synthetic data with a giant "SYNTHETIC" label.

Part 5:
derive shrinkage:
Sigma_reg = beta Sigma + (1-beta) I
with beta=.5.

Explain numerical conditioning.

Part 6:
Cholesky:
Sigma_reg = L L^T
epsilon = L z.

Part 7:
flow interpolation:
x_t = t epsilon + (1-t) a.

Verify exact time convention against code.

Ablation:
independent noise
vs beta=.25
vs beta=.5
vs beta=.75
vs empirical correlation

Use identical model, data, optimizer, steps, seeds, and evaluation.

MODULE 18 — MIXED-LAYER KV-CACHE ATTENTION
Teach three reference patterns first:
- final-layer cross attention;
- intermediate-layer access;
- π0.5 layer-aligned action expert.

Then PiBehavior:
- compute VLM layers;
- retain K/V caches;
- learn combination coefficients per action-expert layer;
- transform K and V separately;
- feed transformed cache to expert.

Use tiny 3-layer VLM + 2-layer expert first.

Identity initialization:
show numerically how identity coefficients + zero bias reproduce the original mapping.

Write regression test:
before training, transformed implementation equals baseline within tolerance.

Visual:
heatmap of learned mixing coefficients.

If using published coefficient figures, regenerate from checkpoint when practical.

MODULE 19 — MULTI-SAMPLE FLOW MATCHING AND GRADIENT VARIANCE
Explain:
- expensive VLM forward;
- cheaper action expert forward;
- random flow time;
- random noise;
- noisy stochastic gradient.

Build toy experiment:
1, 2, 4, 8, 15 samples per cached encoder representation.

Measure:
- gradient variance;
- wall-clock;
- memory;
- convergence/step;
- convergence/GPU-second.

Explain why averaging random action-expert samples can stabilize the gradient.

Map exact production implementation.

MODULE 20 — FAST AUXILIARY LOSS AND TOTAL LOSS
Teach:
L_total =
L_action
+ 0.1 L_stage
+ 0.05 L_FAST

Verify current historical values in code.

Explain:
- weighting;
- scale;
- competing objectives;
- why FAST uses global quantile normalization instead of per-timestamp normalization.

Create a tiny multitask-loss experiment.

MODULE 21 — REAL-TIME ACTION CHUNKING CONTEXT
Study the Physical Intelligence RTC paper first.

Explain:
- independent action chunks;
- boundary discontinuity;
- overlap;
- inpainting;
- real-time control motivation.

Then clearly explain how PiBehavior's version differs.

MODULE 22 — CORRELATION-AWARE SOFT INPAINTING
Begin with a 4-dimensional Gaussian conditional example.

Partition covariance:
[ Sigma_OO Sigma_OU
  Sigma_UO Sigma_UU ]

Derive:
M_corr = Sigma_UO Sigma_OO^-1

Explain it in plain English:
"Given how the known pieces usually move together with the unknown pieces, estimate how
a correction to the known prefix should influence the rest."

Then scale to:
4 timesteps × 23 = 92 observed dimensions
26 timesteps × 23 = 598 remaining dimensions.

Implement exact small analogue.

Visualize correction propagation down the horizon.

Explain:
- predicted 30;
- execute 26;
- retain four;
- active inpainting phase;
- release later in denoising;
- role of fresh observation.

Regression tests:
- zero correction -> zero propagated correction;
- identity/no cross-correlation -> no free-dimension correction;
- strong cross-correlation -> expected sign/direction;
- stable solve instead of explicit inverse.

MODULE 23 — ACTION COMPRESSION
Teach resampling from first principles.

Start:
26 scalar points.

Interpolate to:
20 points.

Compare:
- nearest;
- linear;
- cubic.

Plot:
position;
velocity;
acceleration;
jerk.

Then map exact PiBehavior behavior:
- cubic interpolation;
- gripper-transition condition;
- handling of base velocity and joint channels as verified from source.

Measure:
- trajectory deviation;
- execution speed;
- task score where possible.

MODULE 24 — EXACT CHECKPOINT REPRODUCTION
This begins the historical track.

First smoke tests:
A. import pinned policy package
B. instantiate configuration without loading large weights
C. load model metadata
D. inspect checkpoint manifest
E. validate observation/action shapes
F. validate one dummy request if supported

Only after these pass:
request approval for one checkpoint download.

Select first task based on verified task-ID mapping and checkpoint availability.

Candidates to verify:
- make_microwave_popcorn;
- turning_on_radio.

Do not assume IDs from memory.

For every command:
store:
historical/commands/<name>.sh

Header must include:
- source file/README section from which command was derived;
- commit;
- expected side effects;
- required VRAM/RAM/disk;
- tested date;
- tested hardware;
- observed result.

Never write "works" until executed successfully.

MODULE 25 — OMNIGIBSON / ISAAC SIM SMOKE TEST
Milestones:
1. import simulator;
2. load simple scene;
3. instantiate R1Pro;
4. inspect observation dictionary;
5. inspect 23-D action space;
6. step with zero/safe action;
7. render three policy RGB cameras;
8. record short video;
9. clean shutdown.

Record:
RAM;
VRAM;
startup time;
steady-state VRAM;
FPS.

MODULE 26 — POLICY SERVER + SIMULATOR
Use the pinned historical interface.

Verify:
- policy server protocol;
- observation keys;
- image preprocessing;
- state extraction;
- task ID;
- action output;
- normalization assets;
- controller conventions.

Build an observation-contract test.

If simulator + policy exceed local VRAM:
support split execution:
machine A: simulator
machine B: policy server

Measure network latency.

MODULE 27 — FIRST AUTONOMOUS ROLLOUT
Start with one evaluation instance.

Acceptance:
- environment initializes;
- checkpoint loads;
- observation request reaches model;
- model returns valid 23-D actions;
- simulator executes;
- no NaNs;
- video recorded;
- official metrics emitted;
- logs contain exact software hashes.

Repeat deterministic setup where supported.

Label stochasticity clearly.

MODULE 28 — RADIO AND POPCORN CASE STUDIES
Radio:
focus on temporal ambiguity and System 2.

Popcorn:
focus on linear long-horizon progression.

For each:
- replay demonstration sample if available;
- plot raw stage prediction;
- plot filtered stage;
- plot action chunks;
- plot gripper states;
- annotate failures;
- compute q_score;
- compute binary completion.

Compare with System 2 enabled/disabled only when experimental setup is fair.

MODULE 29 — MULTITASK EVALUATION
Expand gradually:
1 task x 1 episode
1 task x several public instances
2 tasks
small task subset
one checkpoint's full task subset
all four checkpoints
full 50-task evaluation

Every expansion requires a resource estimate first.

Never treat public self-evaluation as held-out/private leaderboard reproduction.

MODULE 30 — OFFICIAL BASELINES AND REFERENCED MODELS
First document official challenge baselines:
- ACT
- Diffusion Policy
- BC-RNN
- WB-VIMA
- OpenVLA
- π0
and verify exact 2025 official list from archived challenge docs.

Then cover referenced VLA architectures:
- π0
- π0.5
- SmolVLA
- NVIDIA GR00T version contemporary with 2025
- DOT Policy
- RTC

Compatibility rule:
A generic pretrained checkpoint is not automatically an R1Pro controller.

Before running another model define an EmbodimentAdapter:
- camera keys/order;
- image sizes;
- proprioception layout;
- coordinate frames;
- action dimensions;
- action units;
- controller mode;
- control frequency;
- normalization;
- gripper semantics;
- chunk length;
- task conditioning.

Give each adapter a contract test.

If no official or validated adapter exists:
label the experiment OPTIONAL_EXTENSION.

MODULE 31 — METRICS AND FAIR EVALUATION
Implement official metric equations yourself and compare with official evaluator.

Teach:
- goal predicates;
- partial completion;
- q_score;
- binary success;
- simulated time;
- distance traveled;
- hand displacement.

Never use "success rate" as shorthand for q_score.

For policy experiments also record:
- wall-clock latency;
- policy latency;
- simulator FPS;
- peak VRAM;
- RAM;
- action jerk;
- recovery attempts;
- crash rate.

MODULE 32 — FAILURE TAXONOMY
Reproduce categories from the technical report:
- dexterity;
- order/progress;
- OOD confusion;
- falls;
- reasoning;
- search;
- stuck;
- camera visibility;
- navigation/task confusion;
- reachability;
- catastrophic error;
- whole-body coordination;
- unknown.

Build a local rollout-review UI.

For each failure:
- video timestamp;
- category;
- evidence;
- confidence;
- prior event;
- recoverable?;
- System 2 state;
- q_score contribution.

MODULE 33 — CONTROLLED ABLATIONS
Only begin after exact checkpoint rollout pipeline is stable.

Priority ablations:
A. correlated vs independent flow noise
B. beta shrinkage
C. timestamp normalization
D. stage tracker variants
E. System 2 conditioning
F. gripper retry
G. mixed-layer KV transform
H. 1 vs 15 flow samples
I. soft inpainting threshold
J. correlation propagation
K. compression ratio
L. FAST auxiliary loss

Fairness:
- paired task instances;
- paired seeds when possible;
- identical checkpoints/data;
- identical control horizon;
- fixed compute budget;
- enough repeats to quantify uncertainty.

Report:
mean;
median where useful;
confidence interval;
paired differences;
raw episode table.

Do not call a tiny difference significant without adequate evidence.

MODULE 34 — DATA LEAKAGE AND SPLIT AUDIT
Audit:
- training demonstrations;
- public instances;
- private instances;
- stage labels;
- task IDs;
- normalization stats;
- tokenizer training;
- any simulator privileged state.

Verify Standard-track compliance for exact reproduction.

Explain that stage labels are derived from temporal location in training trajectories while
runtime stages are inferred from policy observations.

MODULE 35 — CAPSTONE
Produce:
reports/final_capstone.md

It must answer:
1. Can I explain every major idea in the video?
2. Can I derive the equations?
3. Can I implement toy versions from scratch?
4. Can I identify source-code locations?
5. Can I run the authors' checkpoint?
6. Can I obtain a simulator rollout?
7. Can I calculate official q_score?
8. Can I explain failures?
9. Can I run a controlled ablation?
10. Can I distinguish exact reproduction from my own extension?

OPTIONAL MODULE 36 — WORLD MODEL / LEWAM EXTENSION
LOCKED until Modules 00–35 core acceptance gates pass.

Potential research:
- temporal memory;
- progress prediction;
- learned System 2;
- recovery planning;
- model-predictive evaluation.

Keep it entirely separate from historical reproduction.

VIDEO-CHAPTER COVERAGE
======================
Create:
research/video_chapter_map.md

Required mapping:

00:00 Intro
-> source/reproducibility overview

01:12 BEHAVIOR overview
-> Modules 01–03

04:00 Dataset + task examples
-> Modules 03 and data explorer

10:57 Solution overview
-> Modules 09–13

15:58 System 2
-> Modules 14–16

29:01 Action correlation and flow matching
-> Modules 05, 06, 10, 17

45:49 Trainable mixed-layer attention
-> Modules 08, 09, 18

58:12 Inference optimization
-> Modules 21–23

1:04:23 Results and autonomous rollouts
-> Modules 27–32

1:25:43 Summary/outro
-> failure analysis, recovery data, research directions

The chapter map must include finer transcript timestamps for each claim.

VISUAL REQUIREMENTS
===================
Generate original pedagogical visuals for at least:

1. R1Pro 23-D action map
2. coordinate frames
3. imitation-learning covariate shift
4. matrix multiplication
5. covariance ellipse
6. correlation slider
7. Cholesky transform
8. gradient descent
9. QKV attention
10. causal mask
11. PiBehavior block mask
12. VLM/action-expert architecture comparison
13. flow matching vector field
14. ODE integration
15. delta vs absolute actions
16. per-timestamp variance
17. task embedding concept
18. stage tracker timeline
19. radio ambiguity
20. 690×690 correlation matrix
21. synthetic .9999 correlation example
22. mixed-layer coefficient heatmap
23. gradient variance vs number of samples
24. FAST pipeline
25. independent chunk discontinuity
26. overlap/inpainting
27. Gaussian conditional correction
28. 26-to-20 compression
29. q_score vs binary success
30. failure taxonomy

Every generated figure must have a script.

ANIMATIONS
==========
Create optional lightweight animations for:
- flow from noise to action;
- stage tracker;
- action chunk overlap;
- inpainting correction;
- compression;
- covariate shift.

Prefer MP4/WebM/GIF only when static diagrams are insufficient.

EXERCISE DESIGN
===============
Each concept should follow:

Level 0 — read a value / inspect a shape
Level 1 — fill one line
Level 2 — implement a function
Level 3 — implement algorithm
Level 4 — debug intentionally broken version
Level 5 — run experiment
Level 6 — interpret evidence

Example for Cholesky:
E0 identify matrix shape
E1 calculate diagonal term
E2 implement sample_correlated_noise
E3 verify covariance statistically
E4 debug non-SPD input
E5 compare beta shrinkage
E6 explain implications for PiBehavior

TESTING
=======
TIER 0 — CPU, CI mandatory
- formatting;
- imports;
- unit tests;
- math checks;
- docs links;
- notebook syntax;
- small figures.

TIER 1 — CPU educational integration
- toy training;
- tiny transformer;
- tiny flow model.

TIER 2 — optional GPU
- larger toy experiments;
- numerical regression.

TIER 3 — historical checkpoint
- manual, asset-gated.

TIER 4 — simulator integration
- manual, GPU-gated.

TIER 5 — expensive evaluation/training
- disabled by default;
- explicit approval only.

TEST TYPES
==========
Use:
- unit tests;
- property tests;
- shape tests;
- numerical tolerance tests;
- leakage tests;
- mask tests;
- deterministic-state-machine tests;
- serialization tests;
- observation-contract tests;
- smoke tests.

Examples:
- covariance symmetric;
- Sigma_reg positive definite;
- empirical covariance approximately target;
- correlation beta=0 returns identity;
- stage classifier cannot see stage target;
- mixed-layer identity init reproduces baseline;
- inpainting matrix dimensions 598x92 at production size;
- no NaN actions;
- q_score hand example equals evaluator implementation.

REPRODUCIBILITY
===============
Every experiment folder:
experiments/results/<run_id>/

Must contain:
config.yaml
environment.txt
git_commits.json
hardware.json
seeds.json
stdout.log
stderr.log
metrics.json
timings.json
artifacts_manifest.json
notes.md

Store random seeds for:
Python
NumPy
PyTorch
JAX
simulator where supported.

Explain that exact GPU/simulator determinism may remain imperfect.

EXPERIMENT CARD
===============
For every ablation:
- hypothesis;
- source motivation;
- independent variable;
- dependent variables;
- controlled variables;
- task subset;
- checkpoint;
- seeds;
- sample size;
- compute estimate;
- expected duration;
- stop condition;
- failure criteria;
- results;
- uncertainty;
- interpretation;
- caveats.

SOURCE REGISTRY
===============
research/sources.yaml must record:
title
authors
URL
type
publication date
retrieved date
repo commit/tag
license
relevant sections
lesson mapping
archived/permalink form
notes

LICENSE HANDLING
================
Current known items must be re-verified:
- winning repo: Apache-2.0
- checkpoint repository: Apache-2.0
- official demo dataset: MIT
- paper: verify exact publication license
- OpenPI: inspect repository and model-license requirements
- Gemma/PaliGemma terms: inspect separately
- simulator/assets: inspect separately

Never assume code license implies model/data/asset license.

QUALITY GATES
=============
GATE A — Provenance
All core claims mapped.

GATE B — Foundations
All prerequisite lessons render and tests pass.

GATE C — Algorithms
Flow matching, attention, System 2, correlated noise, and inpainting toy tests pass.

GATE D — Historical environment
Pinned imports and simulator smoke test pass.

GATE E — Checkpoint
One checkpoint loads and dummy inference succeeds.

GATE F — Closed-loop
One full simulator episode records.

GATE G — Metric
Official and independent metric implementation agree.

GATE H — Small reproduction
At least two verified tasks run.

GATE I — Ablation
At least one paired controlled ablation completed.

GATE J — Course
All lesson acceptance checks, links, quizzes, and solutions pass.

BLOCKER PROTOCOL
================
When blocked:

1. Do not guess.
2. Create research/blockers/<date>-<slug>.md.
3. State exact failing command.
4. Attach relevant log excerpt.
5. Record version/hash.
6. Explain likely causes ranked by evidence.
7. Try safe, reversible fixes.
8. Record each attempt.
9. Preserve working state.
10. Ask user only when:
    - credentials are required;
    - payment approval is required;
    - large download approval is required;
    - destructive/system-level change is required;
    - multiple scientifically meaningful choices require user preference.

Do useful independent work while a costly or inaccessible track is blocked.

COMMIT WORKFLOW
===============
Use small commits.

Example sequence:
docs: register primary sources
test: add correlation matrix invariants
feat: implement correlated gaussian toy
lesson: explain cholesky sampling
viz: add covariance transformation figure

Every commit should leave the repository runnable.

At the end of each work session update:
STATUS.md

STATUS.md:
- completed;
- tested;
- currently working;
- blockers;
- next exact task;
- expensive approvals pending;
- commands required to resume.

NO SILENT SKIPS
===============
Every planned item receives one status:
DONE
PARTIAL
BLOCKED
DEFERRED_WITH_REASON
OPTIONAL
OUT_OF_SCOPE

Never quietly omit an item.

NO FABRICATED RESULTS
=====================
Never produce invented:
- simulator screenshots;
- model outputs;
- task scores;
- GPU usage;
- durations;
- costs;
- loss curves;
- ablation results.

Expected theoretical plots must say "illustrative" or "synthetic".

Observed plots must link to raw artifact data.

FIRST WORK PACKAGE
==================
Do only low-cost work initially:

1. Create repository skeleton.
2. Build source registry.
3. Freeze historical git revisions.
4. Generate contradiction ledger.
5. Inspect licenses.
6. Inspect setup script safely.
7. Build hardware doctor.
8. Build prerequisite graph.
9. Implement Modules 00–06.
10. Run CPU test suite.
11. Render Quarto site.
12. Produce STATUS.md.

Then report:
- exact verified commits;
- disk requirements discovered;
- checkpoint file sizes;
- simulator requirements;
- local hardware profile;
- proposed next gate.

Do not download large assets yet.

SECOND WORK PACKAGE
===================
After first package passes:
- Modules 07–17;
- tiny transformer;
- flow matching;
- System 2;
- correlated-noise synthetic experiment;
- full math visuals/tests.

THIRD WORK PACKAGE
==================
- Modules 18–23;
- mixed KV;
- multi-sample gradient experiment;
- inpainting;
- compression;
- FAST auxiliary explanation.

FOURTH WORK PACKAGE
===================
After user approves asset sizes:
- historical JAX environment;
- one checkpoint;
- simulator smoke test;
- one rollout.

FIFTH WORK PACKAGE
=================
- radio/popcorn case studies;
- small evaluation set;
- failure analysis;
- first controlled ablation.

SIXTH WORK PACKAGE
=================
- additional official baselines;
- multi-checkpoint expansion;
- comprehensive capstone;
- optional research extensions.

DEFINITION OF "DONE"
====================
The project is done when a learner can:

- explain the BEHAVIOR benchmark;
- identify R1Pro's observation/action contract;
- explain imitation learning and covariate shift;
- calculate covariance and correlation manually;
- sample correlated Gaussian vectors using Cholesky;
- derive a basic flow-matching objective;
- integrate a simple vector field;
- compute transformer attention by hand;
- construct the relevant attention mask;
- explain π0/π0.5/action experts;
- explain FAST;
- calculate delta actions and timestamp normalization;
- explain task embeddings;
- implement the exact stage tracker;
- explain target isolation;
- reproduce the .9999-correlation synthetic shortcut example;
- explain the 690x690 correlation matrix;
- implement correlated flow noise;
- explain mixed-layer KV-cache transformation;
- measure gradient variance for multi-sample flow matching;
- implement Gaussian conditional propagation for inpainting;
- implement trajectory compression;
- load an original checkpoint;
- run a verified BEHAVIOR simulator task;
- calculate q_score and binary success separately;
- analyze failures;
- conduct a fair ablation;
- cite every production claim back to primary evidence.

Begin with Phase 0.
Do not begin expensive downloads, cloud instances, or host-level simulator installation until
the corresponding approval gate is reached.
```

## Detailed curriculum and acceptance map

The ordering above follows a deliberate dependency structure. The video jumps from robotics to VLA architecture to temporal ambiguity and then into fairly sophisticated multivariate statistics. A learner who encounters a 690×690 covariance matrix, Cholesky factorization, Gaussian conditional inference, transformer KV caches, and ODE-based flow matching at once can easily memorize formulas while missing the underlying mechanisms. The curriculum therefore establishes each mathematical primitive before reconnecting it to the authors' implementation.

The most important conceptual sequence is:

\[
\text{trajectory}
\rightarrow
\text{random vector}
\rightarrow
\text{covariance}
\rightarrow
\text{correlated Gaussian}
\rightarrow
\text{Cholesky}
\rightarrow
\text{flow matching}
\rightarrow
\text{correlated flow matching}
\rightarrow
\text{Gaussian conditioning}
\rightarrow
\text{chunk inpainting}.
\]

The paper explicitly defines the empirical \(690\)-dimensional action statistics, shrinkage regularization, Cholesky sampling and correlated interpolation, making this sequence directly traceable to the production method. citeturn909403view2

Likewise, the transformer sequence should be:

\[
Q,K,V
\rightarrow
\text{self attention}
\rightarrow
\text{cross attention}
\rightarrow
\text{masks}
\rightarrow
\text{KV cache}
\rightarrow
\text{VLM/action expert}
\rightarrow
\text{mixed-layer cache transformation}.
\]

The transcript explicitly contrasts classic encoder-decoder cross-attention, intermediate-layer access such as the pattern discussed for SmolVLA, and π₀/π₀.₅'s action-expert mechanism before introducing the team's learned layer mixing. The course should preserve that progression because the modification makes much more sense after those alternatives are understood. The repository confirms that each action-expert layer uses a learned combination of VLM-layer KV representations. citeturn595688view0

A practical acceptance matrix should look like this:

| Milestone | Learner can explain | Learner can implement | Learner can run | Gate |
|---|---|---|---|---|
| Foundations | vectors, probability, gradients, frames | small numerical examples | CPU tests | A |
| Transformers | QKV, masks, cache | mini transformer | CPU | B |
| Flow matching | vector fields, interpolation, ODE | 1D/2D FM | CPU/GPU | C |
| Robotics data | actions, state, trajectories | action parser | sample metadata | C |
| PiBehavior action representation | delta + timestamp norm | exact educational transforms | real data sample | C |
| System 2 | stage ambiguity + tracker | tested state machine | synthetic sequences | C |
| Correlated FM | 690-D correlation idea | noise sampler | toy training | C |
| Mixed KV | learned layer mixtures | tiny analogue | toy transformer | C |
| Multi-sample FM | gradient variance | controlled experiment | local GPU | C |
| Inpainting | conditional correction | exact toy version | synthetic chunks | C |
| Historical stack | commit/config provenance | environment scripts | imports | D |
| Checkpoint | observation/action contract | adapter tests | original model | E |
| Simulator | R1Pro + cameras | smoke driver | OmniGibson | F |
| Closed loop | policy/server protocol | instrumentation | one episode | F |
| Evaluation | q_score vs binary | independent scorer | official scorer | G |
| Reproduction | radio/popcorn analysis | plots + diagnostics | multiple episodes | H |
| Research | fair comparisons | ablation harness | selected ablation | I |
| Course completion | full conceptual chain | capstone | reproducible artifacts | J |

The System 2 chapter deserves particularly careful handling. The transcript gives a human-readable explanation: stage count ranges from five for short tasks to as many as fifteen for long tasks; demonstrations are divided by elapsed time; the predicted stage is filtered over recent model outputs; and that filtered value is fed back into the action policy to disambiguate visually similar moments. fileciteturn1file5 The radio example demonstrates exactly why this matters: lifting the radio near the beginning can look almost identical to returning it near the end. fileciteturn1file6 The technical report formalizes stage classification and task-stage fusion. citeturn909403view0

The gripper-retry lesson should connect a simple heuristic to a deeper imitation-learning issue. The transcript explains that the demonstration data contains successful grasps with very little recovery behavior, so a failed autonomous grasp creates an unfamiliar state; their heuristic reopens a gripper when its closed state is inconsistent with the training behavior for that task/stage. fileciteturn1file6 The report's failure analysis similarly describes idealized demonstration trajectories caused by rollback during collection and identifies dexterity as the dominant failure category. citeturn909403view5 This is an excellent opportunity to teach covariate shift and support mismatch through an actual competition artifact.

The evaluation curriculum should use the challenge's public protocol rather than inventing a generic robotics score. The public and held-out evaluations use fixed task instances with randomized initial conditions; q_score measures goal-condition completion, while binary completion records whether all goals are satisfied. citeturn909403view4 The course should reproduce this computation on hand-written examples before calling the official evaluator.

## Reproduction, hardware, data, and cost strategy

The historical path should preserve the winning repository as a frozen research object. The currently visible repository pins BEHAVIOR-1K at short revision `684a830` and OpenPI at `01177e0`; another archived evaluation resource identifies the winning repository revision as `ca556f74a455cef7987a2be4537b5ac85cc56dd7` and the OpenPI submodule as `01177e0242a1c7e8fad2547caa0e987def614cda`. The coding agent should resolve and verify the full BEHAVIOR hash directly from the cloned repository and record all hashes itself before doing any updates. citeturn347860search0turn347860search2

Repository setup deserves a safety gate. The README advertises `setup_remote.sh`, while a reproducible teaching repository should inspect that script first and translate system modifications into an isolated environment or container wherever practical. citeturn595688view0 This is especially important for CUDA/Isaac stacks because system-level library manipulation can destabilize an otherwise working Ubuntu machine.

The storage strategy should start from metadata and checkpoint inference. The official raw challenge dataset is about 1.95 TB. citeturn595688view4 The winning repository offers the RGB-resized alternative around 260 GB and explicitly says pre-trained checkpoint usage can reuse checkpoint assets instead of recomputing the FAST tokenizer and normalization statistics. citeturn595688view0 Therefore the learning repository should initially download only tiny metadata/samples, then one needed checkpoint after exact size inspection, and defer any 260 GB or multi-terabyte acquisition until a lesson genuinely requires it.

The checkpoint repository's task partition gives a natural incremental path: one checkpoint, one task, one public instance; then several instances of the same task; then a second task; then an entire checkpoint subset; finally all four checkpoints if desired. citeturn595688view5 A complete 50-task evaluation means 500 public episodes under the competition protocol, and the authors report this as a major computational workload. citeturn909403view4

For your local machine, the coding agent should discover the actual GPU and memory rather than planning around the assumed “4090 laptop / 16 GB” profile. The original winning system's published compute scale and the current OpenPI environment differ substantially from small educational experiments. The safest progression is:

| Track | Purpose | Initial scope | Escalation trigger |
|---|---|---|---|
| CPU | learning and verification | math, masks, toy FM, System 2, metrics | none |
| Local GPU | educational neural experiments | tiny FM, attention, gradient variance | hardware doctor passes |
| Local simulator | R1Pro/OmniGibson smoke | one scene and camera render | RAM/VRAM profiling passes |
| Local original checkpoint | PiBehavior inference | metadata → load → dummy action | exact checkpoint footprint fits |
| Split local/cloud | simulator/policy separately | one rollout | combined footprint exceeds local capacity |
| Cloud high-memory | meaningful fine-tuning | carefully bounded task subset | explicit budget approval |
| Multi-H200 | historical-scale training | disabled by default | research budget explicitly approved |

The original paper's evaluation infrastructure used multiple 4090 machines, while the transcript says training used eight H200 GPUs and approximately two weeks per epoch. citeturn909403view4 fileciteturn1file2 That makes “reproduce the authors' checkpoint behavior” and “retrain their winning system from scratch” two distinctly different projects. The repository should preserve that distinction prominently.

The related models should enter only after the R1Pro embodiment contract is understood. OpenPI's own release emphasizes adaptation to specific robot platforms, and Physical Intelligence describes π₀ as a general model intended for fine-tuning/adaptation rather than a universal drop-in controller. citeturn436556search2 The 2025 challenge documentation included multiple policy families and baselines, while each has its own observation, action, and normalization assumptions. An `EmbodimentAdapter` contract is therefore a core engineering artifact instead of an afterthought.

## Verification, experiments, and research-quality standards

The repository should separate four kinds of experiments visibly:

**Historical reproduction** means running the authors' code, pinned environment, checkpoint, and evaluation semantics as closely as possible.

**Educational analogue** means a small implementation designed to expose the mathematics. For example, a one-dimensional 30-step correlated trajectory used to recreate the video's 0.9999-correlation explanation belongs here. The result should never be reported as PiBehavior performance.

**Ablation** means changing one identified part of the method under controlled conditions: correlated versus independent noise, tracker variants, mixed-layer KV transformations, 1 versus 15 flow samples, inpainting thresholds, or compression ratios.

**Extension** means a new research direction such as LeWAM, learned memory, recovery policies, or model-based progress reasoning. The transcript itself proposes richer recovery data through teleoperation, reinforcement learning, or human-in-the-loop collection as a major future improvement direction. fileciteturn1file9

The first ablation I would prioritize is the synthetic correlated-noise study because it can be made mathematically transparent and computationally cheap. The paper's production method supplies the exact progression from empirical covariance to shrinkage and Cholesky sampling. citeturn909403view2 The transcript supplies the intuitive motivation: strong temporal correlation lets a denoising model infer a surprisingly good signal estimate by smoothing late-stage noisy trajectories, potentially reducing dependence on visual conditioning. The educational experiment can quantify that shortcut before any 3B-parameter model is involved.

The second high-value ablation is multi-sample flow matching. The video describes one expensive VLM computation followed by 15 cheaper action-expert forwards with different flow times and noise samples, motivated by lower gradient variance. This can be tested on a miniature encoder/action-head network by measuring gradient-vector variance, throughput and convergence versus \(K=\{1,2,4,8,15\}\). That gives the learner a concrete statistical explanation of a production optimization without requiring H200-scale hardware.

The mixed-layer attention experiment should include an identity-initialization regression test. The transcript says the transformation begins from identity weights and zero biases so the model initially behaves like π₀.₅ before fine-tuning. The educational implementation should prove this numerically by showing that transformed and baseline KV caches are equal within floating-point tolerance at initialization. The production repository confirms the mixed-VLM-layer mechanism. citeturn595688view0

Evaluation studies should pair identical public task instances wherever possible and report q_score, binary completion, secondary efficiency metrics, latency, VRAM, simulator crashes and a structured failure category. The paper identifies dexterity, progress ordering, OOD confusion, falls, reasoning, search, stuck states, camera coverage, navigation confusion, reachability and whole-body coordination among observed failures. citeturn909403view5 Small episode counts should be accompanied by raw episode-level results and uncertainty rather than broad claims.

A particularly valuable capstone is to reproduce the radio failure mode at three levels: raw stage classifier prediction, deterministic tracker output, and executed policy behavior. The transcript's radio example provides a natural ground-truth narrative: the model can confuse “lift radio” and “put radio back” because the current images are visually similar, and the progress tracker suppresses implausible jumps. fileciteturn1file6 This ties together partial observability, auxiliary supervision, attention isolation, state machines, and closed-loop control in one experiment.

## Final source map and remaining blockers

The research base is strong enough to begin implementing the course without guessing. The sources presently establish the benchmark, official metrics, dataset scale, winning architecture, major equations, checkpoints, inference logic and failure modes. The remaining uncertainties should become explicit Phase-0 research tickets.

| Item | Current evidence | Required coding-agent verification |
|---|---|---|
| Exact winning repo root hash | Current public history + external archive indicate `ca556f74...` citeturn347860search1turn347860search2 | `git rev-parse HEAD`; preserve hash |
| BEHAVIOR pinned full hash | GitHub displays short `684a830` citeturn595688view0 | resolve full submodule hash |
| OpenPI pinned full hash | archived evidence gives `01177e0242...` citeturn347860search2 | verify inside clone |
| Exact historical Isaac/OmniGibson dependency stack | encoded in pinned BEHAVIOR environment | inspect manifests and installation scripts |
| Exact local checkpoint size | HF repo exposes four checkpoints citeturn595688view5 | query file manifest before download |
| User GPU VRAM | conversational assumption only | `nvidia-smi` |
| Popcorn task ID mapping | repository example uses popcorn evaluation and checkpoint mapping exists citeturn347860search0 | derive task-ID/name mapping from pinned BEHAVIOR |
| Radio task ID mapping | transcript identifies the task behavior fileciteturn1file6 | derive from pinned task registry |
| Exact tracker implementation | transcript gives simplified progression logic fileciteturn1file5 | inspect source and write state-machine tests |
| Exact attention mask | README/paper define semantic structure citeturn595688view0turn909403view1 | inspect mask-building function and generate matrix |
| Exact normalization code/exceptions | paper specifies formulas and exceptions citeturn909403view1 | confirm source indices and stats objects |
| Russ Tedrake normalization timestamp | seminar identity/date verified citeturn595688view7turn436556youtube9 | locate exact seminar timestamp/slide |
| Full historical training step schedule | README defaults and later clarifications differ | reconstruct from checkpoints/logs/issues where possible |
| Full private leaderboard reproduction | private instances were organizer-held | treat published private score as historical evidence; local work uses public evaluation |
| Full original retraining | computationally extreme | remain gated unless a dedicated budget is approved |

The official dataset is MIT-licensed according to its current Hugging Face card, the winning checkpoint repository is marked Apache-2.0, and the solution GitHub repository is also Apache-2.0; the coding agent still needs to inspect each embedded dependency, model license, simulator asset license and Gemma/PaliGemma-specific terms independently. citeturn595688view4turn595688view5turn595688view0

The plan deliberately starts with source freezing, provenance, hardware discovery and CPU-scale mathematics. Large checkpoint downloads, Isaac/OmniGibson installation, cloud GPUs, the 260 GB resized dataset and the roughly 1.95 TB raw dataset all sit behind explicit gates. This gives the coding agent enough structure to begin productively while preserving the ability to reproduce the exact historical solution later without contaminating it with current APIs or guessed configuration values.