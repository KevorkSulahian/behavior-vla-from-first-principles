# Third-party notices

This repository is **original teaching material**. It does not vendor third-party code. The historical
reproduction track clones upstream repositories into `historical/upstream/`, which git ignores, and
reads them in place. Licences below were inspected on 2026-11-25 at the pinned revisions.

| Component | Where used | Licence | Evidence | Status |
|---|---|---|---|---|
| behavior-1k-solution @ ca556f74 | read in place; constants transcribed into `src/behavior_course/robotics/r1pro.py` with attribution | Apache-2.0 | `LICENSE` file | verified |
| openpi (wensi-ai fork) @ 01177e02 | historical track only; `make_bool_mask` semantics re-implemented | Apache-2.0 | `openpi/LICENSE` | verified |
| BEHAVIOR-1K @ 684a8305: OmniGibson | historical track; R1Pro index tables transcribed | MIT | `OmniGibson/LICENSE` | verified |
| BEHAVIOR-1K: bddl | historical track | MIT | `bddl/LICENSE` | verified |
| BEHAVIOR-1K repository root | — | **no root LICENSE file** | directory listing | open question |
| BEHAVIOR-1K: joylo | not used | see `joylo/LICENSE` | file present | not reviewed |
| Checkpoints IliaLarchenko/behavior_submission | `norm_stats.json` from checkpoint_2 downloaded to `data/samples/` (git-ignored) | apache-2.0 (HF tag) | HF API | tag only; full card not reviewed |
| behavior-1k/2025-challenge-demos | not downloaded | mit (HF tag) | HF API | tag only |
| IliaLarchenko/behavior_224_rgb | not downloaded | mit (HF tag) | HF API | tag only |
| arXiv 2512.06951 (paper) | facts cited; no figures copied | CC BY 4.0 | arXiv abs page | verified |
| Gemma / PaliGemma weights (base of π0.5) | inside checkpoints | **Gemma Terms of Use — not yet reviewed** | — | **open; do not redistribute weights** |
| NVIDIA Isaac Sim | simulator track (future) | NVIDIA EULA — not yet reviewed | — | open |
| BEHAVIOR scene/object assets | simulator track (future) | not yet reviewed | — | open |

A code licence does not imply anything about model, data, or asset licences. Each one is tracked separately.
