# Third-party notices

The historical reproduction track reads separate upstream checkouts under `historical/upstream/`. The engineering labs also ship the reviewed code excerpts below. The shared licence text for those excerpts lives in [exercises/upstream](exercises/upstream/LICENSE-APACHE-2.0.txt).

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

## Code included in the exercises

| Source and revision | Imported code | Licence |
|---|---|---|
| [Physical Intelligence openpi at 215abfb](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/packages/openpi-client/src/openpi_client/image_tools.py) | [Image conversion and resize-with-pad](exercises/upstream/openpi_image_tools.py), source preserved with an attribution header | [Apache-2.0](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/LICENSE) |
| [Hugging Face LeRobot at 712d75a](https://github.com/huggingface/lerobot/blob/712d75a8ae62b1ddb9219992ad10c118241eb13a/src/lerobot/policies/act/modeling_act.py) | [ACTTemporalEnsembler](exercises/upstream/lerobot_act_ensemble.py), extracted with its Torch imports and original copyright header. Copyright 2024 Tony Z. Zhao and the Hugging Face team. | [Apache-2.0](https://github.com/huggingface/lerobot/blob/712d75a8ae62b1ddb9219992ad10c118241eb13a/LICENSE) |
| [Hugging Face notebooks at f83444a](https://github.com/huggingface/notebooks/tree/f83444a849d530baf746a31491a07a8697433781/lerobot) | [Train ACT](exercises/upstream/training-act.ipynb) and [Train SmolVLA](exercises/upstream/training-smolvla.ipynb), unmodified GPU notebooks used in Lab 60 | [Apache-2.0](https://github.com/huggingface/notebooks/blob/f83444a849d530baf746a31491a07a8697433781/LICENSE) |

A code licence does not imply anything about model, data, or asset licences. Each one is tracked separately.
