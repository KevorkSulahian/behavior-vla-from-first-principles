---
license: apache-2.0
library_name: lerobot
pipeline_tag: robotics
base_model: lerobot/smolvla_base
datasets:
- HuggingFaceVLA/libero
tags:
- robotics
- vision-language-action
- smolvla
- lerobot
- flow-matching
- out-of-distribution-detection
- libero
- reproduction
- neurips-2026-repro-hackathon
- neurips-2026-repro
- reproducibility
- arxiv:2603.17834
---

# SmolVLA + GeCO on LIBERO-Goal: a policy that reports when it is out of its depth

A [SmolVLA](https://huggingface.co/lerobot/smolvla_base) policy fine-tuned on the LIBERO-Goal demonstrations with
**GeCO** (Generative Control as Optimization, [arXiv 2603.17834](https://arxiv.org/abs/2603.17834)) instead of standard
flow matching. Besides an action chunk, every planning call gives a number for free: the norm of the action field where
the optimisation stops. It is small on familiar scenes and large on unfamiliar ones, so it works as an
out-of-distribution (OOD) alarm with no extra network, ensemble or repeated sampling.

This checkpoint is the final model of a public reproduction of the paper's Table 5 on a VLA:
[Space](https://huggingface.co/spaces/herooooooooo/repro-generative-control-as-optimization) ·
[agent trace](https://huggingface.co/datasets/herooooooooo/repro-generative-control-as-optimization-trace) (code in the Space's
`code/` folder; this is run `G2n`).

## What it is

- **Base model:** `lerobot/smolvla_base` (450M parameters: SmolVLM2 vision-language backbone, frozen, plus a 100M
  flow-matching action expert, trained).
- **Training objective:** GeCO's time-unconditional flow matching. The action expert sees a noisy chunk
  $x = \gamma a + (1-\gamma)\varepsilon$ with a **fixed** time input ($t = 0$), and is trained so that expert actions
  are zeros of its field. SmolVLA's 25 padded action dimensions are held at zero in training and inference (without
  this, the padding leaks the noise level to a model that is meant to infer it; see the Space).
- **Normalisation:** state and action statistics from the 428 LIBERO-Goal training episodes only. (LeRobot's default
  uses the whole dataset, LIBERO-Spatial included, which leaks the OOD suite into the pipeline.)
- **Inference:** from noise, 10 optimisation steps $a \leftarrow a - \eta_k f(a)$ with the paper's VLA step sizes
  (App. E: 0.25 decaying geometrically to 0.02), 10 of the 50 predicted actions executed per call.
- **OOD score:** the field norm $\lVert f(a_{10}) \rVert$ over the 7 real action dimensions of the whole 50-step chunk,
  once per planning call.

## Results (LIBERO, closed loop, 100 episodes per suite)

Trained on LIBERO-Goal (in distribution); LIBERO-Spatial is out of distribution (unseen layouts and instructions).
AUROC over planning calls, 20 calls sampled per episode, 95% bootstrap interval over episodes.

| | This model (GeCO) | Same recipe, standard flow matching (FM-loss score) | Paper, Table 5 |
|---|---|---|---|
| OOD AUROC (raw per-call score) | **0.917** [0.894, 0.934] | 0.854 [0.822, 0.882] | 0.93 (GeCO) vs 0.53 (baseline) |
| OOD calls flagged at 90% of ID calls kept | 69.9% | 53.8% | 82.4-84.0% |
| LIBERO-Goal task success | **97%** | 87% | |
| LIBERO-Spatial task success | 0% | 0% | |

Paired over the same starting scenes, GeCO minus baseline AUROC is +0.063 [+0.033, +0.095] for this seed. With the
paper's online filters (moving average or leaky bucket over the 10 refinement steps of a call, thresholds calibrated
to keep 90% of ID calls) the per-call AUROC reaches 0.98-0.99 and 95-97% of OOD calls are flagged, but at that
operating point about 40% of ID episodes would also be stopped at least once. Full tables, intervals and the
reasoning: the Space.

On LIBERO-Goal held-out runs the median score was 2.65 per call, on LIBERO-Spatial 5.33. **A threshold of 4.40** kept
90% of LIBERO-Goal calls in our evaluation; treat it as a starting point and recalibrate on your own in-distribution
data, since the score's scale depends on the chunk size and the scene.

## How to use it

The GeCO sampler is a patch on LeRobot 0.7's SmolVLA (it replaces the training target and the sampler), so use it with
the reproduction's code (the `code/` folder of the
[reproduction Space](https://huggingface.co/spaces/herooooooooo/repro-generative-control-as-optimization)):

```bash
git clone https://huggingface.co/spaces/herooooooooo/repro-generative-control-as-optimization geco && cd geco/code
# environment: LeRobot 0.7.0, torch 2.11 (exact versions: experiments/lerobot/modal/requirements.txt)
python experiments/lerobot/eval_variant.py --geco --geco-zero-pad --geco-schedule e -- \
  --policy.path=herooooooooo/smolvla-geco-libero-goal \
  --rename_map='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}' \
  --policy.n_action_steps=10 --env.type=libero --env.observation_height=256 --env.observation_width=256 \
  --env.task=libero_goal --eval.n_episodes=10 --seed=1000 --eval.batch_size=1 --output_dir=out/libero_goal
# success rates in out/libero_goal/eval_info.json, one OOD score per planning call in out/libero_goal/ood_scores.json
```

In your own loop, apply the patch before building the policy and read the scores it records:

```python
import importlib.util
spec = importlib.util.spec_from_file_location("variants", "experiments/lerobot/variants.py")
V = importlib.util.module_from_spec(spec); spec.loader.exec_module(V)
stats = V.patch_geco(k_max=10, zero_pad=True, schedule="e")   # patches SmolVLA's forward and sampler
# ... build the policy from this checkpoint with LeRobot and call policy.select_action(batch) as usual ...
episode, final_norm, steps_used, norms_per_step = stats["calls"][-1]   # the latest planning call
if final_norm > 4.40:
    print("this scene looks unfamiliar to the policy")
```

## Training

10,000 steps at batch 16 (about 3 epochs of LIBERO-Goal), seed 1000, AdamW at 1e-4 with LeRobot's SmolVLA defaults,
on one laptop RTX 4090 (16 GB). The exact training and evaluation commands are in this repository's `train_config.json` and in the
reproduction's run records.

## Limitations

- **One training seed** for this Goal-only-statistics model. The earlier models (dataset-wide statistics) were
  trained with two seeds and gave the same paired gap, about +0.06 AUROC.
- **LIBERO-Goal only.** It solves none of the LIBERO-Spatial tasks; its use outside LIBERO-Goal is as an alarm, not
  as a policy.
- **Shorter training than the paper's LIBERO policies** (10k steps at batch 16, against 30k), and a VLA rather than
  the paper's small transformer.
- **No adaptive computation.** The paper's early-stopping threshold never fires at this scale, so every call uses all
  10 steps.
- **Simulation only.** Not tested on a real robot.
- The score separates suites that differ in layout and wording. How it behaves on subtler shifts (lighting, a new
  object in a known scene) is not measured.

## Citation

```bibtex
@article{zhang2026geco,
  title   = {Generative Control as Optimization: Time Unconditional Flow Matching for Adaptive and Robust Robotic Control},
  author  = {Zhang, Zunzhe and Huang, Runhan and Liu, Yicheng and Zhu, Shaoting and Mou, Linzhan and Zhao, Hang},
  journal = {arXiv preprint arXiv:2603.17834},
  year    = {2026}
}
```
