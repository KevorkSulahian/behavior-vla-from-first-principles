# Prompt for Lor: more evaluation episodes for the four π0.5 FM / GeCO models

You ran `experiments/pi05_geco/run_all.py` for us (results under `/root/results/pi05_{FM,GeCO}_s{1000,2000}`). We
now need **more evaluation episodes of the same four trained models**, for a pre-registered re-test
(`research/preregistration-early-warning.md` in the repository). No training unless a checkpoint is gone.

## Confirmation gate (stop before spending compute)

1. `cd` to your clone of `https://github.com/KevorkSulahian/behavior-vla-from-first-principles` and `git pull`
   (`main`). The scripts used below are `experiments/pi05_geco/eval_pi05.py` and `pi05_patches.py`, unchanged since
   your first run.
2. Check that these four checkpoints still exist:
   `/root/results/pi05_FM_s1000/train/checkpoints/last/pretrained_model`, and the same for `pi05_GeCO_s1000`,
   `pi05_FM_s2000`, `pi05_GeCO_s2000`.
3. Reply with: which checkpoints exist, the GPU, the estimated runtime and the estimated cost. **Wait for my
   confirmation.**
   * If a checkpoint is missing, retrain only that run with the original command (do not change any argument):
     `python3 experiments/pi05_geco/run_all.py --out-root /root/results --runs <missing run names>`, which trains
     and re-runs its three original evaluations (about 70 min training + 50 min evaluation per run on an L40S).

## The evaluations (8 jobs, about 8 GPU-hours on an L40S)

For each of the four runs, with `MODE=fm` for the FM runs and `MODE=geco` for the GeCO runs:

```bash
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl TOKENIZERS_PARALLELISM=false \
       LIBERO_CONFIG_PATH=/root/results/_libero_config
RUN=pi05_GeCO_s1000; MODE=geco   # repeat for pi05_FM_s1000/fm, pi05_FM_s2000/fm, pi05_GeCO_s2000/geco
CK=/root/results/$RUN/train/checkpoints/last/pretrained_model

# LIBERO-Long, 25 episodes per task (250)
python3 experiments/pi05_geco/eval_pi05.py --mode $MODE -- --policy.path=$CK --policy.n_action_steps=10 \
  --env.type=libero --env.task=libero_10 --env.observation_height=256 --env.observation_width=256 \
  --eval.n_episodes=25 --eval.batch_size=1 --seed=1000 \
  --output_dir=/root/results/$RUN/eval_libero_10_n25 > /root/results/$RUN/eval_libero_10_n25.log 2>&1

# LIBERO-Spatial (unseen), 10 episodes per task (100)
python3 experiments/pi05_geco/eval_pi05.py --mode $MODE -- --policy.path=$CK --policy.n_action_steps=10 \
  --env.type=libero --env.task=libero_spatial --env.observation_height=256 --env.observation_width=256 \
  --eval.n_episodes=10 --eval.batch_size=1 --seed=1000 \
  --output_dir=/root/results/$RUN/eval_libero_spatial_n10 > /root/results/$RUN/eval_libero_spatial_n10.log 2>&1
```

* Keep `--seed=1000` and every other argument exactly as above: the first 5 episodes per task must repeat the
  original evaluation (we check this), and FM and GeCO must see the same starting scenes.
* Run the LIBERO-Long jobs first (they matter most), all four models, then the Spatial ones.
* Two jobs may share the GPU if memory and CPU allow; otherwise run them one after another.
* Each finished job writes `eval_info.json` and `ood_scores.json` in its output folder. If a job crashes, delete its
  output folder and rerun it; do not resume a partial evaluation.

## Deliverable

One archive with **only** JSON files and logs (no videos, no checkpoints):

```bash
cd /root/results && tar czf pi05_extend_results.tar.gz \
  pi05_*/eval_libero_10_n25/eval_info.json pi05_*/eval_libero_10_n25/ood_scores.json \
  pi05_*/eval_libero_spatial_n10/eval_info.json pi05_*/eval_libero_spatial_n10/ood_scores.json \
  pi05_*/eval_libero_10_n25.log pi05_*/eval_libero_spatial_n10.log
```

Then report, per run and suite, the success rate and the number of logged calls, and give me the archive.
Do not analyse the results beyond that: the analysis is fixed in advance and runs on our side.
