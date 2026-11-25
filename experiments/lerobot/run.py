#!/usr/bin/env python3
"""Phase 2 launcher: one registry entry per run (Parts A–C), exact commands, one folder per run.

  python3 experiments/lerobot/run.py --list
  python3 experiments/lerobot/run.py A3 --dry-run          # print the exact commands
  python3 experiments/lerobot/run.py A3 [--steps 10000] [--trials 10] [--suites libero_spatial,libero_object]
  python3 experiments/lerobot/run.py A3 --smoke             # 20 train steps + 1 episode: plumbing check only

Results: experiments/results/phase2/<RUN>_<UTC>/{run.json, train.log, train/, eval_<suite>/eval_info.json}
Reduced protocol (default, chosen 2026-11-25): train on all 40 LIBERO tasks, 10k steps, evaluate libero_spatial +
libero_object with 10 trials per task. Scale --steps/--trials/--suites up for the full protocol.
"""
import argparse
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PY = ROOT / "envs/lerobot/.venv/bin/python"
A = HERE / "assets"
# smolvla_base was pre-trained with cameras camera1..3; LIBERO provides image (agentview) + image2 (wrist).
# Same map at train and eval time; SmolVLA skips the absent camera3. (C5 trains from scratch: no rename needed.)
RENAME = '--rename_map={"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}'
SMOL_BATCH = 16  # largest that fits full fine-tuning (C4) on 16 GB; kept equal for every SmolVLA run
SMOL = ["--policy.type=smolvla", "--policy.pretrained_path=lerobot/smolvla_base", f"--batch_size={SMOL_BATCH}", RENAME]

# Actions executed per prediction at eval time, fixed for every run (B8 uses its own 26->20 rule). LeRobot's default
# executes the whole 50-action chunk open-loop; HuggingFaceVLA/smolvla_libero used 1 (re-plan every step). Published
# SmolVLA LIBERO numbers are sensitive to this, so it is recorded in run.json and kept equal across runs.
EXEC_STEPS = 10

# id: (title, part, wrapper args, extra lerobot-train args, eval wrapper args, what it teaches)
RUNS = {
    "A1": ("ACT (no language)", "A", [], ["--policy.type=act", "--batch_size=32"], [],
           "Action chunking + CVAE from scratch. No language input, so with 40 tasks it cannot know WHICH task."),
    "A2": ("Diffusion Policy (no language)", "A", [], ["--policy.type=diffusion", "--batch_size=32"], [],
           "DDPM denoising of action sequences from scratch; contrast with flow matching."),
    "A3": ("SmolVLA fine-tune (= B0 = C1)", "A", [], SMOL, [],
           "Small VLA: frozen SmolVLM2 + trained flow-matching expert; language-conditioned."),
    "B1": ("+ correlated noise", "B", ["--corr-noise", str(A / "libero_chunk_L.pt")], SMOL,
           ["--corr-noise", str(A / "libero_chunk_L.pt")], "Noise shaped like real action chunks (β=0.5)."),
    "B2": ("task ids instead of language", "B", ["--task-ids", str(A / "libero_task_ids.json")], SMOL,
           ["--task-ids", str(A / "libero_task_ids.json")], "Does the language path matter, or only task identity?"),
    "B5": ("+ multi-sample flow matching K=8", "B", ["--multisample", "8"], SMOL, [],
           "8 noise/time draws per VLM pass: lower-variance gradients at small extra cost."),
    "B8": ("+ action compression 26->20 (eval only, reuses A3)", "B", None, None, ["--compress", "26", "20"],
           "Execute 26 predicted actions in 20 steps: faster episodes; does success drop?"),
    "C2": ("train vision encoder, freeze LM", "C", ["--variant", "vision_only"], SMOL, [],
           "Do the robot's 'eyes' need adapting?"),
    "C3": ("train LM, freeze vision", "C", [], SMOL + ["--policy.freeze_vision_encoder=true",
                                                          "--policy.train_expert_only=false"], [],
           "Does the 'reasoning' part need adapting?"),
    "C4": ("train everything", "C", [], SMOL + ["--policy.freeze_vision_encoder=false",
                                                   "--policy.train_expert_only=false"], [],
           "Full fine-tune: most capacity, most risk of forgetting/overfitting."),
    "C5": ("no internet pre-training (VLM random init)", "C", [],
           # batch 8: from-scratch C5 at batch 16 exhausted 16 GB and spilled to shared memory (~94 s/step) in the
           # 2026-11-26 smoke check. Compare with C1-C4 per sample seen, not per step.
           ["--policy.type=smolvla", "--policy.load_vlm_weights=false", "--batch_size=8",
            "--policy.freeze_vision_encoder=false", "--policy.train_expert_only=false"], [],
           "What does web-scale pre-training buy? Same architecture from scratch."),
}


def ensure_libero_config():
    """LeRobot's LIBERO package prompts interactively on first import unless config.yaml exists. Write the defaults."""
    cfg_dir = ROOT / "envs/lerobot/libero_config"
    if (cfg_dir / "config.yaml").exists():
        return
    pkg = subprocess.run([str(PY), "-c", "import importlib.util,os;print(os.path.dirname(importlib.util.find_spec('libero').origin))"],
                         capture_output=True, text=True).stdout.strip().splitlines()[-1] + "/libero"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "config.yaml").write_text("\n".join(f"{k}: {pkg}/{v}" for k, v in [
        ("assets", "assets"), ("bddl_files", "bddl_files"), ("benchmark_root", ""), ("datasets", "../datasets"),
        ("init_states", "init_files")]) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--steps", type=int, default=10_000)
    ap.add_argument("--trials", type=int, default=10, help="episodes per task")
    ap.add_argument("--suites", default="libero_spatial,libero_object")
    ap.add_argument("--from-run", default=None, help="B8: folder of a finished A3 run to reuse its checkpoint")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.list or not a.run:
        for k, v in RUNS.items():
            print(f"{k:3} [{v[1]}] {v[0]:48} {v[5]}")
        return
    title, part, wargs, targs, eargs, why = RUNS[a.run]
    steps, trials = (20, 1) if a.smoke else (a.steps, a.trials)
    suites = ["libero_spatial"] if a.smoke else a.suites.split(",")
    run = ROOT / "experiments/results/phase2" / f"{a.run}{'_smoke' if a.smoke else ''}_{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    cmds = []
    if targs is not None:
        cmds.append(("train", [str(PY), str(HERE / "train_variant.py"), *wargs, "--",
                               "--dataset.repo_id=HuggingFaceVLA/libero", *targs, f"--steps={steps}",
                               f"--save_freq={steps}", "--log_freq=50", f"--output_dir={run / 'train'}",
                               "--policy.push_to_hub=false", f"--job_name={a.run}"]))
        ckpt = run / "train/checkpoints/last/pretrained_model"
    else:
        if not a.from_run and not a.dry_run:
            sys.exit("B8 needs --from-run <A3 run folder>")
        ckpt = Path(a.from_run or "<A3 run>") / "train/checkpoints/last/pretrained_model"
    uses_rename = (targs is None) or (RENAME in targs)  # B8 reuses an A3 checkpoint
    for s in suites:
        cmds.append((f"eval_{s}", [str(PY), str(HERE / "eval_variant.py"), *eargs, "--", f"--policy.path={ckpt}",
                                   *([RENAME] if uses_rename else []),
                                   *([] if a.run == "B8" else [f"--policy.n_action_steps={EXEC_STEPS}"]),
                                   # render at the dataset's 256x256 (LiberoEnv default is 360x360): Diffusion's
                                   # spatial-softmax encoder is size-fixed, and every policy then sees training-size images
                                   "--env.type=libero", "--env.observation_height=256", "--env.observation_width=256",
                                   f"--env.task={s}", f"--eval.n_episodes={trials}",
                                   "--eval.batch_size=1", *(["--env.task_ids=[0]"] if a.smoke else []),
                                   f"--output_dir={run / f'eval_{s}'}"]))
    if a.dry_run:
        for name, c in cmds:
            print(f"# {name}\n{' '.join(c)}\n")
        return
    run.mkdir(parents=True)
    ensure_libero_config()
    meta = {"run": a.run, "title": title, "part": part, "teaches": why, "steps": steps, "trials_per_task": trials,
            "suites": suites, "smoke": a.smoke, "eval_n_action_steps": None if a.run == "B8" else EXEC_STEPS, "commands": {n: c for n, c in cmds},
            "label": {"A": "BASELINE_MODEL", "B": "PIBEHAVIOR_LITE_ABLATION", "C": "VLA_ANATOMY"}[part]}
    (run / "run.json").write_text(json.dumps(meta, indent=2))
    # LIBERO asks an interactive question on first import unless a config exists; assets download on first use.
    env = dict(os.environ, MUJOCO_GL="egl" if os.environ.get("MUJOCO_GL") == "egl" else "glx",
               DISPLAY=os.environ.get("DISPLAY", ":0"), LIBERO_CONFIG_PATH=str(ROOT / "envs/lerobot/libero_config"))
    for name, c in cmds:
        with open(run / f"{name}.log", "w") as log:
            rc = subprocess.run(c, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
        meta.setdefault("returncodes", {})[name] = rc
        (run / "run.json").write_text(json.dumps(meta, indent=2))
        if rc:
            sys.exit(f"{name} failed (rc={rc}); see {run / f'{name}.log'}")
    print("done:", run)


if __name__ == "__main__":
    main()
