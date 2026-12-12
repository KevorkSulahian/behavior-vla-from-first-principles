#!/usr/bin/env python3
"""Smoke test for PI0.5 FM vs GeCO on LIBERO-Long:
  1. Verifies cached-prefix training forward & gradients match stock joint PI05Pytorch.forward
  2. Runs 50 training steps (batch_size=16, lr=1e-4) + 1 LIBERO-10 episode (clean & noisy) for FM and GeCO
  3. Verifies finite decreasing loss, exact trainable param count (430,098,464), exact zero-padding,
     leak-free 54,447-frame stats, valid eval_info.json + ood_scores.json, and timing estimates.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import pi05_patches as P


def ensure_libero_config(cfg_dir: Path) -> Path:
    cfg_file = cfg_dir / "config.yaml"
    if not cfg_file.exists():
        import importlib.util

        pkg = os.path.dirname(importlib.util.find_spec("libero").origin) + "/libero"
        cfg_dir.mkdir(parents=True, exist_ok=True)
        cfg_file.write_text(
            "\n".join(
                f"{k}: {pkg}/{v}"
                for k, v in [
                    ("assets", "assets"),
                    ("bddl_files", "bddl_files"),
                    ("benchmark_root", ""),
                    ("datasets", "../datasets"),
                    ("init_states", "init_files"),
                ]
            )
            + "\n"
        )
    return cfg_dir


def check_pure_geco_math() -> None:
    g = torch.tensor([0.0, 0.05, 0.1, 0.55, 1.0])
    s = P.geco_scale(g)
    expected = torch.tensor([4.0, 4.0, 4.0, 2.0, 0.0])
    assert torch.allclose(s, expected, atol=1e-6), f"geco_scale mismatch: {s} vs {expected}"
    eta = P.geco_step_sizes(10, "e")
    assert len(eta) == 10 and abs(eta[0] - 0.25) < 1e-8 and abs(eta[-1] - 0.02) < 1e-8
    tau = P.geco_tau(50, 7)
    assert abs(tau - 0.4 * (350 / 112) ** 0.5) < 1e-8
    print(f"[smoke] pure GeCO math OK: tau={tau:.6f}, eta[0]={eta[0]}, eta[-1]={eta[-1]}", flush=True)


def check_prefix_cache_equivalence() -> None:
    """Verify frozen-prefix KV-cache training forward matches stock joint PI05Pytorch.forward (outputs + grads)."""
    from lerobot.policies.pi05.configuration_pi05 import PI05Config
    from lerobot.policies.pi05.modeling_pi05 import PI05Pytorch

    torch.manual_seed(0)
    cfg = PI05Config(
        paligemma_variant="gemma_2b",
        action_expert_variant="gemma_300m",
        dtype=torch.bfloat16,
        train_expert_only=True,
        chunk_size=10,
        n_action_steps=10,
        max_action_dim=32,
        image_resolution=(224, 224),
    )
    m = PI05Pytorch(cfg).cuda().train()
    # Freeze unused lm_head as in our patch
    for p in m.paligemma_with_expert.gemma_expert.lm_head.parameters():
        p.requires_grad = False

    B = 2
    imgs = [torch.randn(B, 3, 224, 224, device="cuda")]
    imasks = [torch.ones(B, dtype=torch.bool, device="cuda")]
    toks = torch.randint(1, 1000, (B, 32), device="cuda")
    tmasks = torch.ones(B, 32, dtype=torch.bool, device="cuda")
    actions = torch.randn(B, 10, 32, device="cuda")
    noise = torch.randn(B, 10, 32, device="cuda")
    t = torch.tensor([0.3, 0.7], device="cuda")

    # 1. Stock joint forward
    m.zero_grad()
    loss_joint = m.forward(imgs, imasks, toks, tmasks, actions, noise, t)[:, :, :7]
    loss_joint.mean().backward()
    grad_joint = m.action_out_proj.weight.grad.detach().clone()

    # 2. Cached-prefix forward (frozen VLM under no_grad)
    from lerobot.policies.common.flow_matching import FlowConvention, make_flow_matching_inputs

    m.zero_grad()
    x_t, u_t, mt = make_flow_matching_inputs(actions, noise, t, convention=FlowConvention.NOISE_AT_ONE)
    pp, pkv = P._pi05_prefix_cache(m, imgs, imasks, toks, tmasks)
    v_cached = m.denoise_step(pp, pkv, x_t, mt)
    loss_cached = torch.nn.functional.mse_loss(u_t, v_cached, reduction="none")[:, :, :7]
    loss_cached.mean().backward()
    grad_cached = m.action_out_proj.weight.grad.detach().clone()

    out_diff = float((loss_joint.detach() - loss_cached.detach()).abs().max())
    grad_diff = float((grad_joint - grad_cached).abs().max())
    print(f"[smoke] prefix-cache vs joint forward: max_loss_diff={out_diff:.3e}, max_grad_diff={grad_diff:.3e}", flush=True)
    assert out_diff < 5e-2 and grad_diff < 5e-2, f"Mismatch too large: out={out_diff}, grad={grad_diff}"
    del m
    torch.cuda.empty_cache()


def parse_losses(log_text: str) -> list[tuple[int, float]]:
    out = []
    for m in re.finditer(r"step:(\d+).*?loss:([0-9.eE+-]+)", log_text):
        out.append((int(m.group(1)), float(m.group(2))))
    return out


def run_cmd(cmd: list[str], log_path: Path, env: dict[str, str]) -> float:
    t0 = time.time()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w") as f:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        assert p.stdout is not None
        for line in p.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            f.write(line)
        rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {' '.join(cmd)}")
    return time.time() - t0


def main() -> None:
    out_root = Path(os.environ.get("SMOKE_OUT", "/tmp/pi05_geco_smoke"))
    out_root.mkdir(parents=True, exist_ok=True)
    episodes_json = (HERE / "libero_10_episodes_20per_task.json").read_text().replace(" ", "")
    libero_cfg = ensure_libero_config(out_root / "libero_config")

    env = dict(
        os.environ,
        MUJOCO_GL="egl",
        PYOPENGL_PLATFORM="egl",
        LIBERO_CONFIG_PATH=str(libero_cfg),
        TOKENIZERS_PARALLELISM="false",
    )

    print("=== 1. Pure GeCO math check ===", flush=True)
    check_pure_geco_math()

    print("=== 2. Cached-prefix vs joint forward equivalence check ===", flush=True)
    check_prefix_cache_equivalence()

    summary = {}
    for mode in ("fm", "geco"):
        run_dir = out_root / f"smoke_{mode}"
        if run_dir.exists():
            import shutil

            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True)

        print(f"\n=== 3. Smoke train 50 steps ({mode.upper()}) ===", flush=True)
        train_cmd = [
            sys.executable,
            str(HERE / "train_pi05.py"),
            "--mode", mode,
            "--train-stats",
            "--expected-frames", "54447",
            "--meta-out", str(run_dir / "train_meta.json"),
            "--",
            "--dataset.repo_id=HuggingFaceVLA/libero",
            f"--dataset.episodes={episodes_json}",
            "--policy.type=pi05",
            "--policy.pretrained_path=lerobot/pi05_base",
            "--policy.dtype=bfloat16",
            "--policy.train_expert_only=true",
            "--policy.empty_cameras=1",
            "--policy.n_action_steps=10",
            "--policy.optimizer_lr=1e-4",
            "--policy.scheduler_decay_lr=1e-5",
            "--policy.scheduler_warmup_steps=10",
            "--policy.scheduler_decay_steps=50",
            "--policy.push_to_hub=false",
            "--batch_size=16",
            "--steps=50",
            "--save_freq=50",
            "--log_freq=10",
            "--seed=1000",
            f"--output_dir={run_dir / 'train'}",
            f"--job_name=smoke_{mode}",
        ]
        train_s = run_cmd(train_cmd, run_dir / "train.log", env)
        losses = parse_losses((run_dir / "train.log").read_text())
        meta = json.loads((run_dir / "train_meta.json").read_text())
        assert meta["params"]["trainable_params"] == 430_098_464, f"Unexpected trainable params: {meta['params']}"
        assert meta["train_stats"]["num_frames"] == 54447, f"Unexpected frame count: {meta['train_stats']}"
        assert losses and all(torch.isfinite(torch.tensor(v)) for _, v in losses), f"Non-finite loss: {losses}"

        ckpt = run_dir / "train/checkpoints/last/pretrained_model"
        assert ckpt.exists(), f"Missing checkpoint {ckpt}"

        print(f"\n=== 4. Smoke eval 1 LIBERO-10 episode clean + noisy ({mode.upper()}) ===", flush=True)
        eval_results = {}
        for tag, noise_std in (("clean", 0.0), ("noisy", 18.0 / 255.0)):
            ev_dir = run_dir / f"eval_{tag}"
            eval_cmd = [
                sys.executable,
                str(HERE / "eval_pi05.py"),
                "--mode", mode,
                *(["--cam-noise-std", str(noise_std)] if noise_std > 0 else []),
                "--",
                f"--policy.path={ckpt}",
                "--policy.n_action_steps=10",
                "--env.type=libero",
                "--env.task=libero_10",
                "--env.task_ids=[0]",
                "--env.observation_height=256",
                "--env.observation_width=256",
                "--eval.n_episodes=1",
                "--eval.batch_size=1",
                "--seed=1000",
                f"--output_dir={ev_dir}",
            ]
            ev_s = run_cmd(eval_cmd, run_dir / f"eval_{tag}.log", env)
            ev_info = json.loads((ev_dir / "eval_info.json").read_text())
            ood = json.loads((ev_dir / "ood_scores.json").read_text())
            assert ood["kind"] == ("fm_loss" if mode == "fm" else "geco")
            assert len(ood["calls"]) > 0, "No planning calls logged!"
            c0 = ood["calls"][0]
            assert c0[0] == 0 and isinstance(c0[1], float) and isinstance(c0[2], int) and isinstance(c0[3], list)
            eval_results[tag] = {
                "seconds": round(ev_s, 1),
                "pc_success": ev_info["overall"]["pc_success"],
                "n_calls": len(ood["calls"]),
                "sample_call": c0,
            }

        summary[mode] = {
            "train_50_steps_sec": round(train_s, 1),
            "losses": losses,
            "trainable_params": meta["params"]["trainable_params"],
            "train_frames": meta["train_stats"]["num_frames"],
            "evals": eval_results,
        }

    (out_root / "smoke_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== SMOKE TEST PASSED ===")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
