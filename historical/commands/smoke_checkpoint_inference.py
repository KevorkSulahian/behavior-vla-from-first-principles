#!/usr/bin/env python
# ============================================================================
# DERIVED FROM : scripts/serve_b1k.py::create_policy + main (wrapper construction)
#                src/b1k/policies/policy_config.py::create_trained_policy
# COMMIT       : ca556f74a455cef7987a2be4537b5ac85cc56dd7
# RUN WITH     : historical/upstream/behavior-1k-solution/.venv/bin/python (Python 3.11, jax 0.5.3)
#                python smoke_checkpoint_inference.py --ckpt ~/models/checkpoint_4 --task 40 [--verify-sha]
# SIDE EFFECTS : reads checkpoint; uses GPU; writes historical/verification/smoke_<ckpt>.json
# REQUIRES     : ~7-8 GB VRAM measured (see output); checkpoint downloaded
# OBSERVED     : see the JSON written next to this script's verification folder (never edited by hand)
# ============================================================================
"""Gate E smoke test: A import, B config, C metadata, D manifest, E shapes, F dummy inference
through the full B1KPolicyWrapper (correction rules, compression, rolling inpainting, stage voting)."""

import argparse
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.85")
os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")

COURSE = pathlib.Path(__file__).resolve().parents[2]
UP = COURSE / "historical/upstream/behavior-1k-solution"
os.chdir(UP)  # configs resolve relative asset dirs from the solution root


def gpu_used_mib():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return int(out.strip().splitlines()[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--task", type=int, required=True)
    ap.add_argument("--verify-sha", action="store_true")
    ap.add_argument("--calls", type=int, default=6)
    a = ap.parse_args()
    ckpt = pathlib.Path(os.path.expanduser(a.ckpt)).resolve()
    rep = {"ckpt": str(ckpt), "task": a.task, "steps": {}}

    def step(name, fn):
        t0 = time.perf_counter()
        try:
            v = fn()
            rep["steps"][name] = {"ok": True, "s": round(time.perf_counter() - t0, 2), **(v or {})}
        except Exception as e:  # record and stop
            rep["steps"][name] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            raise
        print(name, rep["steps"][name], flush=True)

    ctx = {}
    gpu0 = gpu_used_mib()

    def A():
        import jax
        from b1k.policies import policy_config  # noqa: F401
        from b1k.shared.eval_b1k_wrapper import B1KPolicyWrapper  # noqa: F401
        return {"jax": jax.__version__, "devices": [str(d) for d in jax.devices()]}

    def B():
        from b1k.training import config as C
        cfg = C.get_config("pi_behavior_b1k_fast")
        ctx["cfg"] = cfg
        m = cfg.model
        return {"action_dim": m.action_dim, "action_horizon": m.action_horizon, "correlation_beta": m.correlation_beta,
                "use_kv_transform": m.use_kv_transform, "fast_loss_weight": m.fast_loss_weight,
                "use_knowledge_insulation": m.use_knowledge_insulation, "num_flow_samples": cfg.num_flow_samples}

    def Cm():
        md = json.loads((ckpt / "params/_METADATA").read_text())
        tree = md.get("tree_metadata", md)
        keys = list(tree)[:3]
        ns = json.loads((ckpt / "assets/IliaLarchenko/behavior_224_rgb/norm_stats.json").read_text())["norm_stats"]
        return {"n_param_entries": len(tree), "example_keys": keys,
                "corr_shape": [len(ns["actions"]["action_correlation_cholesky"])] * 2}

    def D():
        man = json.loads((COURSE / "models/manifests/behavior_submission_89545bc1.json").read_text())
        prefix = ckpt.name + "/"
        files = [f for f in man["files"] if f["path"].startswith(prefix)]
        missing, bad, checked = [], [], 0
        for f in files:
            p = ckpt / f["path"][len(prefix):]
            if not p.exists():
                missing.append(f["path"]); continue
            if p.stat().st_size != f["bytes"]:
                bad.append(f["path"]); continue
            if a.verify_sha and f["lfs_sha256"]:
                h = hashlib.sha256()
                with p.open("rb") as fh:
                    for chunk in iter(lambda: fh.read(1 << 24), b""):
                        h.update(chunk)
                if h.hexdigest() != f["lfs_sha256"]:
                    bad.append(f["path"])
                checked += 1
        if missing or bad:
            raise RuntimeError(f"missing={missing} bad={bad}")
        return {"files": len(files), "sha256_checked": checked}

    def E_load():
        from b1k.policies import policy_config
        t0 = time.perf_counter()
        pol = policy_config.create_trained_policy(ctx["cfg"], ckpt, sample_kwargs={"num_steps": 20})
        ctx["pol"] = pol
        return {"load_s": round(time.perf_counter() - t0, 1), "gpu_mib_after_load": gpu_used_mib() - gpu0}

    def F():
        import numpy as np
        from b1k.shared.eval_b1k_wrapper import B1KPolicyWrapper, B1KWrapperConfig
        w = B1KPolicyWrapper(ctx["pol"], task_id=a.task, config=B1KWrapperConfig())
        rng = np.random.default_rng(0)
        prop = np.zeros(256, np.float32)
        prop[193:195] = 0.05; prop[232:234] = 0.05  # half-open grippers
        obs = {"robot_r1::proprio": prop, "task_id": np.array([a.task]),
               "robot_r1::robot_r1:zed_link:Camera:0::rgb": rng.integers(0, 255, (720, 720, 4), dtype=np.uint8),
               "robot_r1::robot_r1:left_realsense_link:Camera:0::rgb": rng.integers(0, 255, (480, 480, 4), dtype=np.uint8),
               "robot_r1::robot_r1:right_realsense_link:Camera:0::rgb": rng.integers(0, 255, (480, 480, 4), dtype=np.uint8)}
        lat, acts = [], []
        n_steps = a.calls * w.config.execute_in_n_steps
        for i in range(n_steps):
            t0 = time.perf_counter()
            act = w.act(obs).numpy()
            dt = time.perf_counter() - t0
            if i % w.config.execute_in_n_steps == 0:
                lat.append(dt)
            acts.append(act)
        A_ = np.stack(acts)
        if not np.isfinite(A_).all():
            raise RuntimeError("non-finite actions")
        if A_.shape[1] != 23:
            raise RuntimeError(f"bad action dim {A_.shape}")
        np.save(COURSE / f"historical/verification/smoke_actions_{ckpt.name}.npy", A_)
        return {"env_steps": n_steps, "model_calls": len(lat), "first_call_s(incl. jit)": round(lat[0], 2),
                "steady_call_s_mean": round(float(np.mean(lat[2:])), 3) if len(lat) > 2 else None,
                "action_shape_per_step": list(A_.shape[1:]), "inpainting_used": w.next_initial_actions is not None,
                "final_stage": w.current_stage, "gpu_mib_peak_observed": gpu_used_mib() - gpu0,
                "action_abs_max": float(np.abs(A_).max())}

    try:
        for n, f in [("A_import", A), ("B_config", B), ("C_metadata", Cm), ("D_manifest", D), ("E_load", E_load), ("F_dummy_inference", F)]:
            step(n, f)
        rep["result"] = "PASS"
    except Exception:
        rep["result"] = "FAIL"
    rep["date"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    out = COURSE / f"historical/verification/smoke_{ckpt.name}.json"
    out.write_text(json.dumps(rep, indent=2))
    print("wrote", out, rep["result"])
    sys.exit(0 if rep["result"] == "PASS" else 1)


if __name__ == "__main__":
    main()
