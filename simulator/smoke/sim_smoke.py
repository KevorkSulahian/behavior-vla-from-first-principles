#!/usr/bin/env python
# ============================================================================
# Module 25 — OmniGibson / Isaac Sim smoke test using the OFFICIAL Evaluator class.
# DERIVED FROM : BEHAVIOR-1K/OmniGibson/omnigibson/learning/eval.py (Evaluator) @ 684a8305
# RUN WITH     : ~/miniforge3/envs/behavior/bin/python simulator/smoke/sim_smoke.py --task make_microwave_popcorn
# SIDE EFFECTS : launches Isaac Sim headless; writes simulator/smoke/out/<task>/ (json, png, mp4)
# ============================================================================
"""Milestones: 1 import, 2 load scene, 3 R1Pro, 4 obs dict, 5 23-D action space, 6 zero-action steps,
7 three RGB cameras rendered, 8 short video, 9 clean shutdown. Records RAM, VRAM, startup, FPS."""

import argparse
import json
import pathlib
import subprocess
import sys
import time

OUT_ROOT = pathlib.Path(__file__).resolve().parent / "out"


def vram():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return int(out.split()[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="make_microwave_popcorn")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--instance", type=int, default=0)
    ap.add_argument("--full-scene", action="store_true", help="official protocol: partial_scene_load=false")
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-flatcache", action="store_true", help="diagnostic: render from USD instead of Fabric")
    a = ap.parse_args()
    out = OUT_ROOT / (a.task + a.tag)
    out.mkdir(parents=True, exist_ok=True)
    rep = {"task": a.task, "milestones": {}, "vram_mib_before": vram()}
    t0 = time.perf_counter()

    def ms(k, **v):
        rep["milestones"][k] = {"ok": True, "t_s": round(time.perf_counter() - t0, 1), **v}
        print("MILESTONE", k, rep["milestones"][k], flush=True)

    import hydra
    import omnigibson as og
    import psutil
    from omegaconf import OmegaConf
    from omnigibson.learning import eval as E
    from omnigibson.macros import gm
    ms("1_import")

    if a.no_flatcache:
        gm.ENABLE_FLATCACHE = False  # eval.py sets True at import; must be overridden before the sim launches
    rep["flatcache"] = gm.ENABLE_FLATCACHE
    E.register_omegaconf_resolvers()
    with hydra.initialize_config_dir(str(pathlib.Path(E.__file__).parent / "configs"), version_base="1.1"):
        cfg = hydra.compose("base_config.yaml", overrides=["policy=local", f"task.name={a.task}", "log_path=" + str(out),
                                                            f"partial_scene_load={str(not a.full_scene).lower()}", f"max_steps={a.steps + 50}"])
    OmegaConf.resolve(cfg)
    gm.HEADLESS = True
    ev = E.Evaluator(cfg)
    ms("2_scene_loaded", scene=ev.env.task.scene_name, vram_mib=vram(), rss_gb=round(psutil.Process().memory_info().rss / 1e9, 2))
    ms("3_r1pro", robot=ev.robot.model_name, n_joints=int(ev.robot.n_joints), action_dim=int(ev.robot.action_dim))
    ev.load_task_instance(a.instance)
    ev.reset()
    obs = ev.obs
    rep["obs_keys"] = {k: list(getattr(v, "shape", ())) for k, v in obs.items()}
    ms("4_obs_dict", n_keys=len(obs))
    ctrl = {name: {"start": int(ev.robot.controller_action_idx[name][0]), "dim": len(ev.robot.controller_action_idx[name])}
            for name in ev.robot.controller_action_idx}
    rep["controller_action_layout"] = ctrl
    assert int(ev.robot.action_dim) == 23, ev.robot.action_dim
    ms("5_action_space_23", layout=ctrl)

    import numpy as np
    import torch as th
    ev.video_writer = E.create_video_writer(fpath=str(out / "zero_action.mp4"), resolution=(448, 672))
    zero = th.zeros(23)
    ts = time.perf_counter()
    for _ in range(a.steps):
        o, _, term, trunc, info = ev.env.step(zero, n_render_iterations=1)
        ev.obs = ev._preprocess_obs(o)
        ev._write_video()
    fps = a.steps / (time.perf_counter() - ts)
    ms("6_zero_steps", steps=a.steps, fps=round(fps, 2), vram_mib=vram(), rss_gb=round(psutil.Process().memory_info().rss / 1e9, 2))
    import imageio
    cams = {k: v for k, v in ev.obs.items() if k.endswith("::rgb")}
    for k, v in cams.items():
        imageio.imwrite(out / (k.split(":")[-3] + ".png"), np.asarray(v)[..., :3])
    ms("7_three_rgb", cams={k: list(v.shape) for k, v in cams.items()})
    ev.video_writer = None
    ms("8_video", path=str(out / "zero_action.mp4"))
    rep["vram_mib_peak_observed"] = vram()
    (out / "sim_smoke.json").write_text(json.dumps(rep, indent=2, default=str))
    ev.env.close()
    rep["milestones"]["9_shutdown"] = {"ok": True, "t_s": round(time.perf_counter() - t0, 1)}
    (out / "sim_smoke.json").write_text(json.dumps(rep, indent=2, default=str))
    print("SMOKE PASS", flush=True)
    og.shutdown()


if __name__ == "__main__":
    sys.exit(main())
