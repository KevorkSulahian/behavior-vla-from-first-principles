"""Render-dropout probe (Module 25 debugging, claim C-SIM-006).

Loads ONE task scene with the official evaluator config, then cycles through renderer variants at runtime,
stepping zero actions and measuring the fraction of head-camera frames whose scene geometry is missing
(sky-dominated, same rule as scripts/diagnostics/render_dropout.py). One scene load, many settings.

RUN ON WINDOWS: python C:\\b1k\\smoke\\render_probe.py --task turning_on_radio --steps 120
"""
import argparse
import json
import pathlib
import sys
import time

OUT_ROOT = pathlib.Path(__file__).resolve().parent / "out"


def sky_fraction(img):
    import numpy as np
    f = np.asarray(img)[..., :3].astype(np.int16)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    return float(((b > 170) & (b >= r + 5) & (g > 150)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="turning_on_radio")
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--instance", type=int, default=0)
    ap.add_argument("--only", default="", help="comma-separated variant names")
    a = ap.parse_args()
    out = OUT_ROOT / f"render_probe_{a.task}"
    out.mkdir(parents=True, exist_ok=True)

    import hydra
    import omnigibson as og
    from omegaconf import OmegaConf
    from omnigibson.learning import eval as E
    from omnigibson.macros import gm
    E.register_omegaconf_resolvers()
    with hydra.initialize_config_dir(str(pathlib.Path(E.__file__).parent / "configs"), version_base="1.1"):
        cfg = hydra.compose("base_config.yaml", overrides=["policy=local", f"task.name={a.task}", "log_path=" + str(out),
                                                            "partial_scene_load=false", "max_steps=100000"])
    OmegaConf.resolve(cfg)
    gm.HEADLESS = True
    ev = E.Evaluator(cfg)
    ev.load_task_instance(a.instance)
    ev.reset()
    import carb
    import numpy as np
    import torch as th
    S = carb.settings.get_settings()
    keys = ["/rtx/rendermode", "/rtx/post/aa/op", "/rtx/post/dlss/execMode", "/app/asyncRendering",
            "/app/asyncRenderingLowLatency", "/rtx/hydra/enableSemanticSchema", "/app/renderer/waitIdle",
            "/app/hydraEngine/waitIdle", "/rtx/translucency/enabled", "/rtx/raytracing/fractionalCutoutOpacity",
            "/rtx/pathtracing/spp", "/rtx/pathtracing/totalSpp", "/rtx/pathtracing/maxBounces",
            "/rtx/pathtracing/optixDenoiser/enabled"]
    rep = {"task": a.task, "initial_settings": {k: S.get(k) for k in keys}, "variants": {}}
    print("INITIAL", rep["initial_settings"], flush=True)
    head = next(k for k in ev.obs if k.endswith("::rgb") and "left" not in k and "right" not in k)
    zero = th.zeros(23)

    def run(name, n_render=1):
        ev.video_writer = E.create_video_writer(fpath=str(out / f"{name}.mp4"), resolution=(448, 672))
        sky = []
        t0 = time.perf_counter()
        for _ in range(a.steps):
            o, *_ = ev.env.step(zero, n_render_iterations=n_render)
            ev.obs = ev._preprocess_obs(o)
            ev._write_video()
            sky.append(sky_fraction(ev.obs[head]))
        ev.video_writer = None
        s = np.array(sky)
        r = {"dropout_rate": float((s >= 0.4).mean()), "fps": round(a.steps / (time.perf_counter() - t0), 2),
             "settings": {k: S.get(k) for k in keys}, "n_render_iterations": n_render}
        rep["variants"][name] = r
        print("VARIANT", name, json.dumps(r), flush=True)
        (out / "render_probe.json").write_text(json.dumps(rep, indent=2, default=str))

    variants = [
        ("baseline", lambda: None, 1),
        ("render_iters_2", lambda: None, 2),
        ("aa_off", lambda: S.set_int("/rtx/post/aa/op", 0), 1),
        ("aa_taa", lambda: S.set_int("/rtx/post/aa/op", 1), 1),
        ("wait_idle", lambda: (S.set_int("/rtx/post/aa/op", rep["initial_settings"]["/rtx/post/aa/op"] or 3),
                               S.set_bool("/app/hydraEngine/waitIdle", True), S.set_bool("/app/renderer/waitIdle", True)), 1),
        ("pathtracing", lambda: S.set_string("/rtx/rendermode", "PathTracing"), 1),
        ("pt_fast", lambda: (S.set_string("/rtx/rendermode", "PathTracing"), S.set_int("/rtx/pathtracing/spp", 1),
                             S.set_int("/rtx/pathtracing/totalSpp", 1), S.set_int("/rtx/pathtracing/maxBounces", 2),
                             S.set_int("/rtx/pathtracing/maxSpecularAndTransmissionBounces", 2),
                             S.set_bool("/rtx/pathtracing/optixDenoiser/enabled", True)), 1),
        ("rt_again", lambda: S.set_string("/rtx/rendermode", "RaytracedLighting"), 1),
        ("pt_fast_again", lambda: S.set_string("/rtx/rendermode", "PathTracing"), 1),
        ("pt_fast_4spp", lambda: (S.set_int("/rtx/pathtracing/spp", 4), S.set_int("/rtx/pathtracing/totalSpp", 4)), 1),
    ]
    only = set(filter(None, a.only.split(",")))
    for name, setup, nr in variants:
        if only and name not in only:
            continue
        setup()
        run(name, nr)
    print("PROBE DONE", flush=True)
    ev.env.close()
    og.shutdown()


if __name__ == "__main__":
    sys.exit(main())
