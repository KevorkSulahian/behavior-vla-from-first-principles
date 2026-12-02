#!/usr/bin/env python3
"""Why did GeCO's OOD score not separate LIBERO-Goal (ID) from LIBERO-Spatial (OOD)? Offline diagnostics, no simulator.

  envs/lerobot/.venv/bin/python experiments/lerobot/geco_diagnose.py --g0 RUN_FOLDER --g1 RUN_FOLDER [--frames 400]

Scores the same dataset frames (HuggingFaceVLA/libero; Goal episodes = the training set, Spatial = never seen) with
both trained models, with the same noise per frame:
  G1 (GeCO): runs the optimisation sampler for up to K_MAX steps with the paper's step sizes (App. A.3, extended at
     0.01) and NO early stop, recording ‖f‖ after every step, over the whole 50-step chunk and over the first 16
     actions (the paper's horizon). Also records ‖ε‖ (the starting noise) and ‖f(a*)‖, the field AT the expert chunk
     (GeCO's premise: expert actions are zeros of the field).
  G0 (baseline): the FM-loss score used in the sim evaluation (t = 1 and t = 0.5), on the same frames.
Writes <out>/geco_diagnose.json and prints AUROCs. Caveat: Goal frames are training frames for both models, so
absolute AUROCs are optimistic; the comparisons between scores on the same frames are what this is for.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("variants", HERE / "variants.py")
V = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V)
RENAME = {"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}
REAL, H16 = 7, 16


def auroc(id_s, ood_s) -> float:
    s = np.r_[id_s, ood_s]
    r = np.empty(len(s))
    r[np.argsort(s, kind="mergesort")] = np.arange(1, len(s) + 1)
    for v in np.unique(s):  # average ranks of ties
        m = s == v
        r[m] = r[m].mean()
    n1, n0 = len(ood_s), len(id_s)
    return float((r[len(id_s):].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def pick_frames(n: int, seed: int, spatial_desc: Path):
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    m = LeRobotDatasetMetadata("HuggingFaceVLA/libero")
    goal = set(json.loads((HERE / "assets/libero_goal_episodes.json").read_text()))
    spatial_tasks = set(json.loads(spatial_desc.read_text()).values())  # LIBERO-Spatial task strings (OOD suite)
    eps = {"goal": [], "spatial": []}
    for e in m.episodes:
        if e["episode_index"] in goal:
            eps["goal"].append(e)
        elif e["tasks"][0] in spatial_tasks:
            eps["spatial"].append(e)
    rng = np.random.default_rng(seed)
    out = {}
    for suite, es in eps.items():
        # frames spread over episodes, at uniformly random points within each (but with ≥ 50 future actions)
        idx = []
        for e in rng.choice(es, size=n, replace=True):
            lo, hi = e["dataset_from_index"], e["dataset_to_index"]
            idx.append(int(rng.integers(lo, max(lo + 1, hi - 50))))
        out[suite] = idx
    print({k: len(v) for k, v in eps.items()}, "episodes per suite", flush=True)
    return out, m.fps


def load(folder: Path):
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    ck = sorted((folder / "train/checkpoints").glob("[0-9]*/pretrained_model"))[-1]
    pol = SmolVLAPolicy.from_pretrained(str(ck)).to("cuda").eval()
    pre, _ = make_pre_post_processors(pol.config, pretrained_path=str(ck), preprocessor_overrides={
        "device_processor": {"device": "cuda"}, "rename_observations_processor": {"rename_map": RENAME}})
    return pol, pre


def inputs(pol, pre, raw):
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
    b = pre(dict(raw))
    images, img_masks = pol.prepare_images(b)
    return (images, img_masks, b[OBS_LANGUAGE_TOKENS], b[OBS_LANGUAGE_ATTENTION_MASK], pol.prepare_state(b),
            pol.prepare_action(b))


@torch.no_grad()
def score_geco(pol, args, noise, k_max: int, schedule: str = "a3", zero_pad: bool = False):
    S = V._vla()
    m = pol.model
    images, img_masks, lt, lm, state, a_star = args
    pp, pkv = V._prefix_cache(m, S, images, img_masks, lt, lm, state)
    tin = torch.zeros(noise.shape[0], device="cuda")
    eta = V.geco_step_sizes(k_max, schedule)

    def mask(x):
        if zero_pad:
            x = x.clone()
            x[:, :, REAL:] = 0
        return x
    noise = mask(noise)
    norm = lambda f: (f[:, :, :REAL].flatten(1).norm(dim=1), f[:, :H16, :REAL].flatten(1).norm(dim=1))
    x, full, h16 = noise.clone(), [], []
    for k in range(k_max + 1):
        f = m.denoise_step(pp, pkv, x, tin)
        r, r16 = norm(f)
        full.append(r.cpu()), h16.append(r16.cpu())
        if k < k_max:
            x = mask(x - eta[k] * f)
    at_expert, at_expert16 = norm(m.denoise_step(pp, pkv, a_star, tin))
    return {"resid": torch.stack(full, 1).numpy(), "resid16": torch.stack(h16, 1).numpy(),
            "noise_norm": noise[:, :, :REAL].flatten(1).norm(dim=1).cpu().numpy(),
            "at_expert": at_expert.cpu().numpy(), "at_expert16": at_expert16.cpu().numpy(),
            "dist_to_expert": (x - a_star)[:, :, :REAL].flatten(1).norm(dim=1).cpu().numpy()}


@torch.no_grad()
def sweep_geco(pol, args, noise, specs, k_max: int = 10, zero_pad: bool = False):
    """Step-size sweep: for each schedule spec, run k_max steps from the same noise and return the final residual
    norm (the OOD score) and the distance of the final chunk to the expert chunk (real dims)."""
    S = V._vla()
    m = pol.model
    images, img_masks, lt, lm, state, a_star = args
    pp, pkv = V._prefix_cache(m, S, images, img_masks, lt, lm, state)
    tin = torch.zeros(noise.shape[0], device="cuda")

    def mask(x):
        if zero_pad:
            x = x.clone()
            x[:, :, REAL:] = 0
        return x
    out = {}
    for spec in specs:
        eta, x = V.geco_step_sizes(k_max, spec), mask(noise)
        for k in range(k_max):
            x = mask(x - eta[k] * m.denoise_step(pp, pkv, x, tin))
        f = m.denoise_step(pp, pkv, x, tin)
        out[f"sweep|{spec}|resid"] = f[:, :, :REAL].flatten(1).norm(dim=1).cpu().numpy()
        out[f"sweep|{spec}|dist"] = (x - a_star)[:, :, :REAL].flatten(1).norm(dim=1).cpu().numpy()
    return out


@torch.no_grad()
def score_fm(pol, args, noise, eps2):
    S = V._vla()
    m = pol.model
    images, img_masks, lt, lm, state, _ = args
    B = noise.shape[0]
    pp, pkv = V._prefix_cache(m, S, images, img_masks, lt, lm, state)
    x, n = noise.clone(), m.config.num_steps
    dt, t = -1.0 / n, 1.0
    for _ in range(n):
        x = x + dt * m.denoise_step(pp, pkv, x, torch.full((B,), t, device="cuda"))
        t += dt
    out = {}
    for ts in (1.0, 0.5):
        xt = ts * eps2 + (1 - ts) * x
        v = m.denoise_step(pp, pkv, xt, torch.full((B,), ts, device="cuda"))
        out[f"fm_t{ts}"] = ((v - (eps2 - x))[:, :, :REAL] ** 2).flatten(1).sum(1).cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--g0", required=True)
    ap.add_argument("--g1", required=True)
    ap.add_argument("--frames", type=int, default=400, help="frames per suite")
    ap.add_argument("--k-max", type=int, default=100)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--schedule", default="a3", help="GeCO step sizes: a3 (App. A.3), e (App. E), geom:F:L:N, const:V")
    ap.add_argument("--sweep", default="", help="comma-separated schedules to compare at K = 10 (selection uses ID only)")
    ap.add_argument("--zero-pad", action="store_true", help="the GeCO model was trained with padded dims at 0 (G2)")
    ap.add_argument("--out", default=None, help="default: <g1>/geco_diagnose.json")
    a = ap.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    desc = next(p for p in (Path(f) / "eval_libero_spatial/task_descriptions.json" for f in (a.g1, a.g0))
                if p.exists())  # the LIBERO-Spatial task strings, from whichever run has been evaluated
    frames, fps = pick_frames(a.frames, a.seed, desc)
    ds = LeRobotDataset("HuggingFaceVLA/libero", delta_timestamps={"action": [i / fps for i in range(50)]})
    models = {"g0": load(Path(a.g0)), "g1": load(Path(a.g1))}
    res = {s: {} for s in frames}
    gen = torch.Generator(device="cuda")
    for suite, idx in frames.items():
        for i in range(0, len(idx), a.batch):
            items = [ds[j] for j in idx[i:i + a.batch]]
            raw = {k: (torch.stack([it[k] for it in items]) if torch.is_tensor(items[0][k]) else [it[k] for it in items])
                   for k in ("observation.images.image", "observation.images.image2", "observation.state", "action",
                             "action_is_pad", "task")}
            B = len(items)
            gen.manual_seed(a.seed * 100_003 + idx[i])  # same noise for both models on the same frames
            cfg = models["g1"][0].config
            noise = torch.randn((B, cfg.chunk_size, cfg.max_action_dim), generator=gen, device="cuda")
            eps2 = torch.randn((B, cfg.chunk_size, cfg.max_action_dim), generator=gen, device="cuda")
            sweep = sweep_geco(models["g1"][0], inputs(*models["g1"], raw), noise, a.sweep.split(","), 10,
                               a.zero_pad) if a.sweep else {}
            parts = {**sweep, **score_geco(models["g1"][0], inputs(*models["g1"], raw), noise, a.k_max, a.schedule, a.zero_pad),
                     **score_fm(models["g0"][0], inputs(*models["g0"], raw), noise, eps2)}
            for k, v in parts.items():
                res[suite].setdefault(k, []).append(v)
            print(f"{suite} {i + B}/{len(idx)}", flush=True)
        res[suite] = {k: np.concatenate(v) for k, v in res[suite].items()}
    I, O = res["goal"], res["spatial"]
    rows = {}
    for K in (1, 5, 10, 30, 100):
        if K > a.k_max:
            continue
        rows[f"geco ‖f‖ after K={K}"] = (I["resid"][:, K], O["resid"][:, K])
        rows[f"geco ‖f‖ first 16, K={K}"] = (I["resid16"][:, K], O["resid16"][:, K])
        rows[f"geco ‖f‖/‖ε‖, K={K}"] = (I["resid"][:, K] / I["noise_norm"], O["resid"][:, K] / O["noise_norm"])
    rows["geco ‖f(a*)‖ at expert chunk"] = (I["at_expert"], O["at_expert"])
    rows["geco ‖a_K - a*‖ (K=k_max)"] = (I["dist_to_expert"], O["dist_to_expert"])
    rows["geco ‖ε‖ (control: AUROC should be ~0.5)"] = (I["noise_norm"], O["noise_norm"])
    rows["baseline FM loss t=1"] = (I["fm_t1.0"], O["fm_t1.0"])
    rows["baseline FM loss t=0.5"] = (I["fm_t0.5"], O["fm_t0.5"])
    summary = {}
    print(f"\n{'score':42s} AUROC   ID median   OOD median")
    for name, (i_s, o_s) in rows.items():
        summary[name] = {"auroc": auroc(i_s, o_s), "id_median": float(np.median(i_s)), "ood_median": float(np.median(o_s))}
        print(f"{name:42s} {summary[name]['auroc']:.3f}  {summary[name]['id_median']:10.3f}  {summary[name]['ood_median']:10.3f}")
    sweep_rows = {}
    if a.sweep:
        print(f"\n{'step sizes (K = 10)':24s} ID dist to expert  ID resid  OOD AUROC   <- choose by the ID columns only")
        for spec in a.sweep.split(","):
            d_id, r_id, r_ood = I[f"sweep|{spec}|dist"], I[f"sweep|{spec}|resid"], O[f"sweep|{spec}|resid"]
            sweep_rows[spec] = {"id_dist_median": float(np.median(d_id)), "id_resid_median": float(np.median(r_id)),
                                "ood_auroc": auroc(r_id, r_ood)}
            print(f"{spec:24s} {np.median(d_id):17.2f} {np.median(r_id):9.2f} {sweep_rows[spec]['ood_auroc']:10.3f}")
        best = min(sweep_rows, key=lambda k: sweep_rows[k]["id_dist_median"])
        print(f"chosen by ID distance to the expert (no OOD data used): {best} -> OOD AUROC {sweep_rows[best]['ood_auroc']:.3f}")
        summary["sweep_chosen"] = {"schedule": best, **sweep_rows[best]}
    curve = {s: {"median": np.median(r["resid"], 0).tolist(), "p10": np.percentile(r["resid"], 10, 0).tolist(),
                 "p90": np.percentile(r["resid"], 90, 0).tolist()} for s, r in res.items()}
    print("\nmedian ‖f‖ by step K (ID / OOD):", *[f"K={k}: {curve['goal']['median'][k]:.2f}/{curve['spatial']['median'][k]:.2f}"
                                                  for k in (0, 1, 5, 10, 20, 30, 50, 100) if k <= a.k_max])
    out = Path(a.out) if a.out else Path(a.g1) / "geco_diagnose.json"
    out.write_text(json.dumps({"frames_per_suite": a.frames, "k_max": a.k_max, "seed": a.seed, "schedule": a.schedule,
                               "zero_pad": a.zero_pad, "summary": summary, "sweep": sweep_rows,
                               "resid_curve": curve, "raw": {s: {k: v.tolist() for k, v in r.items() if not k.startswith("sweep|")} for s, r in res.items()}}))
    print("wrote", out)


if __name__ == "__main__":
    main()
