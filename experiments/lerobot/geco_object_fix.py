#!/usr/bin/env python3
"""Why does GeCO (run G3) fail on LIBERO-Object, and do inference-only fixes help? Offline, on demonstration frames.

  envs/lerobot/.venv/bin/python experiments/lerobot/geco_object_fix.py --geco RUN_FOLDER --ref RUN_FOLDER [--frames 320]

G3 (GeCO, padded dims at 0, App. E step sizes) reaches LIBERO-Object items far less often than A3 (standard SmolVLA)
and often moves to the basket with an empty gripper. Hypothesis: mode averaging. The ten Object tasks share their
ending (the basket) but not their beginning (which item, where), and GeCO's optimisation may settle on the shared,
averaged plan. This script scores planned chunks at the START of Object demonstrations (the first quarter of each
episode, where the item has to be chosen) against the expert's chunk:

  dist10        distance to the expert over the first 10 actions (the ones executed), normalised action space
  cos_xyz       cosine between the planned and the expert's net hand displacement over those 10 actions
  task_r2       share of the variance of the planned displacement explained by the task (expert: its own value);
                low = the plan barely depends on which item was asked for (averaging)

for A3 and for several GeCO samplers: the deployed one, best of N starts (lowest final residual, GeCO's own
score), and smaller step sizes. All choices are made on these demonstration frames, never on test episodes.
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("geco_diagnose", HERE / "geco_diagnose.py")
D = importlib.util.module_from_spec(spec)
spec.loader.exec_module(D)
V, REAL = D.V, D.REAL


def pick_object_frames(n: int, seed: int, desc_file: Path, start_frac: float = 0.25):
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    m = LeRobotDatasetMetadata("HuggingFaceVLA/libero")
    tasks = json.loads(desc_file.read_text())  # libero_object_<i> -> text
    text2id = {t: int(k.rsplit("_", 1)[1]) for k, t in tasks.items()}
    eps = [e for e in m.episodes if e["tasks"][0] in text2id]
    rng = np.random.default_rng(seed)
    idx, tid = [], []
    for e in rng.choice(eps, size=n, replace=True):
        lo, hi = e["dataset_from_index"], e["dataset_to_index"]
        top = lo + max(1, int((hi - lo) * start_frac))
        idx.append(int(rng.integers(lo, min(top, max(lo + 1, hi - 50)))))
        tid.append(text2id[e["tasks"][0]])
    print(len(eps), "Object episodes;", n, "frames from the first", f"{start_frac:.0%}", "of each", flush=True)
    return idx, np.array(tid), m.fps


@torch.no_grad()
def geco_plan(m, S, args, noise, schedule: str, k_max: int, starts: int = 1):
    """GeCO optimisation with padded dims at 0; with starts > 1, keep the start with the lowest final residual."""
    images, img_masks, lt, lm, state, _ = args
    pp, pkv = V._prefix_cache(m, S, images, img_masks, lt, lm, state)
    tin = torch.zeros(noise.shape[0], device="cuda")
    eta = V.geco_step_sizes(k_max, schedule)
    best_x, best_r = None, None
    for s in range(starts):
        g = torch.Generator(device="cuda").manual_seed(1000 + s)
        x = noise.clone() if s == 0 else torch.randn(noise.shape, generator=g, device="cuda")
        x[:, :, REAL:] = 0
        for k in range(k_max):
            x = x - eta[k] * m.denoise_step(pp, pkv, x, tin)
            x[:, :, REAL:] = 0
        r = m.denoise_step(pp, pkv, x, tin)[:, :, :REAL].flatten(1).norm(dim=1)
        if best_x is None:
            best_x, best_r = x, r
        else:
            better = r < best_r
            best_x[better], best_r[better] = x[better], r[better]
    return best_x


@torch.no_grad()
def fm_plan(pol, args, noise):
    images, img_masks, lt, lm, state, _ = args
    return pol.model.sample_actions(images, img_masks, lt, lm, state, noise=noise)


def task_r2(disp, tid):
    """Share of the variance of the displacement vectors explained by the task (between-task / total)."""
    tot = ((disp - disp.mean(0)) ** 2).sum()
    between = sum((tid == t).sum() * ((disp[tid == t].mean(0) - disp.mean(0)) ** 2).sum() for t in np.unique(tid))
    return float(between / tot) if tot > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geco", required=True, help="GeCO run folder trained with padded dims at 0 (G3)")
    ap.add_argument("--ref", required=True, help="standard SmolVLA run folder on the same data (A3)")
    ap.add_argument("--frames", type=int, default=320)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--start-frac", type=float, default=0.25, help="frames from the first fraction of each episode")
    a = ap.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    S = V._vla()
    desc = Path(a.geco) / "eval_libero_object/task_descriptions.json"
    idx, tid, fps = pick_object_frames(a.frames, a.seed, desc, a.start_frac)
    ds = LeRobotDataset("HuggingFaceVLA/libero", delta_timestamps={"action": [i / fps for i in range(50)]})
    geco, ref = D.load(Path(a.geco)), D.load(Path(a.ref))
    methods = {"A3 (standard flow matching)": None,
               "G3 deployed: App. E, 10 steps": ("e", 10, 1),
               "G3 best of 8 starts (lowest residual)": ("e", 10, 8),
               "G3 steps 0.15 -> 0.02, 10 steps": ("geom:0.15:0.02:10", 10, 1),
               "G3 steps 0.10 -> 0.02, 10 steps": ("geom:0.1:0.02:10", 10, 1),
               "G3 constant 0.10, 20 steps": ("const:0.1", 20, 1)}
    plans = {k: [] for k in methods}
    expert = []
    for i in range(0, len(idx), a.batch):
        items = [ds[j] for j in idx[i:i + a.batch]]
        raw = {k: (torch.stack([it[k] for it in items]) if torch.is_tensor(items[0][k]) else [it[k] for it in items])
               for k in ("observation.images.image", "observation.images.image2", "observation.state", "action",
                         "action_is_pad", "task")}
        cfg = geco[0].config
        g = torch.Generator(device="cuda").manual_seed(a.seed * 100_003 + idx[i])
        noise = torch.randn((len(items), cfg.chunk_size, cfg.max_action_dim), generator=g, device="cuda")
        ga, ra = D.inputs(*geco, raw), D.inputs(*ref, raw)
        expert.append(ga[5][:, :, :REAL].cpu().numpy())
        for name, spec_ in methods.items():
            x = fm_plan(ref[0], ra, noise) if spec_ is None else geco_plan(geco[0].model, S, ga, noise, *spec_)
            plans[name].append(x[:, :, :REAL].float().cpu().numpy())
        print(f"{i + len(items)}/{len(idx)}", flush=True)
    E = np.concatenate(expert)
    disp_e = E[:, :10, :3].sum(1)
    rows = {}
    grip_e = E[:, :10, 6] > 0  # gripper command sign over the executed actions (normalised space)
    print(f"\n{'sampler':40s} dist10   cos_xyz  task_r2  grip_agree  grip_dist   (expert task_r2 {task_r2(disp_e, tid):.2f})")
    for name in methods:
        X = np.concatenate(plans[name])
        d = np.linalg.norm((X[:, :10] - E[:, :10]).reshape(len(X), -1), axis=1)
        disp = X[:, :10, :3].sum(1)
        cos = (disp * disp_e).sum(1) / (np.linalg.norm(disp, axis=1) * np.linalg.norm(disp_e, axis=1) + 1e-9)
        ga = float(((X[:, :10, 6] > 0) == grip_e).mean())
        gd = float(np.median(np.abs(X[:, :10, 6] - E[:, :10, 6]).mean(1)))
        rows[name] = {"dist10_median": float(np.median(d)), "cos_xyz_median": float(np.median(cos)),
                      "task_r2": task_r2(disp, tid), "grip_agree": ga, "grip_dist_median": gd}
        print(f"{name:40s} {np.median(d):6.2f}   {np.median(cos):6.2f}   {rows[name]['task_r2']:6.2f}   "
              f"{ga:8.3f}   {gd:8.3f}")
    out = Path(a.out) if a.out else Path(a.geco) / "object_fix_offline.json"
    out.write_text(json.dumps({"frames": a.frames, "seed": a.seed, "start_frac": a.start_frac, "expert_task_r2": task_r2(disp_e, tid),
                               "methods": rows}, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
