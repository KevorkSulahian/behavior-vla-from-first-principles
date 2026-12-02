#!/usr/bin/env python3
"""Paired bootstrap over episode index: GeCO run minus baseline run, same initial states.

  PYTHONPATH=src python3 research/review-lor-seed2000/paired_bootstrap.py \
      --a experiments/results/phase2/G2_20261201T214434Z --a-sfx _k10_e \
      --b experiments/results/phase2/G0_20261130T222645Z --b-sfx ""

Both runs were evaluated with the same seed, task order and episodes per task, so episode i of run A and episode i
of run B start from the same LIBERO initial state. Each bootstrap replicate draws one set of ID episode indices and
one set of OOD episode indices (with replacement) and uses them for BOTH runs; inside each chosen episode, J = 20
planning calls are drawn at random (all calls if fewer, as in behavior_course.metrics.geco.sample_calls), redrawn per
replicate and independently per run (the two runs' calls are different trajectories). Statistics: AUROC, the
equal-weight-per-episode AUROC, and "OOD calls flagged at the threshold keeping 90% of ID calls" (operating point
chosen inside each replicate, as for the point estimate). Also reports the unpaired (independent) bootstrap of the
difference for comparison. (No permutation test: the two runs' scores are on different scales, so swapping episodes between runs is meaningless.)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from behavior_course.metrics import geco as G


def load(folder: Path, suite: str, sfx: str):
    e = folder / f"eval_libero_{suite}{sfx}"
    _, eps = G.load_scores(e / "ood_scores.json")
    tasks = [t["task_id"] for t in json.loads((e / "eval_info.json").read_text())["per_task"]
             for _ in t["metrics"]["successes"]]
    return eps, tasks


def stats(id_eps, ood_eps, rng, J=20):
    si = G.sample_calls(id_eps, J, int(rng.integers(1 << 30)))
    so = G.sample_calls(ood_eps, J, int(rng.integers(1 << 30)))
    neg, pos = np.concatenate(si), np.concatenate(so)
    (an, wn), (ap, wp) = G._equal_weight(id_eps), G._equal_weight(ood_eps)
    return np.array([G.auroc(neg, pos), G.auroc_weighted(an, ap, wn, wp), G.operating_point(neg, pos)["ood_flagged"]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--a-sfx", default="_k10_e")
    ap.add_argument("--b", required=True)
    ap.add_argument("--b-sfx", default="")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    A = {s: load(Path(a.a), s, a.a_sfx) for s in ("goal", "spatial")}
    B = {s: load(Path(a.b), s, a.b_sfx) for s in ("goal", "spatial")}
    for s in A:
        assert len(A[s][0]) == len(B[s][0]), f"{s}: episode counts differ"
        assert A[s][1] == B[s][1], f"{s}: task order differs, episodes are not paired"
    (ai, _), (ao, _), (bi, _), (bo, _) = A["goal"], A["spatial"], B["goal"], B["spatial"]
    nI, nO = len(ai), len(ao)
    rng = np.random.default_rng(a.seed)
    # point estimates: the J-subsample as geco.detection_table draws it (seed 0 / 1)
    pa = G.detection_table(ai, ao, n_boot=1)
    pb = G.detection_table(bi, bo, n_boot=1)
    point = {k: (pa[k], pb[k], pa[k] - pb[k]) for k in ("auroc", "auroc_equal_weight", "ood_flagged")}
    paired, unpaired = [], []
    for _ in range(a.n_boot):
        ii, oo = rng.integers(0, nI, nI), rng.integers(0, nO, nO)
        sa = stats([ai[i] for i in ii], [ao[i] for i in oo], rng)
        sb = stats([bi[i] for i in ii], [bo[i] for i in oo], rng)
        paired.append(sa - sb)
        ii2, oo2 = rng.integers(0, nI, nI), rng.integers(0, nO, nO)
        sb2 = stats([bi[i] for i in ii2], [bo[i] for i in oo2], rng)
        unpaired.append(sa - sb2)
    paired, unpaired = np.array(paired), np.array(unpaired)
    # also: J-subsample noise alone (no episode resampling), to show how much of the interval it is
    jonly = np.array([stats(ai, ao, rng) - stats(bi, bo, rng) for _ in range(500)])
    names = ["auroc", "auroc_equal_weight", "ood_flagged"]
    out = {"a": f"{Path(a.a).name}{a.a_sfx}", "b": f"{Path(a.b).name}{a.b_sfx or '_k10'}", "n_boot": a.n_boot,
           "n_id_episodes": nI, "n_ood_episodes": nO, "stats": {}}
    print(f"A = {out['a']}   B = {out['b']}   ({nI} ID / {nO} OOD paired episodes, {a.n_boot} replicates, J = 20)")
    print(f"{'statistic':20s} {'A':>7s} {'B':>7s} {'A-B':>7s}  {'paired 95% CI':>18s}  {'P(A-B<=0)':>9s}  "
          f"{'unpaired 95% CI':>18s}  {'J-only sd':>9s}")
    for k, n in enumerate(names):
        lo, hi = np.percentile(paired[:, k], [2.5, 97.5])
        ulo, uhi = np.percentile(unpaired[:, k], [2.5, 97.5])
        p_le0 = float((paired[:, k] <= 0).mean())
        a_, b_, d_ = point[n]
        out["stats"][n] = {"a": a_, "b": b_, "diff": d_, "paired_ci95": [lo, hi], "paired_p_le0": p_le0,
                           "unpaired_ci95": [ulo, uhi], "j_only_sd": float(jonly[:, k].std())}
        print(f"{n:20s} {a_:7.3f} {b_:7.3f} {d_:+7.3f}  [{lo:+.3f}, {hi:+.3f}]  {p_le0:9.3f}  "
              f"[{ulo:+.3f}, {uhi:+.3f}]  {jonly[:, k].std():9.3f}")
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
