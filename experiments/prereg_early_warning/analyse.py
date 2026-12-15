#!/usr/bin/env python3
"""The pre-registered analysis (research/preregistration-early-warning.md), written before the test episodes existed.

Reads whatever result files are present and writes artifacts/prereg_early_warning/results.json; a part whose
inputs are missing is recorded as {"status": "pending"}. Chapter 38 reads that file.

    .venv/bin/python experiments/prereg_early_warning/analyse.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from behavior_course.metrics import early_warning as EW

ROOT = Path(__file__).resolve().parents[2]
PI = ROOT / "experiments/results/pi05_geco"
PI_RE = ROOT / "experiments/results/pi05_geco_retrain"  # amendment 1: the four models retrained by Lor
P2 = ROOT / "experiments/results/phase2"
MV = ROOT / "artifacts/geco_minivla"
OUT = ROOT / "artifacts/prereg_early_warning/results.json"
SEEDS = ("s1000", "s2000")
N_BOOT = 2000


def _strat(x, y, z):
    return EW.stratified_auroc(x, y, z)[0]


def auroc_block(scores, success, task_strata, seed_strata) -> dict:
    """Within-task (primary) and pooled failure AUROC with 95% bootstrap intervals (episodes resampled within seed)."""
    within, pairs = EW.stratified_auroc(scores, success, task_strata)
    pooled = _strat(scores, success, seed_strata)
    return {
        "within": within, "within_ci": EW.bootstrap_ci(_strat, (scores, success, task_strata), strata=seed_strata,
                                                      n_boot=N_BOOT),
        "pairs": pairs, "pooled": pooled,
        "pooled_ci": EW.bootstrap_ci(_strat, (scores, success, seed_strata), strata=seed_strata, n_boot=N_BOOT),
        "n": int(len(success)), "failures": int((~np.asarray(success, bool)).sum()),
    }


def verdict(block: dict) -> str:
    lo, hi = block["within_ci"]
    return "supported" if lo > 0.5 else "refuted" if hi < 0.6 else "inconclusive"


def timer(run: EW.Run) -> EW.Run:
    return EW.Run(run.success, run.task, [[[float(j)] for j in range(len(ep))] for ep in run.calls], "geco",
                  run.name, run.episode)


def prior_run(run: EW.Run, explo: EW.Run) -> EW.Run:
    p = EW.task_prior(explo.success, explo.task, run.task)
    return EW.Run(run.success, run.task, [[[v]] * max(1, len(ep)) for v, ep in zip(p, run.calls, strict=True)],
                  "geco", run.name, run.episode)


def alarm_block(run: EW.Run, explo: EW.Run, k) -> dict:
    """EW.alarm with the threshold set on the exploration episodes, plus steps saved split by whether the failure's
    task is solved at least once in the test episodes."""
    a = EW.alarm(run, k=k, calibrate=explo)
    a["n_ok"] = int(sum(1 for ep, ok in zip(run.calls, run.success, strict=True) if ok and ep))
    solved = {t for t in np.unique(run.task) if run.success[run.task == t].any()}
    parts = {"never_solved": [], "sometimes_solved": []}
    for ep, ok, t in zip(run.calls, run.success, run.task, strict=True):
        if ok or not ep:
            continue
        tr = EW.moving_average([EW.call_score(c, k) for c in ep], 3)
        h = np.flatnonzero(tr > a["threshold"])
        parts["sometimes_solved" if t in solved else "never_solved"].append(
            0.0 if not len(h) else (len(tr) - h[0] - 1) / len(tr))
    a.update({f"saved_{key}": (float(np.mean(v)) if v else float("nan")) for key, v in parts.items()})
    a.update({f"n_{key}": len(v) for key, v in parts.items()})
    return a


WEIGHTS = {"ok_kept": "n_ok", "fail_caught_early": "n_fail", "steps_saved": "n_fail",
           "saved_never_solved": "n_never_solved", "saved_sometimes_solved": "n_sometimes_solved"}


def pool_alarms(per: list[dict]) -> dict:
    """Amendment 2: rates pooled over episodes (each seed weighted by its count), counts summed, and the
    per-seed thresholds kept as they were applied (an average of two thresholds is not a threshold)."""
    out = {"thresholds": [p["threshold"] for p in per]}
    for key, w in WEIGHTS.items():
        num = sum(p[key] * p[w] for p in per if p[w] and not np.isnan(p[key]))
        den = sum(p[w] for p in per if p[w] and not np.isnan(p[key]))
        out[key] = num / den if den else float("nan")
    for w in set(WEIGHTS.values()):
        out[w] = int(sum(p[w] for p in per))
    out["per_seed"] = per
    return out


def alarm_set(runs: dict, explos: dict, seeds, m: str, k) -> dict:
    """The alarm for one score plus the timer and the task prior on the same episodes, calibrated the same way."""
    res = {}
    for lab, mk in ((None, None), ("timer", timer), ("prior", "prior")):
        per = []
        for s in seeds:
            r, e = runs[m, s], explos[m, s]
            if mk is timer:
                r, e = timer(r), timer(e)
            elif mk == "prior":
                r, e = prior_run(r, e), prior_run(e, e)
            per.append(alarm_block(r, e, k if mk is None else None))
        res[lab] = pool_alarms(per)
    return res


def determinism(full: EW.Run, explo: EW.Run, lo: int, hi: int) -> dict:
    """Do the overlapping episodes of the re-run reproduce the original evaluation?"""
    old = EW.split(full, lo, hi)
    same_outcome = float(np.mean(old.success == explo.success)) if len(old) == len(explo) else float("nan")
    first = [abs(EW.call_score(a[0], None) - EW.call_score(b[0], None)) < 1e-3 if a and b else False
             for a, b in zip(old.calls, explo.calls, strict=False)]
    return {"n": len(old), "same_outcome": same_outcome, "same_first_score": float(np.mean(first)) if first else None}


def pi05() -> dict:
    need = [PI_RE / f"pi05_{m}_{s}/eval_libero_10_n25/ood_scores.json" for m in ("FM", "GeCO") for s in SEEDS]
    if not all(p.exists() for p in need):
        return {"status": "pending", "missing": [str(p.relative_to(ROOT)) for p in need if not p.exists()]}
    out = {"status": "done", "retrain_vs_original": {}, "detectors": {}, "alarm": {}, "success": {}}
    test, explo = {}, {}
    for m in ("FM", "GeCO"):
        for s in SEEDS:
            full = EW.load_run(PI_RE / f"pi05_{m}_{s}/eval_libero_10_n25")
            explo[m, s] = EW.split(full, 0, 5)  # amendment 1: the retrained model's own first 5 episodes per task
            test[m, s] = EW.split(full, 5)
            orig = EW.load_run(PI / f"pi05_{m}_{s}/eval_libero_10")
            out["retrain_vs_original"][f"{m}_{s}"] = EW.paired_difference(orig.success, explo[m, s].success)

    def stacked(m, k, fn=None):
        sc, ok, st, sd = [], [], [], []
        for i, s in enumerate(SEEDS):
            r = test[m, s]
            v = fn(r, explo[m, s]) if fn else EW.episode_scores(r, k=k)
            sc += list(v); ok += list(r.success); st += list(r.task + 100 * i); sd += [i] * len(r)
        return np.array(sc), np.array(ok), np.array(st), np.array(sd)

    for name, m, k, fn in (("GeCO r_1", "GeCO", 1, None), ("GeCO r_K", "GeCO", None, None),
                           ("FM loss", "FM", None, None),
                           ("Task prior (exploration episodes)", "GeCO", None,
                            lambda r, e: EW.task_prior(e.success, e.task, r.task))):
        b = auroc_block(*stacked(m, k, fn))
        b["verdict"] = verdict(b)
        out["detectors"][name] = b

    sp = {}
    for m in ("FM", "GeCO"):
        for s in SEEDS:
            p = PI_RE / f"pi05_{m}_{s}/eval_libero_spatial_n10"
            if (p / "ood_scores.json").exists():
                sp[m, s] = EW.split(EW.load_run(p), 5)
    if len(sp) == 4:
        ood = {}
        for name, m, k in (("GeCO r_1", "GeCO", 1), ("GeCO r_K", "GeCO", None), ("FM loss", "FM", None)):
            x, y, z = [], [], []
            for i, s in enumerate(SEEDS):
                a, b = EW.episode_scores(test[m, s], k=k), EW.episode_scores(sp[m, s], k=k)
                x += list(a) + list(b); y += [True] * len(a) + [False] * len(b); z += [i] * (len(a) + len(b))
            x, y, z = map(np.array, (x, y, z))
            ood[name] = {"auroc": _strat(x, y, z), "ci": EW.bootstrap_ci(_strat, (x, y, z), strata=z, n_boot=N_BOOT)}
        out["ood_first10"] = ood
    else:
        out["ood_first10"] = {"status": "pending"}

    ge, fm_ = alarm_set(test, explo, SEEDS, "GeCO", 1), alarm_set(test, explo, SEEDS, "FM", None)
    out["alarm"] = {"GeCO r_1": ge[None], "GeCO r_K": alarm_set(test, explo, SEEDS, "GeCO", None)[None],
                    "Timer (GeCO episodes)": ge["timer"], "Task prior (GeCO episodes)": ge["prior"],
                    "FM loss": fm_[None], "Timer (FM episodes)": fm_["timer"], "Task prior (FM episodes)": fm_["prior"]}

    # EXPLORATORY (added after the test results, at an auditor's request; not pre-registered):
    # paired within-task difference r_1 - r_K on the same GeCO test episodes
    g1, gk = stacked("GeCO", 1), stacked("GeCO", None)

    def _paired(a, b, o, t):
        return _strat(a, o, t) - _strat(b, o, t)

    out["exploratory"] = {"r1_minus_rK_within": {
        "diff": _paired(g1[0], gk[0], g1[1], g1[2]),
        "ci": EW.bootstrap_ci(_paired, (g1[0], gk[0], g1[1], g1[2]), strata=g1[3], n_boot=N_BOOT)}}

    fm = np.concatenate([test["FM", s].success for s in SEEDS])
    ge = np.concatenate([test["GeCO", s].success for s in SEEDS])
    out["success"] = EW.paired_difference(fm, ge)
    out["success_by_seed"] = {s: EW.paired_difference(test["FM", s].success, test["GeCO", s].success) for s in SEEDS}
    return out


def smolvla() -> dict:
    g0, g2 = P2 / "G0_20261130T222645Z", P2 / "G2_20261201T214434Z"
    f0, f2 = g0 / "eval_libero_goal_n25", g2 / "eval_libero_goal_k10_e_n25"
    if not ((f0 / "ood_scores.json").exists() and (f2 / "ood_scores.json").exists()):
        return {"status": "pending"}
    e0, e2 = EW.load_run(g0 / "eval_libero_goal"), EW.load_run(g2 / "eval_libero_goal_k10_e")
    r0, r2 = EW.load_run(f0), EW.load_run(f2)
    t0, t2 = EW.split(r0, 10), EW.split(r2, 10)
    out = {"status": "done", "determinism": {"G0": determinism(r0, e0, 0, 10), "G2": determinism(r2, e2, 0, 10)},
           "detectors": {}, "alarm": {}}
    zeros = np.zeros(len(t2), int)
    for name, r, k in (("GeCO r_1 (G2)", t2, 1), ("GeCO r_K (G2)", t2, None), ("FM loss (G0)", t0, None)):
        b = auroc_block(EW.episode_scores(r, k=k), r.success, r.task, np.zeros(len(r), int))
        b["verdict"] = verdict(b)
        out["detectors"][name] = b
    T, X = {("G2", "s"): t2, ("G0", "s"): t0}, {("G2", "s"): e2, ("G0", "s"): e0}
    g2a, g0a = alarm_set(T, X, ("s",), "G2", 1), alarm_set(T, X, ("s",), "G0", None)
    out["alarm"] = {"GeCO r_1 (G2)": g2a[None], "GeCO r_K (G2)": alarm_set(T, X, ("s",), "G2", None)[None],
                    "Timer (G2 episodes)": g2a["timer"], "Task prior (G2 episodes)": g2a["prior"],
                    "FM loss (G0)": g0a[None], "Timer (G0 episodes)": g0a["timer"],
                    "Task prior (G0 episodes)": g0a["prior"]}
    pr = EW.task_prior(e2.success, e2.task, t2.task)
    out["detectors"]["Task prior (G2 exploration)"] = auroc_block(pr, t2.success, t2.task, zeros)
    out["success"] = EW.paired_difference(t0.success, t2.success)
    return out


def escalation() -> dict:
    files = {k: MV / f for k, f in (("calibration", "prereg_calib_s0.json"), ("threshold", "prereg_threshold.json"),
                                    ("baseline", "prereg_test_baseline_s0.json"),
                                    ("residual", "prereg_escalate_residual.json"),
                                    ("random", "prereg_escalate_random.json"))}
    out = {"status": "pending", "present": [k for k, p in files.items() if p.exists()]}
    if files["threshold"].exists():
        out["threshold"] = json.loads(files["threshold"].read_text())
    if not files["baseline"].exists():
        return out
    base = {(e["task"], e["episode"]): e for e in
            json.loads(files["baseline"].read_text())["modes"]["baseline"]["episodes"]}
    keys = sorted(base)
    b = np.array([base[k]["success"] for k in keys])
    run = EW.Run(b, np.array([k[0] for k in keys]), [[[x] for x in base[k]["residuals"]] for k in keys], "geco")
    sc = EW.episode_scores(run)
    blk = auroc_block(sc, b, run.task, np.zeros(len(b), int))
    blk["verdict"] = verdict(blk)
    out["baseline"] = {"success": int(b.sum()), "n": len(b), "within_task_failure_auroc": blk}
    arms = {}
    for arm in ("residual", "random"):
        if files[arm].exists():
            d = json.loads(files[arm].read_text())
            arms[arm] = {(e["task"], e["episode"]): e for e in d["episodes"]}
            out[arm] = {"success": int(sum(e["success"] for e in d["episodes"])), "n": len(d["episodes"]),
                        "escalated": d["escalated_episodes"], "fast_step_share": d["fast_step_share"],
                        "vs_baseline": EW.paired_difference(b, [arms[arm][k]["success"] for k in keys])}
    if len(arms) == 2:
        out["residual_vs_random"] = EW.paired_difference([arms["random"][k]["success"] for k in keys],
                                                         [arms["residual"][k]["success"] for k in keys])
        out["status"] = "done"
    return out


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if np.isnan(o) else round(float(o), 4)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def main() -> None:
    res = {"preregistration": "research/preregistration-early-warning.md",
           "pi05": pi05(), "smolvla": smolvla(), "escalation": escalation()}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(_clean(res), indent=1))
    print("wrote", OUT, {k: v.get("status") for k, v in res.items() if isinstance(v, dict)})


if __name__ == "__main__":
    main()
