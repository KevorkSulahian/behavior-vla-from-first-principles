#!/usr/bin/env python3
"""Compute and print the 4-part summary table for PI0.5 FM vs GeCO on LIBERO-Long:
  1. Success rate on libero_10 (clean & noisy) + libero_spatial (OOD)
  2. Cross-suite OOD AUROC (libero_10 vs libero_spatial, per-call and per-episode-mean)
  3. Within-task early-warning failure AUROC on libero_10 (clean & noisy) at fixed horizons @5, @8, @10, @15
  4. Online HITL @95% ok kept (3-call moving average): % failing episodes caught early & % wasted failure steps saved
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from behavior_course.metrics import geco as G

RUN_ORDER = ["pi05_FM_s1000", "pi05_GeCO_s1000", "pi05_FM_s2000", "pi05_GeCO_s2000"]


def load_eval_suite(suite_dir: Path) -> tuple[list[bool], list[np.ndarray], float, str]:
    ev_info = json.loads((suite_dir / "eval_info.json").read_text())
    successes = [bool(s) for t in ev_info["per_task"] for s in t["metrics"]["successes"]]
    pc_success = float(ev_info["overall"]["pc_success"])
    kind, eps = G.load_scores(suite_dir / "ood_scores.json")
    assert len(successes) == len(eps), (
        f"Episode count mismatch in {suite_dir}: eval_info has {len(successes)}, ood_scores has {len(eps)}"
    )
    return successes, eps, pc_success, kind


def fixed_horizon_auroc(successes: list[bool], eps: list[np.ndarray], H: int) -> float:
    """Zero-length-bias early-warning AUROC using mean score over calls [:H] per episode (fail = positive)."""
    ok_scores = [float(np.mean(e[:H])) for ok, e in zip(successes, eps) if ok and len(e) > 0]
    fail_scores = [float(np.mean(e[:H])) for ok, e in zip(successes, eps) if not ok and len(e) > 0]
    if not ok_scores or not fail_scores:
        return float("nan")
    return G.auroc(np.asarray(ok_scores), np.asarray(fail_scores))


def hitl_online_ma3(successes: list[bool], eps: list[np.ndarray], target_ok_kept: float = 0.95) -> dict:
    """Online HITL with causal 3-call moving average calibrated to keep >= target_ok_kept of succeeding episodes.

    An episode triggers at the first planning call j where MA_3(s)[j] > theta.
    - ok_kept: fraction of succeeding episodes that NEVER trigger (max_j MA_3 <= theta)
    - fail_caught: fraction of failing episodes that trigger BEFORE the final call (or at any call; we report caught)
    - wasted_steps_saved: on failing episodes, mean over all failing episodes of
      max(0, (len(e) - (j_trigger + 1)) / len(e)) (0.0 if never triggered).
    """
    ma_eps = [G.moving_average_over_calls(e, w=3) for e in eps]
    ok_ma = [m for ok, m in zip(successes, ma_eps) if ok and len(m) > 0]
    fail_ma = [m for ok, m in zip(successes, ma_eps) if not ok and len(m) > 0]
    if not ok_ma or not fail_ma:
        return {
            "threshold": float("nan"),
            "ok_kept": float("nan"),
            "fail_caught": float("nan"),
            "fail_caught_early": float("nan"),
            "wasted_steps_saved": float("nan"),
        }
    ok_max = np.array([float(m.max()) for m in ok_ma])
    # Choose smallest threshold among observed ok_max values achieving >= target_ok_kept (or closest >= target)
    sorted_ok = np.sort(ok_max)
    idx = int(np.ceil(target_ok_kept * len(sorted_ok))) - 1
    idx = min(max(idx, 0), len(sorted_ok) - 1)
    theta = float(sorted_ok[idx])
    ok_kept = float((ok_max <= theta).mean())

    caught_any, caught_early, saved_fracs = 0, 0, []
    for m in fail_ma:
        hits = np.flatnonzero(m > theta)
        if len(hits) == 0:
            saved_fracs.append(0.0)
        else:
            j = int(hits[0])
            caught_any += 1
            if j < len(m) - 1:
                caught_early += 1
            saved_fracs.append(max(0.0, (len(m) - (j + 1)) / len(m)))

    return {
        "threshold": theta,
        "ok_kept": ok_kept,
        "fail_caught": caught_any / len(fail_ma),
        "fail_caught_early": caught_early / len(fail_ma),
        "wasted_steps_saved": float(np.mean(saved_fracs)),
    }


def analyse_run(run_dir: Path) -> dict:
    run_meta = json.loads((run_dir / "run.json").read_text())
    clean_ok, clean_eps, clean_sr, kind = load_eval_suite(run_dir / "eval_libero_10")
    noisy_ok, noisy_eps, noisy_sr, _ = load_eval_suite(run_dir / "eval_libero_10_noisy")
    ood_ok, ood_eps, ood_sr, _ = load_eval_suite(run_dir / "eval_libero_spatial")

    # Cross-suite OOD (libero_10 clean vs libero_spatial)
    all_id_calls = np.concatenate(clean_eps)
    all_ood_calls = np.concatenate(ood_eps)
    id_ep_means = np.array([float(e.mean()) for e in clean_eps])
    ood_ep_means = np.array([float(e.mean()) for e in ood_eps])
    det = G.detection_table(clean_eps, ood_eps, J=20, n_boot=2000, seed=0)

    horizons = (5, 8, 10, 15)
    ew_clean = {f"@{h}": fixed_horizon_auroc(clean_ok, clean_eps, h) for h in horizons}
    ew_noisy = {f"@{h}": fixed_horizon_auroc(noisy_ok, noisy_eps, h) for h in horizons}

    hitl_clean = hitl_online_ma3(clean_ok, clean_eps, 0.95)
    hitl_noisy = hitl_online_ma3(noisy_ok, noisy_eps, 0.95)

    return {
        "run": run_dir.name,
        "mode": run_meta["mode"],
        "seed": run_meta["seed"],
        "kind": kind,
        "trainable_params": run_meta.get("trainable_params"),
        "wall_clock_sec": run_meta.get("wall_clock_sec"),
        "success": {
            "libero_10_clean": clean_sr,
            "libero_10_clean_n": f"{sum(clean_ok)}/{len(clean_ok)}",
            "libero_10_noisy": noisy_sr,
            "libero_10_noisy_n": f"{sum(noisy_ok)}/{len(noisy_ok)}",
            "libero_spatial_ood": ood_sr,
        },
        "ood_cross_suite": {
            "call_auroc_all": G.auroc(all_id_calls, all_ood_calls),
            "call_auroc_j20": det["auroc"],
            "call_auroc_j20_ci95": det["auroc_ci95"],
            "ep_mean_auroc": G.auroc(id_ep_means, ood_ep_means),
        },
        "within_task_early_warning": {"clean": ew_clean, "noisy": ew_noisy},
        "hitl_ma3_95ok": {"clean": hitl_clean, "noisy": hitl_noisy},
    }


def fmt(v: float, pct: bool = False) -> str:
    if np.isnan(v):
        return "n/a"
    return f"{100 * v:.1f}%" if pct else f"{v:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Directory containing pi05_{FM,GeCO}_s{1000,2000}")
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()

    root = Path(a.root).resolve()
    rows = []
    for name in RUN_ORDER:
        d = root / name
        if d.exists() and (d / "run.json").exists():
            rows.append(analyse_run(d))

    if a.json_out:
        Path(a.json_out).write_text(json.dumps(rows, indent=2))

    print("\n### 1. Task Success & Cross-Suite OOD Detection (libero_10 ID vs libero_spatial OOD)")
    print("| Run | Clean SR | Noisy SR | Spatial SR | OOD Call AUROC (all / J=20) | OOD Ep-Mean AUROC |")
    print("|---|---:|---:|---:|---:|---:|")
    for r in rows:
        s, o = r["success"], r["ood_cross_suite"]
        print(
            f"| {r['run']} | {s['libero_10_clean']:.1f}% ({s['libero_10_clean_n']}) | "
            f"{s['libero_10_noisy']:.1f}% ({s['libero_10_noisy_n']}) | {s['libero_spatial_ood']:.1f}% | "
            f"{fmt(o['call_auroc_all'])} / {fmt(o['call_auroc_j20'])} | {fmt(o['ep_mean_auroc'])} |"
        )

    print("\n### 2. Within-Task Early-Warning Failure AUROC (Fixed Horizons, Zero Length Bias)")
    print("| Run | Condition | @5 | @8 | @10 | @15 |")
    print("|---|---|---:|---:|---:|---:|")
    for r in rows:
        for cond in ("clean", "noisy"):
            ew = r["within_task_early_warning"][cond]
            print(f"| {r['run']} | {cond} | {fmt(ew['@5'])} | {fmt(ew['@8'])} | {fmt(ew['@10'])} | {fmt(ew['@15'])} |")

    print("\n### 3. Online HITL @95% OK Kept (3-Call Moving Average)")
    print("| Run | Condition | OK Kept | Fails Caught Early | Wasted Failure Steps Saved |")
    print("|---|---|---:|---:|---:|")
    for r in rows:
        for cond in ("clean", "noisy"):
            h = r["hitl_ma3_95ok"][cond]
            print(
                f"| {r['run']} | {cond} | {fmt(h['ok_kept'], True)} | "
                f"{fmt(h['fail_caught_early'], True)} | {fmt(h['wasted_steps_saved'], True)} |"
            )


if __name__ == "__main__":
    main()
