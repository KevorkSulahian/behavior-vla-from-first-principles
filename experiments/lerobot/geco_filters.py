"""Table 5's filter rows, recomputed from the saved closed-loop scores (CPU only, no new rollouts).

The paper's Table 5 has three rows: Baseline (Moving Avg), Ours (Moving Avg), Ours (Leaky Bucket). Its AUROC is
computed on the raw score of each planning call (App. D: "We use the final-step norm as the raw anomaly score"), which
is what geco_report.py already reports. The filters change the operating point (TNR/TPR) and Time Saved. App. D's
absolute filter thresholds do not transfer to SmolVLA's residual scale (they stop every episode, see
geco_report_all.json), so here each filter's scale is calibrated with the paper's own rule, ≈ 90% of ID calls kept
(behavior_course.metrics.geco, "Calibrated online filters", says exactly how).

Rows, for each training seed (1000: our runs; 2000: the independent re-run):
  GeCO, raw final residual     G2, App. E step sizes, K_max 10
  GeCO, moving average         window 5 over the residuals r_1..r_K inside each call
  GeCO, leaky bucket           λ = 0, B/τ = 0.7/0.5, common scale calibrated
  Baseline, raw FM loss        G0, t = 1, one noise draw per call
  Baseline, moving average     (ours) window 5 over the calls of an episode: the paper does not define it
  GeCO, MA over calls          (ours) the same cross-call average applied to GeCO's raw score, so the two compare

95% intervals: bootstrap over episodes (the same resampled episode indices for G2 and G0, which start from the same
LIBERO initial states), J-call subsample redrawn and the threshold re-calibrated in every resample.

  python3 experiments/lerobot/geco_filters.py   ->   experiments/results/phase2/geco_filters.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from behavior_course.metrics import geco as G  # noqa: E402

P2 = ROOT / "experiments/results/phase2"
SEEDS = {
    "1000": {"geco": P2 / "G2_20261201T214434Z", "geco_eval": "_k10_e", "base": P2 / "G0_20261130T222645Z"},
    "2000": {"geco": P2 / "G2_s2000_20261202T122643Z", "geco_eval": "_k10_e", "base": P2 / "G0_s2000_20261202T122643Z"},
}
# seed 1000 retrained with Goal-only normalisation statistics (G2n is evaluated with App. E step sizes directly); shown
# beside the two seeds, not pooled with them
NORM = {"geco": P2 / "G2n_20261204T002253Z", "geco_eval": "", "base": P2 / "G0n_20261204T041622Z"}
if (NORM["base"] / "eval_libero_spatial" / "ood_scores.json").exists():
    SEEDS["1000, Goal-only statistics"] = NORM
POOLED = ("1000", "2000")
PAPER = {"Baseline (Moving Avg)": {"auroc": 0.53, "tnr": 14.4, "tpr": 27.8, "time_saved": 10.3},
         "Ours (Moving Avg)": {"auroc": 0.93, "tnr": 82.4, "tpr": 89.7, "time_saved": 42.4},
         "Ours (Leaky Bucket)": {"auroc": 0.93, "tnr": 84.0, "tpr": 90.0, "time_saved": 44.3}}
N_BOOT = 1000
ROWS = ["GeCO, raw final residual", "GeCO, moving average", "GeCO, leaky bucket", "Baseline, raw FM loss",
        "Baseline, moving average over calls (ours)", "GeCO, moving average over calls (ours, for symmetry)"]
METRICS = ["auroc", "tnr_ood_flagged", "tpr_id_kept", "time_saved", "id_episodes_wrongly_stopped"]


def per_call_scalars(seed: dict) -> dict[str, tuple[list[np.ndarray], list[np.ndarray]]]:
    out = {}
    g, sfx, b = seed["geco"], seed["geco_eval"], seed["base"]
    _, gi = G.load_scores(g / f"eval_libero_goal{sfx}" / "ood_scores.json")
    _, go = G.load_scores(g / f"eval_libero_spatial{sfx}" / "ood_scores.json")
    si = G.load_step_norms(g / f"eval_libero_goal{sfx}" / "ood_scores.json")
    so = G.load_step_norms(g / f"eval_libero_spatial{sfx}" / "ood_scores.json")
    out[ROWS[0]] = gi, go
    # r_1..r_K: drop r_0, the norm at the initial noise
    out[ROWS[1]] = ([np.array([G.ma_stat(r[1:]) for r in e]) for e in si], [np.array([G.ma_stat(r[1:]) for r in e]) for e in so])
    out[ROWS[2]] = ([np.array([G.lb_stat(r[1:]) for r in e]) for e in si], [np.array([G.lb_stat(r[1:]) for r in e]) for e in so])
    _, bi = G.load_scores(b / "eval_libero_goal" / "ood_scores.json")
    _, bo = G.load_scores(b / "eval_libero_spatial" / "ood_scores.json")
    out[ROWS[3]] = bi, bo
    out[ROWS[4]] = [G.moving_average_over_calls(e) for e in bi], [G.moving_average_over_calls(e) for e in bo]
    out[ROWS[5]] = [G.moving_average_over_calls(e) for e in gi], [G.moving_average_over_calls(e) for e in go]
    for name, (i, o) in out.items():
        assert len(i) == 100 and len(o) == 100, (name, len(i), len(o))
    return out


def ci(xs):
    return [float(np.percentile(xs, 2.5)), float(np.percentile(xs, 97.5))]


def main():
    report = {"paper_table5": PAPER, "n_boot": N_BOOT, "seeds": {}, "pooled_differences": {}}
    rng = np.random.default_rng(5)
    boot_diffs = {}  # (seed, metric, contrast) -> list
    for seed, cfg in SEEDS.items():
        data = per_call_scalars(cfg)
        point = {name: G.filter_table(i, o) for name, (i, o) in data.items()}
        boots = {name: {m: [] for m in METRICS} for name in data}
        idx = [(rng.integers(0, 100, 100), rng.integers(0, 100, 100), int(rng.integers(1 << 30))) for _ in range(N_BOOT)]
        for bi_, bo_, s in idx:
            for name, (i, o) in data.items():
                t = G.filter_table([i[k] for k in bi_], [o[k] for k in bo_], seed=s)
                for m in METRICS:
                    boots[name][m].append(t[m])
        for name in data:
            point[name]["ci95"] = {m: ci(boots[name][m]) for m in METRICS}
        contrasts = {"leaky bucket - baseline moving average": (ROWS[2], ROWS[4]),
                     "moving average - baseline moving average": (ROWS[1], ROWS[4]),
                     "raw GeCO - raw baseline": (ROWS[0], ROWS[3]),
                     "GeCO MA over calls - baseline MA over calls": (ROWS[5], ROWS[4])}
        diffs = {}
        for cname, (a, b) in contrasts.items():
            diffs[cname] = {}
            for m in METRICS:
                d = np.array(boots[a][m]) - np.array(boots[b][m])
                boot_diffs[(seed, cname, m)] = d
                diffs[cname][m] = {"point": point[a][m] - point[b][m], "ci95": ci(d)}
        report["seeds"][seed] = {"runs": {k: str(v.relative_to(ROOT)) for k, v in cfg.items() if isinstance(v, Path)},
                                 "rows": point, "paired_differences": diffs}
        print(f"\n== seed {seed}")
        for name, r in point.items():
            c = r["ci95"]
            print(f"  {name:44} AUROC {r['auroc']:.3f}  OOD flagged {100 * r['tnr_ood_flagged']:5.1f}% "
                  f"[{100 * c['tnr_ood_flagged'][0]:.1f}, {100 * c['tnr_ood_flagged'][1]:.1f}]  ID kept "
                  f"{100 * r['tpr_id_kept']:.1f}%  Time Saved {100 * r['time_saved']:5.1f}% "
                  f"[{100 * c['time_saved'][0]:.1f}, {100 * c['time_saved'][1]:.1f}]  ID eps wrongly stopped "
                  f"{100 * r['id_episodes_wrongly_stopped']:.0f}%")
    # pooled over the two seeds: the mean of the two seeds' paired differences (episode noise given these four models)
    for cname in ["leaky bucket - baseline moving average", "moving average - baseline moving average",
                  "raw GeCO - raw baseline", "GeCO MA over calls - baseline MA over calls"]:
        report["pooled_differences"][cname] = {}
        for m in METRICS:
            d = (boot_diffs[("1000", cname, m)] + boot_diffs[("2000", cname, m)]) / 2
            pt = np.mean([report["seeds"][s]["paired_differences"][cname][m]["point"] for s in POOLED])
            report["pooled_differences"][cname][m] = {"point": float(pt), "ci95": ci(d)}
    print("\n== mean of the two seeds' paired differences")
    for cname, ms in report["pooled_differences"].items():
        print(f"  {cname:42} " + "  ".join(f"{m} {v['point']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]"
                                            for m, v in ms.items() if m in ("auroc", "tnr_ood_flagged", "time_saved")))
    (P2 / "geco_filters.json").write_text(json.dumps(report, indent=1))
    print("\nwrote", P2 / "geco_filters.json")


if __name__ == "__main__":
    main()
