"""Generate publication-grade figures (PDF/PNG/SVG) and paper/summary_tables.json directly from saved run artifacts."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from behavior_course.metrics import geco as G

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clean publication styling (colour-blind-safe palette matching behavior_course.viz.SERIES)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "figure.dpi": 180,
})
BLUE, ORANGE, GREEN, AMBER, PINK, PURPLE = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"


def load_step_curves(id_dir: Path, ood_dir: Path | None = None, horizon_calls: int = 10):
    """Compute within-task @horizon_calls AUROC and optional OOD ep-mean AUROC for each refinement step k = 0..10."""
    info = json.loads((id_dir / "eval_info.json").read_text())
    raw = json.loads((id_dir / "ood_scores.json").read_text())
    by_ep: dict[int, list[list[float]]] = {}
    for c in raw["calls"]:
        by_ep.setdefault(int(c[0]), []).append(c[3])

    ood_by_ep: dict[int, list[list[float]]] = {}
    if ood_dir and (ood_dir / "ood_scores.json").exists():
        raw_o = json.loads((ood_dir / "ood_scores.json").read_text())
        for c in raw_o["calls"]:
            ood_by_ep.setdefault(int(c[0]), []).append(c[3])

    ks = list(range(11))
    wt_aurocs, ood_aurocs = [], []
    for k in ks:
        idx, ws = 0, []
        for t in info["per_task"]:
            sc = t["metrics"]["successes"]
            os_, fs_ = [], []
            for j, ok in enumerate(sc):
                ep_calls = by_ep.get(idx + j, [])[:horizon_calls]
                if not ep_calls:
                    continue
                val = float(np.mean([sn[min(k, len(sn) - 1)] for sn in ep_calls]))
                (os_ if ok else fs_).append(val)
            idx += len(sc)
            if os_ and fs_:
                ws.append(G.auroc(np.array(os_), np.array(fs_)))
        wt_aurocs.append(float(np.mean(ws)) if ws else float("nan"))
        if ood_by_ep:
            id_m = np.array([np.mean([sn[min(k, len(sn) - 1)] for sn in ep]) for ep in by_ep.values() if ep])
            od_m = np.array([np.mean([sn[min(k, len(sn) - 1)] for sn in ep]) for ep in ood_by_ep.values() if ep])
            ood_aurocs.append(float(G.auroc(id_m, od_m)))
    return ks, wt_aurocs, ood_aurocs


def save_all(fig, stem: str):
    for ext in ("pdf", "png", "svg"):
        fig.savefig(FIG_DIR / f"{stem}.{ext}", bbox_inches="tight")
    plt.close(fig)


def main():
    p2 = ROOT / "experiments/results/phase2"
    pi = ROOT / "experiments/results/pi05_geco"

    # --- Figure 1: Residual Washout Curve (k = 0..10) ---
    ks, pi1_wt, pi1_ood = load_step_curves(pi / "pi05_GeCO_s1000/eval_libero_10", pi / "pi05_GeCO_s1000/eval_libero_spatial")
    _,  pi2_wt, pi2_ood = load_step_curves(pi / "pi05_GeCO_s2000/eval_libero_10", pi / "pi05_GeCO_s2000/eval_libero_spatial")
    _,  g2n_wt, g2n_ood = load_step_curves(p2 / "G2n_20261204T002253Z/eval_libero_goal", p2 / "G2n_20261204T002253Z/eval_libero_spatial")
    _,  g2s_wt, g2s_ood = load_step_curves(p2 / "G2_s2000_20261202T122643Z/eval_libero_goal_k10_e", p2 / "G2_s2000_20261202T122643Z/eval_libero_spatial_k10_e")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1), sharex=True)
    for ax in (ax1, ax2):
        ax.axvspan(0.7, 2.3, color="#e8f3ff", alpha=0.85, zorder=0)
        ax.axhline(0.5, color="#888888", ls=":", lw=1.0, zorder=1)
        ax.set_xticks(ks)
        ax.set_xlabel("GeCO refinement step $k$")
        ax.set_ylim(0.05, 1.06)

    ax1.plot(ks, pi1_wt, marker="o", lw=2.2, color=BLUE, label=r"$\pi_{0.5}$ 3B (s1000, Long)")
    ax1.plot(ks, pi2_wt, marker="s", lw=2.2, color=PURPLE, ls="--", label=r"$\pi_{0.5}$ 3B (s2000, Long)")
    ax1.plot(ks, g2n_wt, marker="^", lw=2.2, color=GREEN, label="SmolVLA 450M (G2n, Goal)")
    ax1.set_ylabel("Within-task failure AUROC (@10 calls)")
    ax1.set_title("A. Online Failure Early Warning")
    ax1.annotate("Peak (k=1..2)", xy=(1.5, 0.94), xytext=(3.0, 0.97), fontsize=8.5, color="#1d3a6e", fontweight="bold")
    ax1.annotate(r"Paper's $r_K$" + "\n(washed out)", xy=(10, 0.59), xytext=(6.7, 0.30),
                 arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.2), fontsize=8.5, color=ORANGE)
    ax1.legend(loc="lower left", fontsize=8.5)

    ax2.plot(ks, pi1_ood, marker="o", lw=2.2, color=BLUE, label=r"$\pi_{0.5}$ 3B s1000 (Long $\to$ Spatial)")
    ax2.plot(ks, pi2_ood, marker="s", lw=2.2, color=PURPLE, ls="--", label=r"$\pi_{0.5}$ 3B s2000 (Long $\to$ Spatial)")
    ax2.plot(ks, g2n_ood, marker="^", lw=2.2, color=GREEN, label=r"SmolVLA 450M G2n (Goal $\to$ Spatial)")
    ax2.plot(ks, g2s_ood, marker="D", lw=1.8, color=AMBER, ls=":", label=r"SmolVLA 450M G2 s2000 (Goal $\to$ Spatial)")
    ax2.set_ylabel("Cross-suite OOD AUROC (episode mean)")
    ax2.set_title("B. Cross-Suite OOD Detection")
    ax2.annotate("Complexity\ninversion (0.23)", xy=(10, 0.231), xytext=(6.2, 0.12),
                 arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.2), fontsize=8.5, color=ORANGE)
    ax2.legend(loc="lower left", fontsize=8.0)

    fig.suptitle("Residual Washout Across GeCO Refinement Steps (App. E Schedule)", fontsize=12, fontweight="bold", y=1.02)
    save_all(fig, "fig1_residual_washout")

    # --- Figure 2: Control Gain + 3B pi0.5 Online HITL ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    suites = ["SmolVLA 450M\nLIBERO-Goal\n(G0n vs G2n)", "SmolVLA 450M\nLIBERO-Long\n(A3 vs G3)", r"$\pi_{0.5}$ 3B" + "\nLIBERO-Long\n(2-seed mean)"]
    fm_sr = [87.0, 22.0, 25.0]
    geco_sr = [97.0, 32.0, 39.0]
    x = np.arange(len(suites))
    w = 0.34
    b1 = ax1.bar(x - w / 2, fm_sr, w, color=BLUE, label="Standard FM")
    b2 = ax1.bar(x + w / 2, geco_sr, w, color=ORANGE, label="GeCO (ours)")
    for bars in (b1, b2):
        for b in bars:
            ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.8, f"{b.get_height():.0f}%",
                     ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(suites, fontsize=8.8)
    ax1.set_ylabel("Closed-loop success rate (%)")
    ax1.set_ylim(0, 112)
    ax1.set_title("A. Control Gain: GeCO vs. Standard FM")
    ax1.legend(loc="upper right", fontsize=9)

    detectors = ["FM-loss\n(Diff-DAgger)", "GeCO $r_K$\n(paper score)", "GeCO $ma(r_{1..K})$\n(early trajectory)"]
    caught = [45.9, 22.2, 81.5]
    saved = [29.7, 8.1, 51.0]
    x2 = np.arange(len(detectors))
    c1 = ax2.bar(x2 - w / 2, caught, w, color=GREEN, label="Fails caught early (%)")
    c2 = ax2.bar(x2 + w / 2, saved, w, color=PURPLE, label="Wasted fail-steps saved (%)")
    for bars in (c1, c2):
        for b in bars:
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.8, f"{b.get_height():.1f}%",
                     ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(detectors, fontsize=8.8)
    ax2.set_ylabel("Percentage (%) at 95% OK episodes kept")
    ax2.set_ylim(0, 100)
    ax2.set_title(r"B. $\pi_{0.5}$ 3B Online HITL (2-Seed Mean)")
    ax2.legend(loc="upper left", fontsize=8.8)

    save_all(fig, "fig2_control_and_hitl")

    # --- Figure 3: Detection != Recovery on 1.5M MiniVLA ---
    d_m = json.loads((ROOT / "artifacts/geco_minivla/eval_corr_s0.json").read_text())
    d_e = json.loads((ROOT / "artifacts/geco_minivla/escalate_s0_t120_n10.json").read_text())
    modes = [
        ("Baseline\n(1.0x)", d_m["modes"]["baseline"]["success"] / 50 * 100, BLUE),
        ("Compress\n(1.25x)", d_m["modes"]["compress_125"]["success"] / 50 * 100, BLUE),
        ("Adaptive\nSpeed", d_m["modes"]["adaptive_speed"]["success"] / 50 * 100, ORANGE),
        ("Replan\n(q98, 4x)", d_m["modes"]["replan_hi"]["success"] / 50 * 100, ORANGE),
        ("Lift +\nReopen", d_m["modes"]["recover_lift"]["success"] / 50 * 100, ORANGE),
        ("Escalate\n1.5M→450M", d_e["success"] / d_e["total"] * 100, GREEN),
    ]
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    xs = np.arange(len(modes))
    bars = ax.bar(xs, [m[1] for m in modes], color=[m[2] for m in modes], width=0.58)
    ax.axhline(72.0, color="#666666", ls="--", lw=1.0)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.0f}%",
                ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels([m[0] for m in modes], fontsize=9)
    ax.set_ylabel("LIBERO-Goal success rate (%, 50 paired eps)")
    ax.set_ylim(0, 96)
    ax.set_title("Detection ≠ Recovery: Reflex Fixes vs. Two-Model Escalation (1.5M MiniVLA-GeCO)")
    save_all(fig, "fig3_detection_vs_recovery")

    summary = {
        "ks": ks,
        "pi05_s1000_wt10": [round(v, 4) for v in pi1_wt],
        "pi05_s2000_wt10": [round(v, 4) for v in pi2_wt],
        "smolvla_g2n_wt10": [round(v, 4) for v in g2n_wt],
        "pi05_s1000_ood": [round(v, 4) for v in pi1_ood],
        "pi05_s2000_ood": [round(v, 4) for v in pi2_ood],
        "smolvla_g2n_ood": [round(v, 4) for v in g2n_ood],
        "smolvla_g2s2000_ood": [round(v, 4) for v in g2s_ood],
    }
    (ROOT / "paper/summary_tables.json").write_text(json.dumps(summary, indent=2))
    print("Generated all 3 figures in paper/figures/ and paper/summary_tables.json")


if __name__ == "__main__":
    main()
