"""Figures and numbers for the paper, computed from the run files and the pre-registered results.

Writes paper/figures/fig*.{pdf,png} and paper/generated/numbers.tex (LaTeX macros; the paper's text uses these, so
every reported number comes from a file). Inputs: artifacts/prereg_early_warning/results.json (run
experiments/prereg_early_warning/analyse.py first), the pi0.5 retrain and original runs, the SmolVLA phase-2 runs and
the MiniVLA artifacts.

    PYTHONPATH=src .venv/bin/python paper/make_paper_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from behavior_course.metrics import early_warning as EW
from behavior_course.metrics import geco as G

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "paper/figures"
GEN = ROOT / "paper/generated"
PI = ROOT / "experiments/results/pi05_geco"
PIR = ROOT / "experiments/results/pi05_geco_retrain"
P2 = ROOT / "experiments/results/phase2"
MV = ROOT / "artifacts/geco_minivla"
RES = json.loads((ROOT / "artifacts/prereg_early_warning/results.json").read_text())
SEEDS = ("s1000", "s2000")
FIG.mkdir(parents=True, exist_ok=True)
GEN.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 10.5,
                     "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "figure.dpi": 180})
# behavior_course.viz.SERIES (light), fixed order
BLUE, ORANGE, GREEN, AMBER, PINK, PURPLE = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"
GREY = "#8a8984"
MACROS: dict[str, str] = {}


def save_all(fig, stem: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{stem}.{ext}", bbox_inches="tight")
    plt.close(fig)


def m(name: str, value) -> None:
    """Register a LaTeX macro \\<name> (letters only)."""
    assert name.isalpha(), name
    MACROS[name] = str(value)


def f2(x) -> str:
    return f"{x:.2f}"


def ci2(c) -> str:
    return f"[{c[0]:.2f}, {c[1]:.2f}]"


def pts(x) -> str:
    return f"{100 * x:+.1f}".replace("-", "$-$")


def pct(x, d=0) -> str:
    return f"{100 * x:.{d}f}\\%"


def pfmt(pv: float) -> str:
    """p-value for the text; results.json rounds to 4 decimals, so anything below 0.001 prints as a bound."""
    return "$<0.001$" if pv < 1e-3 else f"{pv:.2g}"


def _strat(x, y, z):
    return EW.stratified_auroc(x, y, z)[0]


# ---------------------------------------------------------------- data
def pi_runs(root: Path, suite: str, lo=None, hi=None) -> dict:
    out = {}
    for mth in ("FM", "GeCO"):
        for s in SEEDS:
            r = EW.load_run(root / f"pi05_{mth}_{s}/{suite}")
            out[mth, s] = EW.split(r, lo, hi) if lo is not None else r
    return out


TEST = pi_runs(PIR, "eval_libero_10_n25", 5)
EXPL = pi_runs(PIR, "eval_libero_10_n25", 0, 5)
SPAT = pi_runs(PIR, "eval_libero_spatial_n10", 5)
ORIG = pi_runs(PI, "eval_libero_10")
ORIG_SP = pi_runs(PI, "eval_libero_spatial")


def stack(runs: dict, mth: str, k, horizon=10):
    sc, ok, st, sd = [], [], [], []
    for i, s in enumerate(SEEDS):
        r = runs[mth, s]
        sc += list(EW.episode_scores(r, k=k, horizon=horizon)); ok += list(r.success)
        st += list(r.task + 100 * i); sd += [i] * len(r)
    return tuple(map(np.array, (sc, ok, st, sd)))


def prior_stack(runs: dict, cal: dict, mth: str):
    sc, ok, st, sd = [], [], [], []
    for i, s in enumerate(SEEDS):
        r, c = runs[mth, s], cal[mth, s]
        sc += list(EW.task_prior(c.success, c.task, r.task)); ok += list(r.success)
        st += list(r.task + 100 * i); sd += [i] * len(r)
    return tuple(map(np.array, (sc, ok, st, sd)))


def ood(id_runs: dict, ood_runs: dict, mth: str, k, horizon):
    x, y, z = [], [], []
    for i, s in enumerate(SEEDS):
        a = EW.episode_scores(id_runs[mth, s], k=k, horizon=horizon)
        b = EW.episode_scores(ood_runs[mth, s], k=k, horizon=horizon)
        x += list(a) + list(b); y += [True] * len(a) + [False] * len(b); z += [i] * (len(a) + len(b))
    x, y, z = map(np.array, (x, y, z))
    return _strat(x, y, z), EW.bootstrap_ci(_strat, (x, y, z), strata=z, n_boot=1000)


def pooled_alarm(runs: dict, cal: dict | None, mth: str, k, keep=0.95, kind=None) -> dict:
    """EW.alarm per seed (threshold from `cal`, or the same episodes if None), pooled over episodes."""
    vals = []
    for s in SEEDS:
        r = runs[mth, s]
        c = cal[mth, s] if cal is not None else None
        if kind == "timer":
            r = EW.Run(r.success, r.task, [[[float(j)] for j in range(len(ep))] for ep in r.calls], "geco")
            c = EW.Run(c.success, c.task, [[[float(j)] for j in range(len(ep))] for ep in c.calls], "geco") if c else None
        elif kind == "prior":
            src = c if c is not None else r
            p = EW.task_prior(src.success, src.task, r.task)
            r = EW.Run(r.success, r.task, [[[v]] * max(1, len(ep)) for v, ep in zip(p, r.calls, strict=False)], "geco")
            if c is not None:
                pc = EW.task_prior(c.success, c.task, c.task)
                c = EW.Run(c.success, c.task, [[[v]] * max(1, len(ep)) for v, ep in zip(pc, c.calls, strict=False)], "geco")
        a = EW.alarm(r, k=k, keep=keep, calibrate=c)
        a["n_ok"] = int(r.success.sum())
        vals.append(a)
    w_ok = sum(v["n_ok"] for v in vals)
    w_f = sum(v["n_fail"] for v in vals)
    return {"ok_kept": sum(v["ok_kept"] * v["n_ok"] for v in vals) / w_ok,
            "fail_caught_early": sum(v["fail_caught_early"] * v["n_fail"] for v in vals) / w_f,
            "steps_saved": sum(v["steps_saved"] * v["n_fail"] for v in vals) / w_f}


# ---------------------------------------------------------------- figure 1: washout
def fig_washout() -> None:
    ks = list(range(11))
    within, within_lo, within_hi, pooled = [], [], [], []
    for k in ks:
        sc, ok, st, sd = stack(TEST, "GeCO", k)
        within.append(_strat(sc, ok, st))
        lo, hi = EW.bootstrap_ci(_strat, (sc, ok, st), strata=sd, n_boot=400, seed=k)
        within_lo.append(lo); within_hi.append(hi)
        pooled.append(_strat(sc, ok, sd))
    prior = _strat(*[a for i, a in enumerate(prior_stack(TEST, EXPL, "GeCO")) if i != 2])
    fm_within = _strat(*stack(TEST, "FM", None)[:3])

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 3.9))
    a1.fill_between(ks, within_lo, within_hi, color=BLUE, alpha=0.15, lw=0)
    a1.plot(ks, within, "o-", color=BLUE, lw=2, label="within-task (95% CI)")
    a1.plot(ks, pooled, "s--", color=ORANGE, lw=1.6, label="pooled over tasks")
    a1.axhline(prior, color=PURPLE, ls="--", lw=1.2, label="task prior, pooled")
    a1.axhline(fm_within, color=GREEN, ls=":", lw=1.6, label="FM loss, within-task")
    a1.axhline(0.5, color=GREY, ls=":", lw=1)
    a1.set_xticks(ks); a1.set_ylim(0.2, 0.95)
    a1.set_xlabel("refinement step $k$ scored ($r_k$)"); a1.set_ylabel("failure AUROC (first 10 calls)")
    a1.set_title("A. Failure warning by step (pre-registered test)")
    a1.legend(loc="lower right", fontsize=8, ncol=2)

    for _i, (lab, mth, mask_fn, col) in enumerate((
            ("Long, succeeded", "GeCO", lambda r: r.success, BLUE),
            ("Long, failed", "GeCO", lambda r: ~r.success, ORANGE),
            ("Spatial (unseen)", "GeCO", None, GREEN))):
        med = []
        for k in ks:
            vals = []
            for s in SEEDS:
                r = TEST[mth, s] if mask_fn else SPAT[mth, s]
                v = EW.episode_scores(r, k=k)
                vals += list(v[mask_fn(r)] if mask_fn else v)
            med.append(float(np.nanmedian(vals)))
        a2.plot(ks, med, "o-", color=col, lw=2, label=lab)
    tau = json.loads((PIR / "pi05_GeCO_s1000/eval_libero_10_n25/ood_scores.json").read_text()).get("tau")
    if tau:
        a2.axhline(tau, color=GREY, ls=":", lw=1, label=r"stopping threshold $\tau$")
    a2.set_yscale("log"); a2.set_xticks(ks)
    a2.set_xlabel("refinement step $k$"); a2.set_ylabel("median residual $r_k$")
    a2.set_title("B. Residuals converge for every state")
    a2.legend(fontsize=8)
    save_all(fig, "fig1_washout")
    m("washoutWithinPeak", f2(max(within)))
    m("washoutPeakK", int(np.argmax(within)))


# ---------------------------------------------------------------- figure 2: the protocol
def fig_protocol() -> None:
    dets = (("$r_1$", "GeCO", 1), ("$r_K$", "GeCO", None), ("FM loss", "FM", None))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 3.6))
    y = np.arange(len(dets))
    for j, (_lab, mth, k) in enumerate(dets):
        sc, ok, st, sd = stack(TEST, mth, k)
        for off, (val, ci, col, name) in zip((-0.15, 0.15), (
                (_strat(sc, ok, sd), EW.bootstrap_ci(_strat, (sc, ok, sd), strata=sd, n_boot=1000), ORANGE, "pooled"),
                (_strat(sc, ok, st), EW.bootstrap_ci(_strat, (sc, ok, st), strata=sd, n_boot=1000), BLUE,
                 "within-task")), strict=False):
            a1.errorbar(val, j + off, xerr=[[val - ci[0]], [ci[1] - val]], fmt="o", color=col, capsize=3,
                        label=name if j == 0 else None)
    prior = _strat(*[a for i, a in enumerate(prior_stack(TEST, EXPL, "GeCO")) if i != 2])
    a1.axvline(prior, color=PURPLE, ls="--", lw=1.2, label="task prior (pooled)")
    a1.axvline(0.5, color=GREY, ls=":", lw=1)
    a1.set_yticks(y, [d[0] for d in dets]); a1.set_xlim(0.3, 1.0); a1.invert_yaxis()
    a1.set_xlabel("failure AUROC, π0.5 test episodes"); a1.set_title("A. Pooled vs within-task")
    a1.legend(fontsize=8, loc="lower left")
    for j, (_lab, mth, k) in enumerate(dets):
        for off, (hz, col, name) in zip((-0.15, 0.15), ((None, ORANGE, "whole episode"), (10, BLUE, "first 10 calls")), strict=False):
            val, ci = ood(TEST, SPAT, mth, k, hz)
            a2.errorbar(val, j + off, xerr=[[val - ci[0]], [ci[1] - val]], fmt="o", color=col, capsize=3,
                        label=name if j == 0 else None)
    a2.axvline(0.5, color=GREY, ls=":", lw=1)
    a2.set_yticks(y, [d[0] for d in dets]); a2.set_xlim(0.1, 1.0); a2.invert_yaxis()
    a2.set_xlabel("OOD AUROC, LIBERO-Long vs LIBERO-Spatial"); a2.set_title("B. Whole-episode vs fixed horizon")
    a2.legend(fontsize=8, loc="lower right")
    save_all(fig, "fig2_protocol")


# ---------------------------------------------------------------- figure 3: alarm trade-off
def fig_alarm() -> None:
    keeps = np.linspace(0.70, 1.0, 13)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
    panels = (("A. GeCO episodes", (("$r_1$", "GeCO", 1, None, BLUE), ("$r_K$", "GeCO", None, None, ORANGE),
                                    ("timer", "GeCO", None, "timer", GREY), ("task prior", "GeCO", None, "prior", PURPLE))),
              ("B. FM episodes", (("FM loss", "FM", None, None, GREEN), ("timer", "FM", None, "timer", GREY),
                                  ("task prior", "FM", None, "prior", PURPLE))))
    for ax, (title, dets) in zip(axes, panels, strict=False):
        for lab, mth, k, kind, col in dets:
            pts_ = [pooled_alarm(TEST, EXPL, mth, k, keep=kp, kind=kind) for kp in keeps]
            ax.plot([p["ok_kept"] for p in pts_], [p["steps_saved"] for p in pts_], "o-", color=col, lw=1.8, ms=3.5,
                    label=lab)
        ax.set_title(title); ax.set_xlabel("successful episodes never stopped (test)")
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.legend(fontsize=8)
    axes[0].set_ylabel("failing steps saved (test)")
    save_all(fig, "fig3_alarm")


# ---------------------------------------------------------------- figure 4: acting on the alarm
def fig_recovery() -> None:
    cor = json.loads((MV / "eval_corr_s0.json").read_text())["modes"]
    key = lambda e: (e["task"], e["episode"])  # noqa: E731
    base = {key(e): e["success"] for e in cor["baseline"]["episodes"]}
    rows = []
    for lab, mode in (("compress 1.25x", "compress_125"), ("adaptive speed", "adaptive_speed"),
                      ("re-plan (calibrated)", "adaptive_replan"), ("re-plan (98th pct.)", "replan_hi"),
                      ("lift and reopen", "recover_lift")):
        eps = cor[mode]["episodes"]
        rows.append((lab, EW.paired_difference([base[key(e)] for e in eps], [e["success"] for e in eps]), ORANGE))
    E = RES["escalation"]
    if E.get("status") == "done":
        rows.append((f"escalate, residual > {E['threshold']['r_threshold']}", E["residual"]["vs_baseline"], GREEN))
        rows.append(("escalate, random calls", E["random"]["vs_baseline"], PURPLE))
        rows.append(("residual vs random", E["residual_vs_random"], BLUE))
    fig, ax = plt.subplots(figsize=(7.4, 0.42 * len(rows) + 1.0))
    for j, (_lab, d, col) in enumerate(rows):
        ax.errorbar(100 * d["diff"], j, xerr=[[100 * (d["diff"] - d["lo"])], [100 * (d["hi"] - d["diff"])]], fmt="o",
                    color=col, capsize=3)
        pv = "p<0.001" if d["p_mcnemar"] < 1e-3 else f"p={d['p_mcnemar']:.2g}"
        ax.text(1.02, j, f"{d['after']}/{d['n']} vs {d['before']}/{d['n']}, {pv}",
                transform=ax.get_yaxis_transform(), va="center", fontsize=8, color=GREY)
    ax.axvline(0, color=GREY, ls=":", lw=1)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows]); ax.invert_yaxis()
    ax.set_xlabel("difference in success (percentage points), paired by scene")
    save_all(fig, "fig4_recovery")


def tiered_routing() -> None:
    # --- Figure 4: Future Work — Tiered VLA Routing & Compute Headroom ---
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(10.2, 4.3))
    ax.set_xlim(0, 10.2)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    def draw_box(x, y, w, h, text, fc="#f7f9fc", ec="#2a78d6", lw=1.4, bold=False, fs=8.8):
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
                             facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(box)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, fontweight="bold" if bold else "normal", color="#1a2433")

    def arrow(x1, y1, x2, y2, label="", lx=None, ly=None, color="#3b4a5e"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35", color=color, lw=1.3))
        if label:
            mx = (x1 + x2) / 2 if lx is None else lx
            my = (y1 + y2) / 2 if ly is None else ly
            ax.text(mx, my, label, ha="center", va="center", fontsize=7.8,
                    color=color, bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.9))

    # Top control path
    draw_box(0.15, 2.75, 1.35, 0.72, "Observation\n& Instruction", fc="#eef4fb", ec=BLUE, bold=True)
    draw_box(1.90, 2.75, 1.55, 0.72, "MiniVLA\n(1.5M, onboard)", fc="#eef4fb", ec=BLUE, bold=True)
    draw_box(3.88, 2.75, 1.55, 0.72, "Early Residual\n" + r"$r_1 = \|f_\theta(x_1, o)\|_2$", fc="#fff4e6", ec=ORANGE, bold=True)

    # Three routing branches
    draw_box(6.15, 3.50, 1.65, 0.62, "Execute Action", fc="#e8f8f0", ec=GREEN, bold=True)
    draw_box(6.15, 2.40, 1.65, 0.68, "SmolVLA\n(450M, onboard)", fc="#eef4fb", ec=BLUE, bold=True)
    draw_box(6.15, 1.25, 1.65, 0.68, r"$\pi_{0.5}$ (3B+)" + "\n(edge / server)", fc="#f3effc", ec=PURPLE, bold=True)

    # Persistence check & final execution
    draw_box(8.35, 2.40, 1.65, 0.68, "Uncertainty\npersists?", fc="#fff4e6", ec=ORANGE, bold=True)
    draw_box(8.35, 3.50, 1.65, 0.62, "Execute Action", fc="#e8f8f0", ec=GREEN, bold=True)
    draw_box(8.35, 1.25, 1.65, 0.68, "Execute Action", fc="#e8f8f0", ec=GREEN, bold=True)

    # Bottom compute-headroom scheduler path
    draw_box(0.55, 0.22, 2.15, 0.70, "Resource Scheduler\n(predictive headroom)", fc="#f5f7fa", ec="#4a5568", bold=True)
    draw_box(3.20, 0.22, 2.45, 0.70, "Reserve / Release\nInference Capacity", fc="#f5f7fa", ec="#4a5568")
    draw_box(6.15, 0.22, 3.85, 0.70, "Preserve Onboard Compute Headroom\n(perception, tracking, mapping, motion planning)", fc="#e8f8f0", ec=GREEN)

    # Arrows: main path
    arrow(1.56, 3.11, 1.84, 3.11)
    arrow(3.51, 3.11, 3.82, 3.11)
    arrow(5.49, 3.30, 6.09, 3.78, "Low", lx=5.72, ly=3.70, color=GREEN)
    arrow(5.49, 3.04, 6.09, 2.76, "Mod.", lx=5.78, ly=3.02, color=BLUE)
    arrow(5.49, 2.80, 6.09, 1.68, "High", lx=5.62, ly=2.08, color=PURPLE)

    # SmolVLA -> Uncertainty persists? -> Execute / pi0.5 -> Execute
    arrow(7.86, 2.74, 8.29, 2.74)
    arrow(9.17, 3.14, 9.17, 3.44, "No", lx=9.42, ly=3.29, color=GREEN)
    arrow(8.45, 2.34, 7.86, 1.78, "Yes", lx=8.26, ly=2.08, color=PURPLE)
    arrow(7.86, 1.59, 8.29, 1.59, "", color=PURPLE)

    # Early residual -> Resource scheduler
    arrow(4.55, 2.69, 1.70, 0.98, "Early $r_1$ trend", lx=2.68, ly=1.88, color=ORANGE)
    arrow(2.76, 0.57, 3.14, 0.57)
    arrow(5.71, 0.57, 6.09, 0.57)

    ax.set_title("Future Work: Three-Tier VLA Routing & Predictive Compute-Headroom Architecture",
                 fontsize=11, fontweight="bold", pad=6)
    save_all(fig, "fig5_tiered_routing")



# ---------------------------------------------------------------- numbers for the text
def numbers() -> None:
    P = RES["pi05"]
    meta = json.loads((PIR / "pi05_GeCO_s1000/train_meta.json").read_text())["params"]
    m("piTotalParams", f"{meta['total_params'] / 1e9:.1f}")
    m("piTrainParams", f"{meta['trainable_params'] / 1e6:.0f}")
    # pre-registered test
    for key, name in (("GeCO r_1", "Rone"), ("GeCO r_K", "RK"), ("FM loss", "FM"),
                      ("Task prior (exploration episodes)", "Prior")):
        d = P["detectors"][key]
        m(f"piWithin{name}", f2(d["within"])); m(f"piWithin{name}CI", ci2(d["within_ci"]))
        m(f"piPooled{name}", f2(d["pooled"])); m(f"piPooled{name}CI", ci2(d["pooled_ci"]))
        m(f"piPairs{name}", f"{d['pairs']:,}"); m(f"piFail{name}", d["failures"]); m(f"piN{name}", d["n"])
    ex = P["exploratory"]["r1_minus_rK_within"]
    m("piRoneMinusRK", f"{ex['diff']:+.2f}"); m("piRoneMinusRKCI", f"[{ex['ci'][0]:+.2f}, {ex['ci'][1]:+.2f}]")
    for key, name in (("GeCO r_1", "Rone"), ("GeCO r_K", "RK"), ("FM loss", "FM")):
        o = P["ood_first10"][key]
        m(f"piOOD{name}", f2(o["auroc"])); m(f"piOOD{name}CI", ci2(o["ci"]))
        whole, wci = ood(TEST, SPAT, "GeCO" if name != "FM" else "FM", 1 if name == "Rone" else None, None)
        m(f"piOODWhole{name}", f2(whole))
    A = P["alarm"]
    for key, name in (("GeCO r_1", "Rone"), ("GeCO r_K", "RK"), ("Timer (GeCO episodes)", "Timer"),
                      ("Task prior (GeCO episodes)", "Prior"), ("FM loss", "FM"), ("Timer (FM episodes)", "TimerFM"),
                      ("Task prior (FM episodes)", "PriorFM")):
        a = A[key]
        m(f"al{name}Saved", pct(a["steps_saved"])); m(f"al{name}Kept", pct(a["ok_kept"], 1))
        m(f"al{name}Caught", pct(a["fail_caught_early"])); m(f"al{name}Some", pct(a["saved_sometimes_solved"]))
    s = P["success"]
    m("piSuccFM", s["before"]); m("piSuccGeCO", s["after"]); m("piSuccN", s["n"])
    m("piSuccDiff", pts(s["diff"])); m("piSuccCI", f"[{pts(s['lo'])}, {pts(s['hi'])}]")
    m("piSuccP", f2(s["p_mcnemar"]))
    full = {k: EW.load_run(PIR / f"pi05_{k[0]}_{k[1]}/eval_libero_10_n25") for k in TEST}
    a5 = EW.paired_difference(np.concatenate([full["FM", x].success for x in SEEDS]),
                              np.concatenate([full["GeCO", x].success for x in SEEDS]))
    m("piSuccAllDiff", pts(a5["diff"])); m("piSuccAllCI", f"[{pts(a5['lo'])}, {pts(a5['hi'])}]")
    m("piSuccAllP", f2(a5["p_mcnemar"])); m("piSuccAllFM", a5["before"]); m("piSuccAllGeCO", a5["after"])
    rv = P["retrain_vs_original"]
    m("retrainMaxShift", max(abs(v["after"] - v["before"]) for v in rv.values()))
    # the original runs (5 episodes per task): the standard protocol's numbers
    o_sc, o_ok, o_st, o_sd = stack(ORIG, "GeCO", 1)
    m("origPooledRone", f2(_strat(o_sc, o_ok, o_sd))); m("origWithinRone", f2(_strat(o_sc, o_ok, o_st)))
    pr = []
    for i, (x, other) in enumerate(zip(SEEDS, SEEDS[::-1], strict=False)):
        r, c = ORIG["GeCO", x], ORIG["GeCO", other]
        pr.append((EW.task_prior(c.success, c.task, r.task), r.success, np.full(len(r), i)))
    m("origPooledPrior", f2(_strat(*[np.concatenate([p[j] for p in pr]) for j in range(3)])))
    m("origOODWholeRone", f2(ood(ORIG, ORIG_SP, "GeCO", 1, None)[0]))
    m("origOODTenRone", f2(ood(ORIG, ORIG_SP, "GeCO", 1, 10)[0]))
    same = pooled_alarm(ORIG, None, "GeCO", 1)
    m("origAlarmCaught", pct(same["fail_caught_early"], 1)); m("origAlarmSaved", pct(same["steps_saved"]))
    orig_succ = EW.paired_difference(np.concatenate([ORIG["FM", x].success for x in SEEDS]),
                                     np.concatenate([ORIG["GeCO", x].success for x in SEEDS]))
    m("origSuccDiff", pts(orig_succ["diff"])); m("origSuccCI", f"[{pts(orig_succ['lo'])}, {pts(orig_succ['hi'])}]")
    # App. D filter = r_1, on the pre-registered test split (Long 5-24 + Spatial 5-9)
    n = eq = 0
    for runs in (TEST, SPAT):
        for x in SEEDS:
            for ep in runs["GeCO", x].calls:
                for c in ep:
                    rr = np.asarray(c[1:]); n += 1; eq += abs(G.ma_stat(rr, 5) - rr[0]) < 1e-9
    m("maEqual", f"{eq:,}"); m("maCalls", f"{n:,}")
    # SmolVLA: every FM/GeCO pair
    def succ(p):
        info = json.loads((p / "eval_info.json").read_text())["per_task"]
        return np.array([bool(x) for t in info for x in t["metrics"]["successes"]])
    pairs = {"GoalA": ("G0_20261130T222645Z/eval_libero_goal", "G2_20261201T214434Z/eval_libero_goal_k10_e"),
             "GoalB": ("G0_s2000_20261202T122643Z/eval_libero_goal", "G2_s2000_20261202T122643Z/eval_libero_goal_k10_e"),
             "GoalC": ("G0n_20261204T041622Z/eval_libero_goal", "G2n_20261204T002253Z/eval_libero_goal"),
             "Long": ("A3_20261128T210128Z/eval_libero_10_fmscore", "G3_20261202T064641Z/eval_libero_10"),
             "Spatial": ("A3_20261128T210128Z/eval_libero_spatial", "G3_20261202T064641Z/eval_libero_spatial"),
             "Object": ("A3_20261128T210128Z/eval_libero_object", "G3_20261202T064641Z/eval_libero_object")}
    for name, (a, b) in pairs.items():
        d = EW.paired_difference(succ(P2 / a), succ(P2 / b))
        m(f"smol{name}Diff", pts(d["diff"])); m(f"smol{name}CI", f"[{pts(d['lo'])}, {pts(d['hi'])}]")
        m(f"smol{name}Before", d["before"]); m(f"smol{name}After", d["after"]); m(f"smol{name}N", d["n"])
        pv = d["p_mcnemar"]
        m(f"smol{name}P", f"$<10^{{{int(np.floor(np.log10(pv))) + 1}}}$" if pv < 1e-3 else f"{pv:.2g}")
    g2n_id, g2n_ood = (EW.load_run(P2 / f"G2n_20261204T002253Z/{s}") for s in ("eval_libero_goal", "eval_libero_spatial"))
    m("smolOODRone", f2(EW.auroc(EW.episode_scores(g2n_id, k=1), EW.episode_scores(g2n_ood, k=1))))
    m("smolOODRK", f2(EW.auroc(EW.episode_scores(g2n_id), EW.episode_scores(g2n_ood))))
    S = RES["smolvla"]
    if S.get("status") == "done":
        for key, name in (("GeCO r_1 (G2)", "Rone"), ("GeCO r_K (G2)", "RK"), ("FM loss (G0)", "FM")):
            d = S["detectors"][key]
            m(f"smolWithin{name}", f2(d["within"])); m(f"smolWithin{name}CI", ci2(d["within_ci"]))
            m(f"smolFail{name}", d["failures"]); m(f"smolVerdict{name}", d["verdict"])
        su = S["success"]
        m("smolTestFM", su["before"]); m("smolTestGeCO", su["after"]); m("smolTestN", su["n"])
        m("smolTestDiff", pts(su["diff"])); m("smolTestCI", f"[{pts(su['lo'])}, {pts(su['hi'])}]")
        m("smolTestP", pfmt(su["p_mcnemar"]))
        m("smolPooledRone", f2(S["detectors"]["GeCO r_1 (G2)"]["pooled"]))
        m("smolPooledPrior", f2(S["detectors"]["Task prior (G2 exploration)"]["pooled"]))
        m("smolAlRoneSaved", pct(S["alarm"]["GeCO r_1 (G2)"]["steps_saved"]))
        m("smolAlPriorSaved", pct(S["alarm"]["Task prior (G2 episodes)"]["steps_saved"]))
        m("smolAgreeGzero", pct(S["determinism"]["G0"]["same_outcome"]))
        m("smolAgreeGtwo", pct(S["determinism"]["G2"]["same_outcome"]))
    # MiniVLA
    E = RES["escalation"]
    w = E["baseline"]["within_task_failure_auroc"]
    m("mvWithin", f2(w["within"])); m("mvWithinCI", ci2(w["within_ci"])); m("mvFail", w["failures"])
    m("mvN", w["n"]); m("escThreshold", E["threshold"]["r_threshold"])
    m("escBase", E["baseline"]["success"]); m("escN", E["baseline"]["n"])
    for arm in ("residual", "random"):
        if arm in E:
            v = E[arm]["vs_baseline"]
            nm = "Res" if arm == "residual" else "Rand"
            m(f"esc{nm}", E[arm]["success"]); m(f"esc{nm}Diff", pts(v["diff"]))
            m(f"esc{nm}CI", f"[{pts(v['lo'])}, {pts(v['hi'])}]"); m(f"esc{nm}P", pfmt(v["p_mcnemar"]))
            m(f"esc{nm}Wins", v["wins"]); m(f"esc{nm}Losses", v["losses"])
            m(f"esc{nm}Share", pct(E[arm]["fast_step_share"])); m(f"esc{nm}Escalated", E[arm]["escalated"])
    if "residual_vs_random" in E:
        v = E["residual_vs_random"]
        m("escRvRDiff", pts(v["diff"])); m("escRvRCI", f"[{pts(v['lo'])}, {pts(v['hi'])}]")
        m("escRvRP", pfmt(v["p_mcnemar"])); m("escRvRWins", v["wins"]); m("escRvRLosses", v["losses"])

    lines = ["% generated by paper/make_paper_figures.py from the run files; do not edit"]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(MACROS.items())]
    (GEN / "numbers.tex").write_text("\n".join(lines) + "\n")


def main() -> None:
    fig_washout()
    fig_protocol()
    fig_alarm()
    fig_recovery()
    tiered_routing()
    numbers()
    print(f"figures in {FIG}, {len(MACROS)} macros in {GEN / 'numbers.tex'}")


if __name__ == "__main__":
    main()
