"""Generate the book’s static figures in both themes.

Usage: uv run python scripts/make_figures.py
Every figure is listed in artifacts/figures/MANIFEST.yaml with caption, alt text, provenance,
data label (SYNTHETIC / REAL / SCHEMATIC) and the generating function.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from behavior_course.math.cholesky import shrink, temporal_ar1_correlation  # noqa: E402
from behavior_course.robotics import frames as F  # noqa: E402
from behavior_course.robotics import imitation as IM  # noqa: E402
from behavior_course.robotics.r1pro import action_table  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "figures"
NORM_STATS = ROOT / "data" / "samples" / "norm_stats_ckpt2" / "norm_stats.json"
MANIFEST: list[dict] = []
from behavior_course.viz import (  # noqa: E402,F401
    GROUP_COLORS,
    INK,
    SERIES,
    apply_style,
    diverging_cmap,
    sequential_cmap,
    set_theme,
)

apply_style()


def stamp(ax, label):
    ax.text(0.99, 0.01, label, transform=ax.transAxes, ha="right", va="bottom", fontsize=8,
            color="white", bbox=dict(boxstyle="round", fc=INK["stamp"] if label != "SYNTHETIC" else INK["stamp_synthetic"], ec="none"))


def save(fig, name, caption, alt, provenance, label, fn, ext="svg", script="scripts/make_figures.py"):
    """ext='png' for photo-like figures (camera frames): SVG would embed huge base64 rasters."""
    from behavior_course.viz import THEME
    dark = THEME["name"] == "dark"
    stem = f"{name}-dark" if dark else name  # the book's Lua filter pairs name.ext with name-dark.ext
    path = OUT / f"{stem}.{ext}"
    if os.environ.get("FIG_PREVIEW_DIR"):  # optional PNG previews for reviewing SVG layout
        fig.savefig(Path(os.environ["FIG_PREVIEW_DIR"]) / f"{stem}.png", bbox_inches="tight", dpi=90)
    fig.savefig(path, bbox_inches="tight", **({"dpi": 130} if ext == "png" else {}))
    plt.close(fig)
    if dark:
        for m in MANIFEST:
            if m["file"] == f"artifacts/figures/{name}.{ext}":
                m["dark_variant"] = f"artifacts/figures/{stem}.{ext}"
        return
    MANIFEST.append(dict(file=f"artifacts/figures/{name}.{ext}", caption=caption, alt=alt, provenance=provenance,
                         data_label=label, script=f"{script}::{fn}"))


# figures written by scripts/experiments/exp_wp2_wp3.py (toy experiments); registered here so MANIFEST is complete
EXP_FIGS = [
    ("exp_shortcut", "Shortcut MSE across rho and t: independent vs correlated noise (exp17a).",
     "Three panels of MSE versus flow time; independent-noise curves sit far below correlated-noise curves at small t.", "exp_shortcut"),
    ("exp_beta_ablation", "Beta shrinkage ablation on the synthetic conditional chunk task (exp17b).",
     "Bar charts of sample error and conditioning dependence across noise settings.", "exp_beta"),
    ("exp_multisample", "Multi-sample flow matching: gradient variance ~1/K, cost per step, loss vs wall-clock (exp19).",
     "Three panels: falling log-log variance, slowly rising ms/step, loss curves for K=1..15.", "exp_gradvar"),
    ("exp_kvmix_coeffs", "Learned K/V mixing coefficients in the toy (exp18).",
     "Two 3x3 heatmaps close to identity.", "exp_kvmix"),
    ("exp_inpainting", "Rolling chunks: independent vs inpainting (exp22).",
     "Trajectories of one dimension over executed steps; independent chunks show steps at boundaries.", "exp_inpaint"),
    ("exp_compression", "26 to 20 resampling: nearest vs linear vs cubic, with derivatives (exp23).",
     "Four panels of position, velocity, acceleration and jerk for three interpolation kinds.", "exp_compress"),
]


def register_exp_figures():
    for name, cap, alt, fn in EXP_FIGS:
        if (OUT / f"{name}.svg").exists():
            MANIFEST.append(dict(file=f"artifacts/figures/{name}.svg", caption=cap, alt=alt,
                                 provenance="toy experiment, results in experiments/results/exp*", data_label="SYNTHETIC",
                                 script=f"scripts/experiments/exp_wp2_wp3.py::{fn}"))


def fig_action_map():
    rows = action_table()
    fig, ax = plt.subplots(figsize=(11, 2.6))
    for r in rows:
        # filled = delta-converted, outlined = absolute (works on light and dark pages; no alpha tricks)
        c = GROUP_COLORS[r.group]
        ax.add_patch(plt.Rectangle((r.index, 0), 0.92, 1, facecolor=c if r.is_delta else INK["surface"], edgecolor=c,
                                   lw=2))
        ax.text(r.index + 0.46, 0.5, r.name.replace("_", "\n", 1), ha="center", va="center", fontsize=6.5, rotation=90,
                color="white" if r.is_delta else INK["primary"])
        ax.text(r.index + 0.47, -0.15, str(r.index), ha="center", va="top", fontsize=8)
        ax.text(r.index + 0.47, 1.08, "Δ" if r.is_delta else "abs", ha="center", fontsize=7)
        if not r.fast_encoded:
            ax.text(r.index + 0.47, 1.35, "no\nFAST", ha="center", fontsize=6, color=INK["stamp_synthetic"])
    for g, c in GROUP_COLORS.items():
        ax.plot([], [], "s", color=c, label=g)
    ax.legend(ncol=6, loc="upper center", bbox_to_anchor=(0.42, 0.08), frameon=False, fontsize=8)
    ax.set_xlim(-0.2, 23.2); ax.set_ylim(-0.5, 1.7); ax.axis("off")
    ax.set_title("R1Pro 23-D action vector (pinned code). Filled = delta-converted, outlined = absolute")
    stamp(ax, "SCHEMATIC from VERIFIED_CODE")
    save(fig, "r1pro_action_map", "R1Pro action layout, delta mask and FAST-encoded dims.",
         "Strip of 23 coloured cells indexed 0-22 grouped into base (0-2), torso (3-6), left arm (7-13), left gripper (14), right arm (15-21) and right gripper (22). Cells 3-5, 7-13 and 15-21 are marked delta; 0-2, 6, 14 and 22 absolute. Dim 6 is marked not FAST-encoded.",
         "eval_utils.py::ACTION_QPOS_INDICES; training/config.py delta mask and fast_encoded_dims (claims C-ENV-001, C-ACT-001, C-FAST-001)",
         "SCHEMATIC", "fig_action_map")


def fig_frames():
    fig, ax = plt.subplots(figsize=(5, 4.5))
    T = F.homogeneous_2d(np.pi / 5, 1.5, 0.8)
    for M, name, c in [(np.eye(3), "world", INK["stamp"]), (T, "base", SERIES[0])]:
        o = M[:2, 2]
        for k, col in [(0, c), (1, c)]:
            ax.arrow(*o, *(M[:2, k] * 0.6), head_width=0.05, color=col, length_includes_head=True)
        ax.text(*(o - 0.15), name, color=c)
    q = np.array([[0.7, 0.3]])
    p = F.transform_points(T, q)[0]
    ax.plot(*p, "o", color=SERIES[3]); ax.annotate("p: (0.7,0.3) in base\n= ({:.2f},{:.2f}) in world".format(*p), p, (2.0, 2.2), arrowprops=dict(arrowstyle="->"))
    e, h = F.two_link_fk(0.6, 0.9, 0.7, 0.5)
    pts = F.transform_points(T, np.array([[0, 0], e, h]))
    ax.plot(pts[:, 0], pts[:, 1], "-o", color=SERIES[1], label="2-link arm in base frame")
    ax.set_aspect("equal"); ax.set_xlim(-0.5, 3.2); ax.set_ylim(-0.5, 3); ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Frames: T_world←base maps base coords to world")
    stamp(ax, "SCHEMATIC")
    save(fig, "coordinate_frames", "A base frame rotated 36° and translated by (1.5, 0.8) relative to the world frame, with a 2-link arm and a transformed point.",
         "Two pairs of axis arrows labelled world and base, an orange two-segment arm drawn from the base origin, and a red point annotated with its base and world coordinates.",
         "original toy (src/behavior_course/robotics/frames.py)", "SCHEMATIC", "fig_frames")


def fig_covariate_shift():
    rng = np.random.default_rng(0)
    X, Y = IM.collect_demos(30, rng)
    pi = IM.LinearBCPolicy.fit(X, Y)
    push = np.array([0.0, 0.4])
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.plot(X[:, 0], X[:, 1], ".", ms=2, color=INK["muted"], label="demonstration states")
    for traj, lab, c in [(IM.rollout(IM.expert_action, [-0.8, 0], push_at=5, push=push), "expert after push", SERIES[4]),
                         (IM.rollout(pi, [-0.8, 0], push_at=5, push=push), "BC policy after push", SERIES[3])]:
        ax.plot(traj[:, 0], traj[:, 1], "-", color=c, label=f"{lab} (final dist {IM.final_distance(traj):.2f})")
    ax.plot(*IM.GOAL, "k*", ms=12, label="goal")
    ax.set_ylim(-0.1, 0.6); ax.legend(fontsize=8, loc="upper left"); ax.set_title("Covariate shift: no recovery data → no recovery")
    stamp(ax, "SYNTHETIC")
    save(fig, "covariate_shift", "Behaviour cloning fit on demonstrations that never leave y≈0 does not return to the line after a push; the expert does.",
         "Grey dots along the x-axis show demonstration states. A green path returns diagonally to the goal star after a push upward. A red path stays at the pushed height and ends far from the goal.",
         "original toy (src/behavior_course/robotics/imitation.py); motivated by C-RECOV-001", "SYNTHETIC", "fig_covariate_shift")


def fig_cov_ellipses():
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), sharex=True, sharey=True)
    rng = np.random.default_rng(1)
    for ax, rho in zip(axes, [-0.8, 0.0, 0.9], strict=True):
        S = np.array([[1, rho], [rho, 1]])
        pts = rng.multivariate_normal([0, 0], S, 800)
        ax.plot(pts[:, 0], pts[:, 1], ".", ms=2, alpha=0.5)
        w, V = np.linalg.eigh(S)
        t = np.linspace(0, 2 * np.pi, 200)
        for k in (1, 2):
            ell = (V @ np.diag(np.sqrt(w)) @ np.stack([np.cos(t), np.sin(t)])) * k
            ax.plot(*ell, color=SERIES[3], lw=1)
        ax.set_title(f"ρ = {rho}"); ax.set_aspect("equal")
    stamp(axes[-1], "SYNTHETIC")
    save(fig, "covariance_ellipses", "Samples from 2-D Gaussians with correlation −0.8, 0 and 0.9 and their 1σ/2σ ellipses.",
         "Three scatter plots: a cloud tilted down-right, a round cloud, and a narrow cloud tilted up-right, each with two red concentric ellipses.",
         "original (numpy multivariate_normal)", "SYNTHETIC", "fig_cov_ellipses")


def fig_cholesky_transform():
    rng = np.random.default_rng(2)
    S = np.array([[4.0, 2.0], [2.0, 3.0]])
    L = np.linalg.cholesky(S)
    z = rng.standard_normal((1500, 2))
    angle = np.linspace(0, 2 * np.pi, 181)
    circle = np.column_stack((np.cos(angle), np.sin(angle)))
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharex=True, sharey=True)
    stages = (
        (np.eye(2), "Independent draws", r"$e_1=(1,0),\ e_2=(0,1)$"),
        (np.diag(L.diagonal()), "Scale each coordinate", r"$e_1\mapsto(2,0),\ e_2\mapsto(0,\sqrt{2})$"),
        (L, "Share the first draw", r"$e_1\mapsto(2,1),\ e_2\mapsto(0,\sqrt{2})$"),
    )
    for ax, (matrix, title, columns) in zip(axes, stages, strict=True):
        samples = z @ matrix.T
        ax.scatter(*samples.T, s=4, alpha=0.22, linewidths=0, color=SERIES[0])
        ax.plot(*(circle @ matrix.T).T, color=INK["secondary"], lw=1.2)
        ax.quiver([0, 0], [0, 0], *matrix, color=[SERIES[1], SERIES[2]],
                  angles="xy", scale_units="xy", scale=1, width=0.012, zorder=4)
        ax.set(title=title, xlabel=columns, xlim=(-6.5, 6.5), ylim=(-5.0, 5.0), aspect="equal")
    axes[0].set_ylabel("Second coordinate")
    stamp(axes[2], "SYNTHETIC")
    save(fig, "cholesky_transform",
         "The columns of L show where the basis vectors go. Scaling changes marginal spread. Sharing the first draw tilts the cloud.",
         "Three panels on the same scale show a round cloud, a horizontally stretched cloud, then an upward-tilted cloud. "
         "Arrows track the two basis vectors and an outline tracks the mapped unit circle.",
         "original; mirrors PiBehavior.generate_correlated_noise (C-CORR-004)", "SYNTHETIC", "fig_cholesky_transform")


def fig_shrinkage_spectrum():
    C = temporal_ar1_correlation(30, 0.995)
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for beta in [1.0, 0.75, 0.5, 0.25]:
        ax.semilogy(np.sort(np.linalg.eigvalsh(shrink(C, beta)))[::-1], label=f"β={beta}")
    ax.set_xlabel("eigenvalue rank"); ax.set_ylabel("eigenvalue"); ax.legend(fontsize=8)
    ax.set_title("Shrinkage lifts the smallest eigenvalues to ≥ 1−β")
    stamp(ax, "SYNTHETIC")
    save(fig, "shrinkage_spectrum", "Eigenvalue spectra of a 30×30 AR(1) correlation (ρ=0.995) after shrinkage with several β.",
         "Log-scale line plot of 30 sorted eigenvalues for four beta values; with beta=1 the smallest eigenvalues are near 0.001, with smaller beta they flatten at 1 minus beta.",
         "original; formula from PiBehavior.load_correlation_matrix (C-CORR-003)", "SYNTHETIC", "fig_shrinkage_spectrum")


def fig_real_correlation():
    if not NORM_STATS.exists():
        print("skip real correlation figure (norm_stats absent)")
        return
    d = json.loads(NORM_STATS.read_text())["norm_stats"]["actions"]
    L = np.array(d["action_correlation_cholesky"])
    S = L @ L.T
    real = [i for i in range(960) if i % 32 < 23]
    Sr = S[np.ix_(real, real)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"wspace": 0.45})
    im = axes[0].imshow(Sr, cmap=diverging_cmap(), vmin=-1, vmax=1, interpolation="nearest")
    axes[0].set_title("Real 690×690 block (30 t × 23 d, t-major)\nfrom 960×960 stored matrix")
    fig.colorbar(im, ax=axes[0], fraction=0.046)
    t = np.arange(30)
    for dd, name in [(0, "base_vel_x"), (3, "torso_0"), (7, "left_arm_0"), (14, "left_gripper")]:
        axes[1].plot(t, [S[dd, k * 32 + dd] for k in t], label=name)
    axes[1].set_xlabel("timestep k"); axes[1].set_ylabel("corr(a[0,d], a[k,d])"); axes[1].legend(fontsize=8)
    axes[1].set_title("Temporal correlation with step 0, same dim")
    stamp(axes[0], "REAL: checkpoint_2 norm_stats"); stamp(axes[1], "REAL: checkpoint_2 norm_stats")
    save(fig, "real_action_correlation", "Real action correlation matrix shipped with PiBehavior checkpoint 2 (690 real dims shown) and its temporal decay for four dims.",
         "Left: a red-blue heatmap with a strong red diagonal band structure repeating every 23 entries. Right: four curves starting at 1 and decaying slowly over 30 timesteps; grippers stay above 0.95.",
         "IliaLarchenko/behavior_submission@89545bc1 checkpoint_2/assets/.../norm_stats.json (sha256 ccd14a02…); claims C-CORR-001, C-CORR-006",
         "REAL", "fig_real_correlation")


def fig_real_kv():
    path = ROOT / "historical/verification/params_checkpoint_4.npz"
    if not path.exists():
        print("skip real kv figure"); return
    z = np.load(path)
    kc = next(z[k] for k in z.files if "k_coeffs" in k); vc = next(z[k] for k in z.files if "v_coeffs" in k)
    emb = next(z[k] for k in z.files if k.startswith("task_embeddings"))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw={"wspace": 0.35})
    for ax, M, t in [(axes[0], kc - np.eye(18), "K coeffs − I"), (axes[1], vc - np.eye(18), "V coeffs − I")]:
        im = ax.imshow(M, cmap=diverging_cmap(), vmin=-0.1, vmax=0.1); ax.set_title(t); ax.set_xlabel("source VLM layer"); ax.set_ylabel("expert layer")
        fig.colorbar(im, ax=ax, fraction=0.046); stamp(ax, "REAL: checkpoint_4")
    e = emb / np.linalg.norm(emb, axis=1, keepdims=True); C = e @ e.T
    im = axes[2].imshow(C, cmap=sequential_cmap()); axes[2].set_title("task-embedding cosine similarity (50×50)")
    axes[2].set_xlabel("task id"); fig.colorbar(im, ax=axes[2], fraction=0.046); stamp(axes[2], "REAL: checkpoint_4")
    save(fig, "real_kv_and_task_embeddings", "Learned mixed-layer KV coefficients (deviation from identity) and task-embedding similarities from released checkpoint 4.",
         "Two 18 by 18 heatmaps with mostly near-zero deviations from identity and a few small off-diagonal entries, and a 50 by 50 similarity matrix with a bright diagonal.",
         "IliaLarchenko/behavior_submission@89545bc1 checkpoint_4 params, extracted by historical/commands/extract_checkpoint_params.py (claim C-KV-002)", "REAL", "fig_real_kv")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    import chapter_visuals  # noqa: PLC0415
    import figs_extra  # noqa: PLC0415  (scripts/ is on sys.path when run as a script)

    for theme in ("light", "dark"):  # every figure gets its own selected rendering per page theme
        set_theme(theme)
        chapter_visuals.render(save)
        for f in [fig_action_map, fig_frames, fig_covariate_shift, fig_cov_ellipses, fig_cholesky_transform,
                  fig_shrinkage_spectrum, fig_real_correlation, fig_real_kv]:
            f()
        for f in figs_extra.ALL:
            try:
                f(lambda *a, **k: save(*a, **{"script": "scripts/figs_extra.py", **k}), stamp)
            except FileNotFoundError as e:  # optional inputs (dataset sample, run folders) may be absent
                print(f"skip {f.__name__}: {e}")
    set_theme("light")
    register_exp_figures()
    (OUT / "MANIFEST.yaml").write_text(yaml.safe_dump({"figures": MANIFEST}, sort_keys=False, width=110))
    print(f"wrote {len(MANIFEST)} figures")


if __name__ == "__main__":
    main()
