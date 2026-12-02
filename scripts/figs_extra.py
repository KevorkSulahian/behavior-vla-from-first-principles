"""Additional figures: what we learn (concepts), what we train on (real data), what comes out (rollouts).

Called from scripts/make_figures.py::main with its `save`/`stamp` helpers so every figure lands in
artifacts/figures/MANIFEST.yaml with caption, alt text, provenance and a data label.
Data labels: SYNTHETIC (generated here), REAL (from a dataset, checkpoint or run folder), SCHEMATIC (diagram).
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from behavior_course.viz import GROUP_COLORS, GROUP_SLICES, INK, SEQ_BLUE, SERIES

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments" / "results"
TRAIN = Path.home() / "datasets" / "behavior_224_rgb_sample"
EP = "episode_00400010"
NORM = ROOT / "data" / "samples" / "norm_stats_ckpt2" / "norm_stats.json"
HEAD_CROP = (224, 0, 448, 448)  # evaluator video = [wrist L / wrist R stacked | head 448x448]


# ------------------------------------------------------------------ helpers
def video_frames(path, idx=None, crop=None, size=None, every=None):
    """Decode frames with ffmpeg -> uint8 array [N,H,W,3]. idx: list of frame numbers."""
    vf = []
    if idx is not None:
        vf.append("select='" + "+".join(f"eq(n\\,{i})" for i in idx) + "'")
    elif every:
        vf.append(f"select='not(mod(n\\,{every}))'")
    if crop:
        x, y, w, h = crop
        vf.append(f"crop={w}:{h}:{x}:{y}")
    if size:
        vf.append(f"scale={size}:{size}")
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                            "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True).stdout
    W, H = map(int, probe.strip().split(",")[:2])
    if crop:
        W, H = crop[2], crop[3]
    if size:
        W = H = size
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-vf", ",".join(vf) or "null", "-vsync", "0",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)


def sky_fraction(frames):
    f = frames.astype(np.int16)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    return ((b > 170) & (b >= r + 5) & (g > 150)).mean(axis=(1, 2))


def episode_videos():
    """(label, run_dir, video) for every official REAL rollout + the zero-action control."""
    out = []
    for run in sorted(RESULTS.glob("rollout_*official*")):
        sm = run / "summary.json"
        if sm.exists() and json.loads(sm.read_text()).get("incomplete"):
            continue  # crashed runs (e.g. render-reset GPU loss) are not episodes
        for v in sorted((run / "eval" / "videos").glob("*.mp4")):
            n = subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_entries",
                                "stream=nb_read_packets", "-of", "csv=p=0", str(v)], capture_output=True, text=True).stdout
            if n.strip().isdigit() and int(n) > 300:  # skip truncated videos of killed runs
                out.append((v.stem.rsplit("_", 1)[0], run, v))
    return out


def norm_stats():
    return json.loads(NORM.read_text())["norm_stats"]


def skills():
    an = json.loads((TRAIN / "annotations" / "task-0040" / f"{EP}.json").read_text())
    return [(s["skill_description"][0], *s["frame_duration"]) for s in an["skill_annotation"]]


def train_actions():
    import pandas as pd
    d = pd.read_parquet(TRAIN / "data" / "task-0040" / f"{EP}.parquet")
    return np.stack(d["action"].values), d["timestamp"].to_numpy()


def _imgrid(ax, img, title=None):
    ax.imshow(img); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=8, color=INK["secondary"])


# ------------------------------------------------------------------ WHAT WE LEARN (concepts)
FLOW_TRACERS = (15, 47, 77, 118, 215, 310, 415, 532)


def flow_snapshot_trajectory():
    """Exact (analytic) marginal velocity for a mixture target -> 20 Euler steps, pi0 convention t=1 noise."""
    rng = np.random.default_rng(0)
    th = rng.uniform(0, np.pi, 120)
    mus = np.concatenate([np.c_[np.cos(th[:60]), np.sin(th[:60])], np.c_[1 - np.cos(th[60:]), 0.5 - np.sin(th[60:])]])
    s2 = 0.04 ** 2

    def velocity(x, t):
        m = (1 - t) * mus  # [K,2]
        v = (1 - t) ** 2 * s2 + t ** 2
        d2 = ((x[:, None, :] - m[None]) ** 2).sum(-1)
        w = np.exp(-(d2 - d2.min(1, keepdims=True)) / (2 * v)); w /= w.sum(1, keepdims=True)
        e_a = mus[None] + (1 - t) * s2 / v * (x[:, None, :] - m[None])
        e_eps = t / v * (x[:, None, :] - m[None])
        return (w[..., None] * (e_eps - e_a)).sum(1)

    x = rng.standard_normal((700, 2))
    ts = np.linspace(1, 0, 21)
    traj = [x.copy()]
    for t0, t1 in zip(ts[:-1], ts[1:], strict=True):
        x = x + (t1 - t0) * velocity(x, t0)  # dt negative: integrate from noise (1) to data (0)
        traj.append(x.copy())
    return ts, np.array(traj)


def fig_flow_snapshots(save, stamp):
    ts, traj = flow_snapshot_trajectory()
    show = [0, 5, 10, 15, 20]
    fig, axes = plt.subplots(1, 5, figsize=(13, 2.9), sharex=True, sharey=True)
    for ax, k in zip(axes, show, strict=False):
        ax.scatter(*traj[k].T, s=4, color=SERIES[0], alpha=0.45, linewidths=0)
        for index in FLOW_TRACERS:
            ax.plot(*traj[:k + 1, index].T, color=SERIES[1], lw=1, alpha=0.65, zorder=3)
        ax.scatter(*traj[k, list(FLOW_TRACERS)].T, color=SERIES[1], s=14, zorder=4)
        ax.set_title(f"step {k}/20  ·  t = {ts[k]:.2f}", fontsize=9)
        ax.set_aspect("equal"); ax.set_xlim(-2.6, 3.2); ax.set_ylim(-2.4, 2.4)
    axes[0].set_ylabel("action dim 2")
    for ax in axes:
        ax.set_xlabel("action dim 1")
    stamp(axes[-1], "SYNTHETIC")
    save(fig, "flow_euler_snapshots",
         "Twenty Euler steps carry Gaussian noise (t=1) onto the data (t=0). Contrasting points and lines follow the same eight samples as the animation. "
         "The velocity is the exact marginal field of a two-moons mixture, so no network is involved.",
         "Five scatter panels: a round noise cloud at step 0 gradually bends into two interleaved crescents by step 20, "
         "with eight highlighted trajectories.",
         "behavior_course convention x_t=(1-t)a+t·eps, u=eps-a (pi_behavior.py); analytic mixture posterior", "SYNTHETIC",
         "fig_flow_snapshots")


def fig_time_schedule(save, stamp):
    from scipy.stats import beta
    t = np.linspace(0.001, 1, 400)
    dens = beta(1.5, 1).pdf((t - 0.001) / 0.999) / 0.999
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.1))
    ax = axes[0]
    ax.fill_between(t, dens, color=SEQ_BLUE[1]); ax.plot(t, dens, color=SERIES[0])
    ax.set_xlabel("flow time t  (0 = clean action, 1 = pure noise)"); ax.set_ylabel("training density")
    ax.set_title("Training: t ~ Beta(1.5, 1)·0.999 + 0.001", fontsize=10)
    ax.annotate("more practice on\nnoisy inputs", xy=(0.9, dens[360]), xytext=(0.45, 1.35), fontsize=8,
                color=INK["secondary"], arrowprops=dict(arrowstyle="-", color=INK["muted"]))
    stamp(ax, "SYNTHETIC")
    ax = axes[1]
    steps = np.linspace(1, 0, 21)
    ax.hlines(0, 0, 1, color=INK["grid"], lw=2)
    ax.scatter(steps, np.zeros_like(steps), s=28, color=SERIES[0], zorder=3)
    for k in (0, 10, 20):
        ax.annotate(f"step {k}\nt={steps[k]:.2f}", (steps[k], 0), xytext=(0, 12), textcoords="offset points",
                    ha="center", fontsize=8, color=INK["secondary"])
    ax.set_xlim(1.05, -0.05); ax.set_yticks([]); ax.set_ylim(-0.5, 1)
    ax.set_xlabel("flow time t (inference runs from 1 to 0)"); ax.set_title("Inference: 20 uniform Euler steps, dt = −0.05", fontsize=10)
    ax.spines["left"].set_visible(False)
    save(fig, "flow_time_schedule",
         "How flow time is used. Training draws t from Beta(1.5, 1), which puts more weight on the noisy end. "
         "Inference walks 20 equal steps from t=1 down to t=0.",
         "Left: rising density curve over t from 0 to 1. Right: 21 evenly spaced dots on a line from t=1 to t=0.",
         "pi_behavior.py:813 `jax.random.beta(time_rng, 1.5, 1) * 0.999 + 0.001`; num_steps=20 (serve_b1k defaults)",
         "SYNTHETIC", "fig_time_schedule")


def fig_chunk_timeline(save, stamp):
    """Schematic of 30-action chunks: 26 executed (compressed to 20 env steps), 4 kept for inpainting."""
    fig, ax = plt.subplots(figsize=(11, 3.2))
    for c in range(3):
        y = 2 - c
        x0 = 20 * c
        ax.add_patch(plt.Rectangle((x0, y - 0.35), 20, 0.7, color=SERIES[0], ec=INK["surface"], lw=2))
        ax.text(x0 + 10, y, "actions 0–25 → 20 env steps", ha="center", va="center",
                fontsize=8, color="white")
        ax.add_patch(plt.Rectangle((x0 + 20, y - 0.35), 4 * 20 / 26, 0.7, color=SERIES[1], ec=INK["surface"], lw=2))
        ax.text(x0 + 20 + 1.6, y + 0.5, "26–29: kept", fontsize=7.5, color=INK["secondary"], ha="center")
        if c < 2:
            ax.annotate("", xy=(x0 + 20.2, y - 1 + 0.37), xytext=(x0 + 21.4, y - 0.37),
                        arrowprops=dict(arrowstyle="->", color=SERIES[1], lw=1.5))
            ax.text(x0 + 22.5, y - 0.55, "inpainted into\nthe next call", fontsize=7.5, color=INK["secondary"])
    ax.set_xlim(-1, 66); ax.set_ylim(-0.6, 2.9)
    ax.set_yticks([2, 1, 0], ["model call 1", "model call 2", "model call 3"])
    ax.set_xlabel("environment step (30 Hz). One model call every 20 steps, about 0.67 s")
    ax.set_xticks(range(0, 61, 10))
    ax.plot([], [], "s", color=SERIES[0], label="executed (26 actions, sped up ×1.3)")
    ax.plot([], [], "s", color=SERIES[1], label="not executed: conditions the next chunk")
    ax.legend(loc="upper right", frameon=False, fontsize=8, ncol=2, bbox_to_anchor=(1, 1.12))
    stamp(ax, "SCHEMATIC")
    save(fig, "chunk_execution_timeline",
         "Each model call predicts 30 actions. The first 26 are resampled into 20 env steps and executed. "
         "The last 4 are not executed; they are passed to the next call as a fixed prefix (inpainting).",
         "Three staggered horizontal bars, each 20 steps long, offset by 20 steps, with a short orange tail and an arrow "
         "from each tail to the next bar.",
         "serve_b1k defaults: actions_to_execute=26, actions_to_keep=4, execute_in_n_steps=20 (claims C-CMP-*)",
         "SCHEMATIC", "fig_chunk_timeline")


def fig_noise_samples(save, stamp):
    """Independent vs correlated noise for one action dimension over the 30-step horizon (REAL covariance)."""
    ns = norm_stats()["actions"]
    L = np.asarray(ns["action_correlation_cholesky"])
    D = 32  # stored 960x960 = 30 timesteps x 32 padded dims, time-major [t*32+d] (see fig_real_correlation)
    rng = np.random.default_rng(3)
    z = rng.standard_normal((6, L.shape[0]))
    corr = z @ L.T
    dim = 15  # right arm joint 1
    fig, axes = plt.subplots(1, 2, figsize=(10, 3), sharey=True)
    idx = np.arange(30) * D + dim
    for k in range(6):
        axes[0].plot(z[k, idx], color=SERIES[k], lw=1.5)
        axes[1].plot(corr[k, idx], color=SERIES[k], lw=1.5)
    axes[0].set_title("independent N(0, I): jagged", fontsize=10)
    axes[1].set_title("correlated L·z (real Σ): smooth, action-like", fontsize=10)
    for ax in axes:
        ax.set_xlabel("chunk timestep (0–29)")
    axes[0].set_ylabel(f"noise value, dim {dim}")
    stamp(axes[1], "REAL")
    save(fig, "noise_samples_indep_vs_corr",
         "Six noise draws for one action dimension (both panels have unit variance per entry). Independent noise jumps every "
         "step. In noise shaped by the real "
         "action correlation (960×960 stored, checkpoint 2) each draw picks a level and drifts smoothly from it, as real actions do. The flow starts from this noise.",
         "Two line charts with four lines each. Left lines zig-zag randomly; right lines are smooth slow curves.",
         "norm_stats.json action_correlation_cholesky (checkpoint 2, claim C-NOISE-*); layout time-major [t*32+d]",
         "REAL", "fig_noise_samples")


def fig_stage_labels_vs_skills(save, stamp):
    """Equal-time stage labels used for training vs the human skill annotation of the same real episode."""
    from behavior_course.robotics.r1pro import TASK_NUM_STAGES
    from behavior_course.system2.tracker import stage_label
    sk = skills()
    T = sk[-1][2]
    n = TASK_NUM_STAGES[40]  # make_microwave_popcorn
    fr = np.arange(T)
    stg = np.array([stage_label(f / 30, T, n) for f in fr])
    fig, axes = plt.subplots(2, 1, figsize=(11, 2.9), sharex=True, gridspec_kw={"hspace": 0.6})
    ax = axes[0]
    for i, (name, a, b) in enumerate(sk):
        ax.add_patch(plt.Rectangle((a, 0), b - a, 1, color=SEQ_BLUE[2 + (i % 2) * 2], ec=INK["surface"], lw=2))
        ax.text((a + b) / 2, 0.5, name.replace(" ", "\n"), ha="center", va="center", fontsize=7,
                color="white" if i % 2 else INK["primary"])
    ax.set_ylim(0, 1); ax.set_yticks([]); ax.set_title("human skill annotation (REAL)", fontsize=9, loc="left")
    ax = axes[1]
    for s in range(n):
        m = np.where(stg == s)[0]
        ax.add_patch(plt.Rectangle((m[0], 0), len(m), 1, color=SEQ_BLUE[min(s, 6)], ec=INK["surface"], lw=2))
        ax.text(m.mean(), 0.5, f"stage {s}", ha="center", va="center", fontsize=7,
                color="white" if s >= 3 else INK["primary"])
    ax.set_ylim(0, 1); ax.set_yticks([])
    ax.set_title(f"training label: equal-time split into {n} stages (what the stage head learns)", fontsize=9, loc="left")
    ax.set_xlim(0, T); ax.set_xlabel("frame (30 fps)")
    stamp(ax, "REAL")
    save(fig, "stage_labels_vs_skills",
         "The same real popcorn demo, labelled two ways. The stage head is trained on equal-time slices, "
         "not on the human skill boundaries, so a 'stage' is a progress bucket, not a skill.",
         "Two stacked timelines over about 3,800 frames: top shows eight unevenly sized skill blocks; bottom shows equal-width stage blocks.",
         f"IliaLarchenko/behavior_224_rgb {EP} annotations; behavior_course.system2.tracker.stage_label", "REAL",
         "fig_stage_labels_vs_skills")


# ------------------------------------------------------------------ WHAT WE TRAIN ON (real data)
def fig_train_gallery(save, stamp):
    sk = skills()
    picks = [(name, (a + b) // 2) for name, a, b in sk]
    cams = ["head", "left_wrist", "right_wrist"]
    fig, axes = plt.subplots(3, len(picks), figsize=(1.6 * len(picks), 5.2), gridspec_kw={"wspace": 0.04, "hspace": 0.04})
    for r, cam in enumerate(cams):
        v = TRAIN / "videos" / "task-0040" / f"observation.images.rgb.{cam}" / f"{EP}.mp4"
        fr = video_frames(v, idx=[f for _, f in picks])
        for c in range(len(picks)):
            _imgrid(axes[r, c], fr[c], picks[c][0] + f"\nframe {picks[c][1]}" if r == 0 else None)
        axes[r, 0].set_ylabel(cam.replace("_", " "), fontsize=8)
    stamp(axes[-1, -1], "REAL")
    save(fig, "train_episode_gallery",
         "One real training demonstration (make_microwave_popcorn), shown through the three 224×224 cameras the "
         "policy receives. Each column is the middle of one annotated skill.",
         "A 3 by 8 grid of small photos: the head view walks to a microwave, opens it, picks a bag, places it, "
         "closes and starts it; the wrist views show grippers close-up.",
         f"HF IliaLarchenko/behavior_224_rgb, task-0040/{EP}", "REAL", "fig_train_gallery", ext="png")


def fig_train_actions(save, stamp):
    a, ts = train_actions()
    sk = skills()
    groups = list(GROUP_SLICES)
    fig, axes = plt.subplots(len(groups), 1, figsize=(11, 8.2), sharex=True, gridspec_kw={"hspace": 0.35})
    for ax, g in zip(axes, groups, strict=False):
        sl = GROUP_SLICES[g]
        for i, (_name, s0, s1) in enumerate(sk):
            if i % 2:
                ax.axvspan(s0, s1, color=INK["grid"], alpha=0.5, lw=0)
        for j in range(sl.start, sl.stop):
            ax.plot(a[:, j], color=GROUP_COLORS[g], lw=1, alpha=0.9 if sl.stop - sl.start == 1 else 0.75)
        ax.set_ylabel(g.replace("_", "\n"), fontsize=8, rotation=0, ha="right", va="center")
    for name, s0, s1 in sk:
        axes[0].text((s0 + s1) / 2, 1.04, name, transform=axes[0].get_xaxis_transform(), ha="center", fontsize=7,
                     color=INK["secondary"])
    axes[-1].set_xlabel("frame (30 fps)")
    stamp(axes[-1], "REAL")
    save(fig, "train_episode_actions",
         "All 23 action dimensions of the same real demo, grouped by body part. Shaded bands mark alternate skills. "
         "The base moves only during 'move to'; the grippers switch between open (+1) and closed (−1) around pick and place.",
         "Six stacked line charts sharing a frame axis: base velocities, torso, two 7-joint arms and two gripper "
         "traces, with skill names along the top.",
         f"HF IliaLarchenko/behavior_224_rgb, task-0040/{EP} parquet `action`", "REAL", "fig_train_actions")


def fig_action_ranges(save, stamp):
    from behavior_course.robotics.r1pro import action_table
    ns = norm_stats()["actions"]
    q01, q99, mu = (np.asarray(ns[k])[:23] for k in ("q01", "q99", "mean"))
    rows = action_table()
    fig, ax = plt.subplots(figsize=(7, 6.4))
    for r in rows:
        y = 22 - r.index
        ax.hlines(y, q01[r.index], q99[r.index], color=GROUP_COLORS[r.group], lw=6)
        ax.plot(mu[r.index], y, "o", ms=8, mfc=INK["surface"], mec=INK["primary"], mew=1.2)
    ax.set_yticks([22 - r.index for r in rows], [f"{r.index:>2} {r.name}" for r in rows], fontsize=7.5)
    ax.set_xlabel("model-space action (base m/s, rad/s · joint Δrad · gripper ±1)")
    ax.axvline(0, color=INK["muted"], lw=0.8)
    for g, c in GROUP_COLORS.items():
        ax.plot([], [], "s", color=c, label=g.replace("_", " "))
    ax.plot([], [], "o", mfc=INK["surface"], mec=INK["primary"], label="mean")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    stamp(ax, "REAL")
    save(fig, "action_ranges_q01_q99",
         "What the model was trained to output: the 1st–99th percentile range of each action dimension over the training "
         "set, in the model's action space. Torso and arm joints are deltas from the current joint state; base velocities "
         "and grippers are absolute. These ranges map actions to [−1, 1] (checkpoint 2 normalisation stats).",
         "Horizontal range bars for 23 action dimensions, coloured by body part, each with a hollow dot at the mean.",
         "data/samples/norm_stats_ckpt2/norm_stats.json actions.q01/q99/mean (claim C-NORM-*)", "REAL", "fig_action_ranges")


# ------------------------------------------------------------------ WHAT COMES OUT (real rollouts)
def _first_good_frame(video, start, maxlook=60):
    fr = video_frames(video, idx=list(range(start, start + maxlook)), crop=HEAD_CROP, size=224)
    s = sky_fraction(fr)
    k = int(np.argmin(s))
    return fr[k], start + k, s[k]


def fig_train_vs_sim(save, stamp):
    eps = [e for e in episode_videos() if "popcorn" in e[0]]
    if not eps:
        return
    _, _, sim_v = eps[0]
    train_head = video_frames(TRAIN / "videos" / "task-0040" / "observation.images.rgb.head" / f"{EP}.mp4", idx=[0, 1500])
    simf = video_frames(sim_v, idx=[0, 1500])
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.6), gridspec_kw={"wspace": 0.05, "hspace": 0.18})
    _imgrid(axes[0, 0], train_head[0], "training demo · head · frame 0")
    _imgrid(axes[0, 1], simf[0][:, 224:], "our simulator · head · step 0")
    _imgrid(axes[0, 2], simf[0][:, :224], "our simulator · wrists · step 0")
    _imgrid(axes[1, 0], train_head[1], "training demo · head · frame 1500")
    _imgrid(axes[1, 1], simf[1][:, 224:], "our simulator · head · step 1500")
    _imgrid(axes[1, 2], simf[1][:, :224], "our simulator · wrists · step 1500")
    stamp(axes[1, 2], "REAL")
    save(fig, "train_vs_sim_cameras",
         "Training demo vs our simulator on make_microwave_popcorn. At step 0 the simulator renders the kitchen "
         "normally. Later, the scene geometry is often missing (sky shows through) while the robot itself still renders. "
         "See the render-dropout figure.",
         "Two rows of three images: a training kitchen view, our simulator's view of a similar kitchen, and its wrist views.",
         f"training: {EP}; simulator: {sim_v.relative_to(ROOT)}", "REAL", "fig_train_vs_sim", ext="png")


def fig_render_dropout(save, stamp):
    eps = episode_videos()
    ctrl = sorted((ROOT / "simulator" / "smoke").glob("out*/*/zero_action.mp4"))
    if not eps:
        return
    rows = [(lab, video_frames(v, crop=HEAD_CROP, size=64)) for lab, _, v in eps]
    for c in ctrl:
        try:
            rows.append((f"zero-action control ({c.parent.name})", video_frames(c, crop=HEAD_CROP, size=64)))
        except subprocess.CalledProcessError:  # e.g. truncated video of a crashed diagnostic run
            print(f"skip unreadable control video {c}")
    fig, axes = plt.subplots(len(rows) + 1, 1, figsize=(11, 1.5 * len(rows) + 2.6),
                             gridspec_kw={"height_ratios": [1.6] + [1] * len(rows), "hspace": 0.7})
    # first episode with a 12-frame window that starts clean and contains a dropout run and a recovery
    for (lab0, _, v0), (_, fr0) in zip(eps, rows, strict=False):  # noqa: B007 (used after the loop)
        d0 = sky_fraction(fr0) >= 0.4
        st = next((i for i in range(200, len(d0) - 12) if not d0[i] and d0[i + 3:i + 9].all() and not d0[i + 11]), None)
        if st is not None:
            break
    else:
        return
    strip = video_frames(v0, idx=list(range(st, st + 12)), crop=HEAD_CROP, size=112)
    axes[0].imshow(np.concatenate(list(strip), axis=1)); axes[0].set_xticks([]); axes[0].set_yticks([])
    axes[0].set_title(f"{lab0}: 12 consecutive head-camera frames (steps {st}–{st + 11}, 0.4 s). The view barely "
                      "changes, but walls and floor vanish and come back", fontsize=9, loc="left")
    for ax, (lab, fr) in zip(axes[1:], rows, strict=False):
        s = sky_fraction(fr)
        drop = s >= 0.4
        k = 30
        rate = np.convolve(drop, np.ones(k) / k, mode="same")
        ax.fill_between(np.arange(len(rate)), rate, color=SERIES[1], lw=0)
        ax.set_ylim(0, 1); ax.set_xlim(0, max(len(rate), 300)); ax.set_yticks([0, 0.5, 1])
        ax.set_title(f"{lab}: {drop.mean():.0%} of frames are dropouts", fontsize=9, loc="left")
        ax.set_ylabel("dropout\nrate (1 s)", fontsize=7.5)
    axes[-1].set_xlabel("env step (30 Hz)")
    stamp(axes[-1], "REAL")
    save(fig, "render_dropout",
         "Root cause of the q = 0 rollouts. In every policy-controlled episode about half of the head-camera frames "
         "are missing the scene geometry, so the policy is blind half of the time. The zero-action controls ran "
         "without the policy server sharing the GPU.",
         "Top: a strip of 12 consecutive camera frames alternating between a living room and plain sky. Below: "
         "area charts of the rolling dropout rate for each episode, around 0.5 throughout, and near 0 for the controls.",
         "experiments/results/rollout_*official*/eval/videos; scripts/diagnostics/render_dropout.py (sky>=40% rule)",
         "REAL", "fig_render_dropout", ext="png")


STAGE_RE = re.compile(r"(Stage advanced|Stage skipped|Stage went back): (\d+) → (\d+) \(task (\d+), step (\d+)\)")
TOTAL_RE = re.compile(r"Stage: \d+/(\d+)")


def fig_stage_traces(save, stamp):
    eps = episode_videos()
    if not eps:
        return
    fig, axes = plt.subplots(len(eps), 1, figsize=(11, 2.0 * len(eps) + 0.6), squeeze=False, gridspec_kw={"hspace": 0.8})
    for ax, (lab, run, v) in zip(axes[:, 0], eps, strict=False):
        log = (run / "policy_server.log").read_text(errors="ignore")
        # one log may hold several episodes; keep the one matching this video (order of 'Policy reset')
        n_steps = int(subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_entries",
                                      "stream=nb_read_packets", "-of", "csv=p=0", str(v)], capture_output=True, text=True).stdout)
        ev = [(int(m[4]), int(m[2]), m[0]) for m in STAGE_RE.findall(log)]
        cut = next((i for i in range(1, len(ev)) if ev[i][0] < ev[i - 1][0]), len(ev))  # next episode starts
        ev = [e for e in ev[:cut] if e[0] <= n_steps]
        tot = TOTAL_RE.search(log)
        mx = int(tot.group(1)) if tot else 1
        xs, ys, s = [0], [0], 0
        for step, new, _kind in ev:
            xs += [step, step]; ys += [s, new]; s = new
        xs.append(n_steps); ys.append(s)
        ax.plot(xs, ys, color=SERIES[0], lw=2)
        ax.axhline(mx, color=INK["muted"], lw=1, ls="--")
        ax.text(n_steps, mx, f" final stage {mx}", va="center", fontsize=7.5, color=INK["secondary"])
        ax.set_ylim(-0.3, mx + 0.5); ax.set_xlim(0, n_steps * 1.12); ax.set_yticks(range(mx + 1))
        ax.set_title(f"{lab}: {len(ev)} stage changes; the tracker never gets past stage {max(ys)}", fontsize=9, loc="left")
        ax.set_ylabel("tracked stage", fontsize=8)
    axes[-1, 0].set_xlabel("env step (30 Hz)")
    stamp(axes[-1, 0], "REAL")
    save(fig, "rollout_stage_traces",
         "Tracked task stage over each real episode, parsed from the policy server log. With half the frames blind, "
         "the stage head flips between stages 0 and 1 and the tracker keeps rolling back.",
         "Step-function line charts, one per episode, oscillating between stage 0 and 1 and far below a dashed final-stage line.",
         "experiments/results/rollout_*official*/policy_server.log ('Stage advanced/went back' lines)", "REAL",
         "fig_stage_traces")


def fig_filmstrips(save, stamp):
    eps = episode_videos()
    if not eps:
        return
    n = 8
    fig, axes = plt.subplots(len(eps), n, figsize=(1.45 * n, 1.75 * len(eps) + 0.3), squeeze=False,
                             gridspec_kw={"wspace": 0.04, "hspace": 0.35})
    for r, (lab, _run, v) in enumerate(eps):
        total = int(subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_entries",
                                    "stream=nb_read_packets", "-of", "csv=p=0", str(v)], capture_output=True, text=True).stdout)
        idx = np.linspace(0, total - 1, n).astype(int).tolist()
        fr = video_frames(v, idx=idx, crop=HEAD_CROP, size=160)
        s = sky_fraction(fr)
        for c in range(n):
            _imgrid(axes[r, c], fr[c], f"{idx[c] / 30:.0f} s" + (" · dropout" if s[c] >= 0.4 else ""))
        axes[r, 0].set_ylabel(lab.replace("_", "\n"), fontsize=7.5)
    stamp(axes[-1, -1], "REAL")
    save(fig, "rollout_filmstrips",
         "Head camera at 8 evenly spaced moments of each real episode. Frames marked 'dropout' are missing the "
         "scene geometry (render fault), not a robot fall.",
         "Rows of eight small camera frames per episode; some show rooms, others show plain sky with floating objects.",
         "experiments/results/rollout_*official*/eval/videos", "REAL", "fig_filmstrips", ext="png")


def fig_vram(save, stamp):
    runs = [r for r in sorted(RESULTS.glob("rollout_*")) if (r / "vram_samples.json").exists() and "diag" not in r.name]
    if not runs:
        return
    fig, ax = plt.subplots(figsize=(9, 3.4))
    for i, r in enumerate(runs[:6]):
        d = np.array(json.loads((r / "vram_samples.json").read_text()))
        t = (d[:, 0] - d[0, 0]) / 60
        ax.plot(t, d[:, 1] / 1024, color=SERIES[i], lw=1.5, label=r.name.replace("rollout_", "")[:40])
    ax.axhline(16, color=INK["primary"], lw=1, ls="--")
    ax.text(0.2, 16.15, "16 GB card limit", fontsize=8, color=INK["secondary"])
    ax.set_ylim(0, 17); ax.set_xlabel("minutes since launch"); ax.set_ylabel("GPU memory used (GB)")
    ax.legend(frameon=False, fontsize=7, loc="center right")
    stamp(ax, "REAL")
    save(fig, "rollout_vram",
         "GPU memory during each rollout. The policy server takes about 6.8 GB, then Isaac Sim fills the card to about "
         "15.8 of 16 GB, leaving almost no headroom for the renderer.",
         "Line chart of GPU memory over minutes for each run, climbing in steps to just under a dashed 16 GB line.",
         "experiments/results/rollout_*/vram_samples.json (nvidia-smi every 5 s)", "REAL", "fig_vram")


# ------------------------------------------------------------------ LIBERO warm-up (base pi0.5, NOT PiBehavior)
LIBERO_SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
LIBERO_PUBLISHED = {"libero_spatial": 0.988, "libero_object": 0.982, "libero_goal": 0.980, "libero_10": 0.924}


def libero_runs(min_trials=10):
    """Latest complete run per suite with >= min_trials per task."""
    out = {}
    for r in sorted(RESULTS.glob("libero_*")):
        cfg = json.loads((r / "config.json").read_text())
        if cfg.get("trials_per_task", 0) < min_trials or not (r / "summary.json").exists():
            continue
        out[cfg["suite"]] = r
    return out


def fig_libero_results(save, stamp):
    from behavior_course.metrics.scores import wilson_ci
    runs = libero_runs()
    if not runs:
        return
    suites = [s for s in LIBERO_SUITES if s in runs]
    fig, ax = plt.subplots(figsize=(8, 3.3))
    for i, s in enumerate(suites):
        sm = json.loads((runs[s] / "summary.json").read_text())
        k, n = sm["successes"], sm["episodes"]
        lo, hi = wilson_ci(k, n)
        y = len(suites) - 1 - i
        ax.hlines(y, lo, hi, color=SEQ_BLUE[2], lw=6)
        ax.plot(k / n, y, "o", ms=9, color=SERIES[0])
        ax.plot(LIBERO_PUBLISHED[s], y, "|", ms=18, mew=2.5, color=INK["primary"])
        ax.text(1.005, y, f"  {k}/{n} = {k / n:.0%}", va="center", fontsize=8.5, color=INK["secondary"])
    ax.set_yticks(range(len(suites)), [s.replace("libero_", "LIBERO-") for s in reversed(suites)])
    ax.set_xlim(0.5, 1.0); ax.set_xlabel("episode success rate")
    ax.plot([], [], "o", color=SERIES[0], label="ours (dot) with 95% Wilson interval (bar)")
    ax.plot([], [], "|", ms=12, mew=2.5, color=INK["primary"], label="published by openpi (50 trials/task)")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    stamp(ax, "REAL")
    save(fig, "libero_results",
         "Warm-up on an easy benchmark: openpi's pi05_libero checkpoint, evaluated locally (10 trials per task). "
         "This is the base pi0.5 family, NOT the winning BEHAVIOR model. Ticks are the published success rates.",
         "Horizontal interval chart: for each LIBERO suite a dot for our success rate, a bar for its 95% interval and a tick "
         "for the published rate, all between 0.9 and 1.0.",
         "experiments/results/libero_*/summary.json (historical/commands/run_libero.py); published: openpi examples/libero/README.md",
         "REAL", "fig_libero_results")


def fig_libero_filmstrips(save, stamp):
    runs = libero_runs()
    if not runs:
        return
    suites = [s for s in LIBERO_SUITES if s in runs]
    n = 6
    fig, axes = plt.subplots(len(suites), n, figsize=(1.5 * n, 1.85 * len(suites)), squeeze=False,
                             gridspec_kw={"wspace": 0.03, "hspace": 0.45})
    for r, s in enumerate(suites):
        vids = sorted((runs[s] / "videos").glob("*_success.mp4")) or sorted((runs[s] / "videos").glob("*.mp4"))
        v = vids[0]
        total = int(subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_entries",
                                    "stream=nb_read_packets", "-of", "csv=p=0", str(v)], capture_output=True, text=True).stdout)
        idx = np.linspace(0, total - 1, n).astype(int).tolist()
        fr = video_frames(v, idx=idx)
        for c in range(n):
            _imgrid(axes[r, c], fr[c], f"{idx[c] / 10:.1f} s")
        task = v.stem.replace("rollout_", "").rsplit("_", 1)[0].replace("_", " ")
        axes[r, 0].set_ylabel(s.replace("libero_", ""), fontsize=8)
        axes[r, 0].text(0, 1.32, f"“{task}”", transform=axes[r, 0].transAxes, fontsize=7.5, color=INK["secondary"])
    stamp(axes[-1, -1], "REAL")
    save(fig, "libero_filmstrips",
         "One successful LIBERO episode per suite (third-person camera, 10 fps), with the instruction the model received.",
         "Four rows of six small frames: a robot arm picking and placing objects on a table, one row per suite.",
         "experiments/results/libero_*/videos", "REAL", "fig_libero_filmstrips", ext="png")


# ------------------------------------------------------------------ Phase 2 (LeRobot / LIBERO)
def fig_libero_chunk_correlation(save, stamp):
    f = ROOT / "experiments/lerobot/assets/libero_chunk_corr.npy"
    if not f.exists():
        return
    from behavior_course.viz import diverging_cmap
    C = np.load(f)
    D = 7
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), gridspec_kw={"wspace": 0.35})
    im = axes[0].imshow(C, cmap=diverging_cmap(), vmin=-1, vmax=1, interpolation="nearest")
    axes[0].set_title("350 × 350 correlation (50 steps × 7 dims, time-major)", fontsize=9)
    axes[0].set_xlabel("index t·7 + d"); axes[0].set_ylabel("index t·7 + d")
    fig.colorbar(im, ax=axes[0], fraction=0.046)
    names = ["Δx", "Δy", "Δz", "Δroll", "Δpitch", "Δyaw", "gripper"]
    for d in range(D):
        axes[1].plot(range(50), [C[d, k * D + d] for k in range(50)], color=SERIES[d % 6],
                     lw=2, ls="--" if d == 6 else "-", label=names[d])
    axes[1].set_xlabel("time lag k (steps at 10 fps)"); axes[1].set_ylabel("corr(a[0,d], a[k,d])")
    axes[1].set_title("Strong short-range correlation, decaying within ~1–2 s", fontsize=9)
    axes[1].legend(fontsize=7.5, frameon=False, ncol=2)
    stamp(axes[1], "REAL")
    save(fig, "libero_chunk_correlation",
         "The correlation structure behind PiBehavior's correlated noise, measured on LIBERO: 20,000 normalised "
         "50-step action chunks. Adjacent steps are almost identical (correlation 0.97–0.99), so iid noise is unlike real "
         "chunks. Correlation decays within about 1–2 s, and the position deltas turn negative near a 30-step lag "
         "(reach out, then come back).",
         "Left: a 350 by 350 heatmap with diagonal banding. Right: seven curves starting at 1; most fall to near zero "
         "by lag 20–30, the x, z and pitch deltas dip below zero around lag 30, and yaw and gripper decay slowest.",
         "experiments/lerobot/prepare_assets.py on HuggingFaceVLA/libero (normalised with dataset mean/std)",
         "REAL", "fig_libero_chunk_correlation")


def fig_vla_anatomy_runs(save, stamp):
    runs = ["C1 (=A3)", "C2", "C3", "C4", "C5", "C6 stage 1", "C6 stage 2"]
    blocks = ["vision encoder\n86.4M", "connector\n11.8M", "language model\n251.9M", "action expert\n98.2M"]
    # 2 = trained from web init, 1 = frozen, 3 = random init + trained, 0 = absent / not used
    M = [[1, 1, 1, 2], [2, 2, 1, 2], [1, 2, 2, 2], [2, 2, 2, 2], [3, 3, 3, 2], [2, 2, 2, 0], [1, 1, 1, 2]]
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    col = {1: INK["surface"], 2: SERIES[0], 3: SERIES[1], 0: INK["grid"]}
    for i, row in enumerate(M):
        for j, v in enumerate(row):
            ax.add_patch(plt.Rectangle((j, len(M) - 1 - i), 0.92, 0.8, facecolor=col[v],
                                       edgecolor=INK["muted"] if v == 1 else col[v], lw=1.2))
            txt = {1: "frozen", 2: "trained", 3: "random init\n+ trained", 0: "not used"}[v]
            ax.text(j + 0.46, len(M) - 1 - i + 0.4, txt, ha="center", va="center", fontsize=7.5,
                    color="white" if v in (2, 3) else INK["secondary"])
    ax.set_xlim(-0.05, 4); ax.set_ylim(-0.1, len(M))
    ax.set_xticks([j + 0.46 for j in range(4)], [b.replace("\\n", "\n") for b in blocks], fontsize=8)
    ax.set_yticks([len(M) - 1 - i + 0.4 for i in range(len(M))], runs, fontsize=8.5)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.xaxis.tick_top()
    stamp(ax, "SCHEMATIC")
    save(fig, "vla_anatomy_runs",
         "What each anatomy run trains. Block sizes were measured on lerobot/smolvla_base. C6 first adapts the VLM "
         "without any action head (auxiliary targets), then freezes it and trains only the action expert.",
         "Grid of seven runs by four blocks; blue cells are trained, white cells frozen, orange cells random-initialised "
         "and trained, grey not used.",
         "SmolVLA smolvlm_with_expert.set_requires_grad; experiments/lerobot/train_variant.py; run.py registry",
         "SCHEMATIC", "fig_vla_anatomy_runs")


ALL = [fig_flow_snapshots, fig_time_schedule, fig_chunk_timeline, fig_noise_samples, fig_stage_labels_vs_skills,
       fig_train_gallery, fig_train_actions, fig_action_ranges,
       fig_train_vs_sim, fig_render_dropout, fig_stage_traces, fig_filmstrips, fig_vram,
       fig_libero_results, fig_libero_filmstrips, fig_libero_chunk_correlation, fig_vla_anatomy_runs]
