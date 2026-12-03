"""Show the reader what a training run did: one call after any run of experiments/lerobot/run.py.

    from behavior_course.viz.runs import show_run
    show_run("experiments/results/phase2/A3_20261128T210128Z")                       # one run
    show_run(run_folder, baseline="experiments/results/phase2/A3_20261128T210128Z")  # against a baseline

It draws, from the files the run left behind (see AGENTS.md, "Rule: after every training run"):
  1. the training loss against step (train.log);
  2. success per suite with 95% Wilson intervals, and the paired difference against the baseline if given;
  3. successes per task, run against baseline;
  4. rollouts picked by a stated rule (a success and a failure per suite; with a baseline, an episode the baseline
     solved and this run failed), as frame strips, and as playable videos when the page can play them.

Checkpoints and videos are not in git, so a fresh clone has numbers but no videos: the rollout part says so and
skips. Everything uses the book's plot template and validated colour order (behavior_course.viz).
"""
from __future__ import annotations

import base64
import json
import re
import subprocess
from io import BytesIO
from pathlib import Path

import pandas as pd

from behavior_course.metrics.phase2 import episode_outcomes, paired_outcomes, wilson_ci
from behavior_course.viz import SERIES, plotly_template

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def _suites(folder: Path, suffix: str = "") -> list[str]:
    """The run's evaluated suites. Re-evaluations are folders eval_<suite><suffix> (e.g. "_noinpaint", or "_k10_e"
    for the GeCO runs); only the ones with the requested suffix count, reported under the plain suite name."""
    names = [p.parent.name.removeprefix("eval_") for p in sorted(Path(folder).glob("eval_*/eval_info.json"))]
    return [n.removesuffix(suffix) for n in names if (n.endswith(suffix) if suffix else True)
            and n.removesuffix(suffix) in SUITES]


def outcomes(folder: Path, suffix: str = "") -> pd.DataFrame:
    """episode_outcomes for the evaluations with this suffix, suites renamed to the plain suite name."""
    o = episode_outcomes(folder)
    o = o[o.suite.isin([s + suffix for s in SUITES])].copy()
    o["suite"] = o.suite.str.removesuffix(suffix) if suffix else o.suite
    return o.reset_index(drop=True)


def loss_curve(folder: Path) -> pd.DataFrame:
    """Training loss per logged step. LeRobot logs every 50 steps as "step:5K smpl:80K ... loss:0.386": the step is
    rounded to thousands, but the sample count is absolute, so step = samples / batch size. A run resumed after a crash
    replays the steps since its last checkpoint; the replayed stretch replaces the earlier one."""
    folder = Path(folder)
    text = (folder / "train.log").read_text(errors="replace").replace("\r", "\n")
    batch = 16
    if (folder / "run.json").exists():
        cmd = " ".join(" ".join(c) for c in json.loads((folder / "run.json").read_text()).get("commands", {}).values())
        m = re.search(r"--batch_size=(\d+)", cmd)
        batch = int(m.group(1)) if m else batch
    pts: list[tuple[float, float]] = []
    for m in re.finditer(r"smpl:([\d.]+)([KM]?) .*?loss:([\d.]+)", text):
        step = float(m.group(1)) * {"": 1, "K": 1e3, "M": 1e6}[m.group(2)] / batch
        while pts and pts[-1][0] >= step:  # a resume restarted from an earlier checkpoint
            pts.pop()
        pts.append((step, float(m.group(3))))
    return pd.DataFrame(pts, columns=["step", "loss"])


def fig_loss(folder: Path, baseline: Path | None = None):
    import plotly.graph_objects as go
    fig = go.Figure()
    for f, name, col in ((folder, Path(folder).name.split("_2")[0], SERIES[1]),
                         (baseline, "baseline", SERIES[0])):
        if f is None or not (Path(f) / "train.log").exists():
            continue
        d = loss_curve(f)
        if len(d):
            smooth = d.loss.rolling(10, min_periods=1).mean()
            fig.add_trace(go.Scatter(x=d.step, y=d.loss, mode="lines", line=dict(color=col, width=1), opacity=0.3,
                                     showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=d.step, y=smooth, mode="lines", name=name, line=dict(color=col, width=2),
                                     hovertemplate="step %{x}: loss %{y:.3f}<extra></extra>"))
    fig.update_layout(height=320, xaxis_title="training step", yaxis_title="loss (10-point moving average)",
                      margin=dict(l=10, r=10, t=20, b=40), legend=dict(orientation="h", y=1.12))
    return fig


def success_table(folder: Path, baseline: Path | None = None, suffix: str = "", baseline_suffix: str = "") -> pd.DataFrame:
    rows = []
    out = outcomes(folder, suffix)
    pv = paired_outcomes(out, outcomes(baseline, baseline_suffix)) if baseline is not None else None
    for suite in _suites(folder, suffix):
        g = out[out.suite == suite]
        k, n = int(g.success.sum()), len(g)
        lo, hi = wilson_ci(k, n)
        row = {"suite": suite, "success": f"{k}/{n}", "95% interval": f"[{100 * lo:.0f}%, {100 * hi:.0f}%]"}
        if pv is not None and suite in set(pv.suite):
            r = pv[pv.suite == suite].iloc[0]
            row["vs baseline (paired)"] = f"{100 * r['diff']:+.0f} pts [{100 * r.ci95_low:+.0f}, {100 * r.ci95_high:+.0f}]"
        rows.append(row)
    return pd.DataFrame(rows)


def fig_tasks(folder: Path, baseline: Path | None = None, suffix: str = "", baseline_suffix: str = ""):
    """Successes per task: grouped bars per suite, run against baseline."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    suites = _suites(folder, suffix)
    fig = make_subplots(rows=1, cols=len(suites), subplot_titles=suites, shared_yaxes=True)
    for j, suite in enumerate(suites, start=1):
        for f, sfx, name, col in ((baseline, baseline_suffix, "baseline", SERIES[0]),
                                  (folder, suffix, "this run", SERIES[1])):
            if f is None:
                continue
            o = outcomes(f, sfx)
            o = o[o.suite == suite].groupby("task_id").success.sum()
            fig.add_trace(go.Bar(x=[f"task {t}" for t in o.index], y=o.values, name=name, marker_color=col,
                                 showlegend=j == 1, legendgroup=name,
                                 hovertemplate="%{x}: %{y} successes<extra>" + name + "</extra>"), row=1, col=j)
    fig.update_layout(barmode="group", height=360, margin=dict(l=10, r=10, t=40, b=90),
                      legend=dict(orientation="h", yanchor="top", y=-0.28, x=0))
    fig.update_yaxes(range=[0, 10], title_text="successes / 10", col=1)
    return fig


def _video(folder: Path, suite: str, task: int, episode: int, suffix: str = "") -> Path | None:
    ev = Path(folder) / f"eval_{suite}{suffix}"
    info = json.loads((ev / "eval_info.json").read_text())["per_task"]
    for t in info:
        if t["task_id"] == task and t["metrics"].get("video_paths"):
            v = ev / "videos" / Path(*Path(t["metrics"]["video_paths"][episode]).parts[-2:])
            return v if v.exists() else None
    return None


def frame_strip(video: Path, n: int = 6):
    """n evenly spaced frames of a rollout video, side by side (needs ffmpeg). Returns a PIL image or None."""
    from PIL import Image
    try:
        dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                    str(video)], capture_output=True, text=True, check=True).stdout)
    except (OSError, ValueError, subprocess.CalledProcessError):
        return None
    ims = []
    for i in range(n):
        png = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{dur * (i + 0.5) / n:.2f}", "-i", str(video),
                              "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"], capture_output=True).stdout
        if png:
            ims.append(Image.open(BytesIO(png)).convert("RGB"))
    if not ims:
        return None
    strip = Image.new("RGB", (sum(i.width for i in ims) + 4 * (len(ims) - 1), ims[0].height), "white")
    x = 0
    for im in ims:
        strip.paste(im, (x, 0))
        x += im.width + 4
    return strip


def pick_rollouts(folder: Path, baseline: Path | None = None, suffix: str = "", baseline_suffix: str = "") -> list[dict]:
    """Episodes chosen by rule, never by eye, all distinct: per suite the first episode the baseline solved and this
    run failed (same starting scene; only with a baseline), then the first success and the first other failure."""
    out = outcomes(folder, suffix)
    base = outcomes(baseline, baseline_suffix) if baseline is not None else None
    picks, seen = [], set()

    def add(suite, r, label):
        key = (suite, int(r.task_id), int(r.episode))
        if key not in seen:
            seen.add(key)
            picks.append({"suite": suite, "task": key[1], "episode": key[2], "label": label})
            return True
        return False

    for suite in _suites(folder, suffix):
        g = out[out.suite == suite].sort_values(["task_id", "episode"])
        if base is not None:
            m = g.merge(base[base.suite == suite], on=["suite", "task_id", "episode"], suffixes=("", "_b"))
            for _, r in m[(~m.success) & m.success_b].iterrows():
                if add(suite, r, "the baseline solved this scene, this run did not"):
                    break
        for want, label in ((True, "a success"), (False, "a failure")):
            for _, r in g[g.success == want].iterrows():
                if add(suite, r, label):
                    break
    return picks


def latest(run: str, seed: int = 1000) -> Path | None:
    """The newest finished (non-smoke) folder of a run with this seed, e.g. latest("A3"); None if there is none."""
    from behavior_course.metrics.phase2 import PHASE2, phase2_table
    t = phase2_table()
    t = t[(t.run == run) & (t.seed == seed)] if len(t) else t
    return PHASE2 / t.folder.iloc[-1] if len(t) else None


def show_run(folder, baseline=None, rollouts: bool = True, play: bool = True, n_frames: int = 6, suffix: str = "",
             baseline_suffix: str = ""):
    """Display everything above in a notebook. rollouts: show the rule-picked episodes as frame strips; play: also
    embed each as a playable video (about 150 KB each; leave off in rendered book pages). suffix / baseline_suffix
    select re-evaluations (eval_<suite><suffix>, e.g. "_k10_e" for GeCO with App. E step sizes). Returns the success
    table."""
    from IPython.display import HTML, Markdown, display
    folder = Path(folder)
    baseline = Path(baseline) if baseline is not None else None
    plotly_template()
    meta = json.loads((folder / "run.json").read_text()) if (folder / "run.json").exists() else {}
    display(Markdown(f"### {meta.get('run', folder.name)}: {meta.get('title', '')}\n"
                     f"{meta.get('steps', '?')} training steps, seed {meta.get('seed', '?')}."))
    if (folder / "train.log").exists():
        fig_loss(folder, baseline).show()
    tab = success_table(folder, baseline, suffix, baseline_suffix)
    display(tab)
    if _suites(folder, suffix):
        fig_tasks(folder, baseline, suffix, baseline_suffix).show()
    if not rollouts:
        return tab
    shown = 0
    for p in pick_rollouts(folder, baseline, suffix, baseline_suffix):
        v = _video(folder, p["suite"], p["task"], p["episode"], suffix)
        if v is None:
            continue
        display(Markdown(f"**{p['suite']}, task {p['task']}, episode {p['episode']}: {p['label']}.**"))
        strip = frame_strip(v, n_frames)
        if strip is not None:
            display(strip)
        if play:
            b64 = base64.b64encode(v.read_bytes()).decode()
            display(HTML(f'<video controls muted loop playsinline width="256" src="data:video/mp4;base64,{b64}"></video>'))
        shown += 1
    if shown == 0:
        display(Markdown("*No rollout videos on this machine (they are not in git): run the evaluation, or copy the "
                         "run folder, to see the episodes.*"))
    return tab
