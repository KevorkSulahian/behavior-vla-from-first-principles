#!/usr/bin/env python3
"""Build a browsable page of every rollout of one GeCO evaluation (ID and OOD), for the hackathon Space.

  .venv/bin/python submissions/episode_gallery.py RUN_FOLDER SUFFIX OUT_DIR
  e.g. experiments/results/phase2/G2_20261201T214434Z _k10_e submissions/geco-space

Writes OUT_DIR/episodes.html and copies the videos to OUT_DIR/media/<suite>/. Each card: the rollout video (loaded
lazily), the task, success or failure, and the share of planning calls GeCO flagged at the threshold that keeps 90%
of in-distribution calls, with a sparkline of the score per call. Filters: suite, outcome, flagged or not.
"""
import html
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from behavior_course.metrics import geco as G


def episodes(folder: Path, suite: str, sfx: str):
    e = folder / f"eval_libero_{suite}{sfx}"
    _, eps = G.load_scores(e / "ood_scores.json")
    info = json.loads((e / "eval_info.json").read_text())["per_task"]
    desc = json.loads((e / "task_descriptions.json").read_text())
    rows = []
    for t in sorted(info, key=lambda t: t["task_id"]):
        m = t["metrics"]
        for k, (ok, vp) in enumerate(zip(m["successes"], m["video_paths"])):
            rows.append({"suite": suite, "task": t["task_id"], "episode": k, "success": bool(ok),
                         "text": desc.get(f"libero_{suite}_{t['task_id']}", ""),
                         "video": e / "videos" / Path(*Path(vp).parts[-2:])})
    # scores are in evaluation order, which is per_task order as LeRobot ran it
    order = [(t["task_id"], k) for t in info for k in range(len(t["metrics"]["successes"]))]
    by_key = {key: sc for key, sc in zip(order, eps)}
    for r in rows:
        r["scores"] = by_key[(r["task"], r["episode"])]
    return rows


def spark(v, thr, w=150, h=34):
    """Inline SVG sparkline of the per-call score, with the flag threshold as a dashed line."""
    v = np.asarray(v, float)
    top = max(float(v.max()), thr) * 1.1 or 1.0
    xs = np.linspace(2, w - 2, len(v)) if len(v) > 1 else np.array([w / 2])
    ys = h - 2 - (v / top) * (h - 4)
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    ty = h - 2 - (thr / top) * (h - 4)
    dots = "".join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="1.8" class="{"hi" if s > thr else "lo"}"/>'
                   for x, y, s in zip(xs, ys, v))
    return (f'<svg viewBox="0 0 {w} {h}" class="spark" role="img" aria-label="GeCO score per planning call">'
            f'<line x1="0" x2="{w}" y1="{ty:.1f}" y2="{ty:.1f}" class="thr"/><polyline points="{pts}"/>{dots}</svg>')


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>GeCO Rollout Gallery</title>
<style>
:root{--bg:#fbfaf7;--fg:#1d1d1b;--muted:#6b6a65;--card:#fff;--line:#e4e1da;--ok:#1baf7a;--bad:#c8553d;--acc:#2a78d6;--flag:#eb6834}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#161615;--fg:#e8e6e1;--muted:#9a978f;--card:#1f1e1c;--line:#34322e;--ok:#00a888;--bad:#e2775f;--acc:#338ced;--flag:#e76624}}
:root[data-theme="dark"]{--bg:#161615;--fg:#e8e6e1;--muted:#9a978f;--card:#1f1e1c;--line:#34322e;--ok:#00a888;--bad:#e2775f;--acc:#338ced;--flag:#e76624}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}
main{max-width:1180px;margin:0 auto;padding:24px 16px 60px}h1{font-size:1.5rem;margin:0 0 4px}.sub{color:var(--muted);margin:0 0 14px;max-width:820px}
.stats{display:flex;flex-wrap:wrap;gap:8px;margin:10px 0 14px}.stat{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:6px 10px;font-size:.85rem}.stat b{font-size:1.05rem}
.bar{position:sticky;top:0;z-index:2;background:var(--bg);padding:10px 0;display:flex;flex-wrap:wrap;gap:6px;border-bottom:1px solid var(--line)}
.bar button{font:inherit;font-size:.85rem;border:1px solid var(--line);background:var(--card);color:var(--fg);border-radius:6px;padding:4px 10px;cursor:pointer}
.bar button.on{border-color:var(--acc);color:var(--acc)}.bar .sep{width:12px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:12px;margin-top:14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden;display:flex;flex-direction:column}
.card video{width:100%;aspect-ratio:1;background:#000;display:block}.meta{padding:8px 10px;font-size:.82rem}
.task{font-weight:600;line-height:1.3;margin-bottom:4px}.tags{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:4px}
.tag{border-radius:999px;padding:1px 8px;font-size:.72rem;border:1px solid var(--line)}.tag.ok{color:var(--ok);border-color:var(--ok)}.tag.bad{color:var(--bad);border-color:var(--bad)}
.tag.fl{color:var(--flag);border-color:var(--flag)}.spark{width:100%;height:34px}.spark polyline{fill:none;stroke:var(--muted);stroke-width:1.2}
.spark .thr{stroke:var(--muted);stroke-dasharray:3 3;stroke-width:1}.spark .hi{fill:var(--flag)}.spark .lo{fill:var(--muted)}
.hide{display:none}a{color:var(--acc)}
</style></head><body><main>
<h1>Every rollout of the final GeCO policy</h1>
<p class="sub">__SUB__ <a href="index.html">Back to the report</a>.</p>
<div class="stats">__STATS__</div>
<div class="bar">
<button data-g="suite" data-v="all" class="on">Both suites</button><button data-g="suite" data-v="goal">ID: LIBERO-Goal</button><button data-g="suite" data-v="spatial">OOD: LIBERO-Spatial</button><span class="sep"></span>
<button data-g="out" data-v="all" class="on">Any outcome</button><button data-g="out" data-v="ok">Succeeded</button><button data-g="out" data-v="bad">Failed</button><span class="sep"></span>
<button data-g="flag" data-v="all" class="on">Flagged or not</button><button data-g="flag" data-v="yes">Flagged (>= 30% of calls)</button><button data-g="flag" data-v="no">Not flagged</button>
</div>
<div class="grid">__CARDS__</div></main>
<script>
const f={suite:"all",out:"all",flag:"all"};
document.querySelectorAll(".bar button").forEach(b=>b.onclick=()=>{document.querySelectorAll(`.bar button[data-g="${b.dataset.g}"]`).forEach(x=>x.classList.remove("on"));b.classList.add("on");f[b.dataset.g]=b.dataset.v;
document.querySelectorAll(".card").forEach(c=>{const ok=(f.suite=="all"||c.dataset.suite==f.suite)&&(f.out=="all"||c.dataset.out==f.out)&&(f.flag=="all"||c.dataset.flag==f.flag);c.classList.toggle("hide",!ok);});});
const io=new IntersectionObserver(es=>es.forEach(e=>{const v=e.target;if(e.isIntersecting){if(!v.src)v.src=v.dataset.src;v.play().catch(()=>{});}else v.pause();}),{rootMargin:"200px"});
document.querySelectorAll("video[data-src]").forEach(v=>io.observe(v));
</script></body></html>"""


def main():
    folder, sfx, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    d = G.detection_table(*[G.load_scores(folder / f"eval_libero_{s}{sfx}/ood_scores.json")[1] for s in ("goal", "spatial")],
                          n_boot=10)
    thr = d["threshold"]
    cards, rows = [], episodes(folder, "goal", sfx) + episodes(folder, "spatial", sfx)
    for r in rows:
        frac = float((r["scores"] > thr).mean())
        rel = f"media/{r['suite']}/task{r['task']}_ep{r['episode']}.mp4"
        if r["video"].exists():
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(r["video"], out / rel)
        suite = "ID: LIBERO-Goal" if r["suite"] == "goal" else "OOD: LIBERO-Spatial"
        cards.append(
            f'<div class="card" data-suite="{r["suite"]}" data-out="{"ok" if r["success"] else "bad"}" '
            f'data-flag="{"yes" if frac >= 0.3 else "no"}"><video muted loop playsinline preload="none" data-src="{rel}"></video>'
            f'<div class="meta"><div class="task">{html.escape(r["text"])}</div><div class="tags">'
            f'<span class="tag">{suite}</span><span class="tag {"ok" if r["success"] else "bad"}">'
            f'{"succeeded" if r["success"] else "failed"}</span><span class="tag fl">{frac:.0%} of {len(r["scores"])} calls flagged</span>'
            f'</div>{spark(r["scores"], thr)}</div></div>')
    n = lambda pred: sum(1 for r in rows if pred(r))
    flagged = lambda r: float((r["scores"] > thr).mean()) >= 0.3
    stats = [("ID episodes", n(lambda r: r["suite"] == "goal")), ("ID succeeded", n(lambda r: r["suite"] == "goal" and r["success"])),
             ("ID flagged", n(lambda r: r["suite"] == "goal" and flagged(r))), ("OOD episodes", n(lambda r: r["suite"] == "spatial")),
             ("OOD flagged", n(lambda r: r["suite"] == "spatial" and flagged(r)))]
    sub = (f"{folder.name[:2]} (GeCO, padded action dims held at 0, App. E step sizes, 10 steps per planning call), "
           f"trained on LIBERO-Goal only. A planning call is flagged when its score exceeds {thr:.2f}, the threshold "
           "that keeps 90% of in-distribution calls; an episode counts as flagged here when 30% or more of its calls "
           "are. Sparklines: GeCO's score at every planning call (orange dots above the dashed threshold).")
    page = (PAGE.replace("__SUB__", sub).replace("__CARDS__", "\n".join(cards))
            .replace("__STATS__", "".join(f'<span class="stat"><b>{v}</b> {k}</span>' for k, v in stats)))
    (out / "episodes.html").write_text(page)
    print(f"{len(rows)} episodes -> {out / 'episodes.html'}")


if __name__ == "__main__":
    main()
