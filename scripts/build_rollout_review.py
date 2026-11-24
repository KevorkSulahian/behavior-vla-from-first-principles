"""Module 32 deliverable: a local rollout-review page.

Scans experiments/results/rollout_*/ and writes artifacts/tables/rollout_review.html: one card per
episode with the video (if present locally), official metrics, stage trajectory from the policy log,
and an annotation form (failure category, timestamp, evidence, confidence, prior event, recoverable?,
System-2 state). Annotations are saved in the browser and exported as JSON to research/failure_annotations.json.
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CATEGORIES = ["dexterity", "order/progress", "OOD confusion", "robot fell", "reasoning", "search", "stuck",
              "head camera visibility", "navigation/task confusion", "reachability", "catastrophic error",
              "whole-body coordination", "unknown", "success (no failure)"]


def stage_events(log: Path) -> list[str]:
    if not log.exists():
        return []
    pat = re.compile(r"(Stage (advanced|skipped|went back)|Correction rule: Stage corrected)[^\n]*")
    return [m.group(0) for m in pat.finditer(log.read_text(errors="ignore"))][:200]


def episodes():
    for run in sorted((ROOT / "experiments/results").glob("rollout_*")):
        m = json.loads((run / "metrics.json").read_text()) if (run / "metrics.json").exists() else {}
        cfg = json.loads((run / "config.json").read_text()) if (run / "config.json").exists() else {}
        vids = sorted((run / "eval" / "videos").glob("*.mp4")) if (run / "eval" / "videos").exists() else []
        ev = stage_events(run / "policy_server.log")
        for name, met in (m.items() or [("(no metrics)", {})]):
            vid = next((v for v in vids if v.stem == name), None)
            yield {"run": run.name, "episode": name, "config": cfg, "metrics": met,
                   "video": str(vid.relative_to(ROOT)) if vid else None, "stage_events": ev}


def main():
    eps = list(episodes())
    cards = []
    for i, e in enumerate(eps):
        q = e["metrics"].get("q_score", {})
        vid = f'<video controls width="672" src="../../{html.escape(e["video"])}"></video>' if e["video"] else "<p><i>video not stored locally</i></p>"
        opts = "".join(f"<option>{c}</option>" for c in CATEGORIES)
        cards.append(f"""<section class="card" data-key="{html.escape(e['run'] + '/' + e['episode'])}">
<h2>{html.escape(e['episode'])} <small>{html.escape(e['run'])}</small></h2>{vid}
<details><summary>official metrics</summary><pre>{html.escape(json.dumps(e['metrics'], indent=1))}</pre></details>
<details><summary>System 2 events ({len(e['stage_events'])})</summary><pre>{html.escape(chr(10).join(e['stage_events']))}</pre></details>
<p>q_score: <b>{html.escape(str(q))}</b></p>
<label>category <select name="category">{opts}</select></label>
<label>video time <input name="t" placeholder="mm:ss"></label>
<label>confidence <select name="confidence"><option>high</option><option>medium</option><option>low</option></select></label>
<label>recoverable? <select name="recoverable"><option>yes</option><option>no</option><option>unclear</option></select></label><br>
<label>evidence <input name="evidence" size="60"></label> <label>prior event <input name="prior" size="30"></label>
<label>System-2 state <input name="stage" size="8"></label></section>""")
    page = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Rollout Review</title><style>body{{font:14px system-ui;margin:16px;background:#fafafa}}.card{{background:#fff;border:1px solid #ddd;border-radius:8px;padding:12px;margin:12px 0}}
label{{margin-right:10px}}pre{{max-height:200px;overflow:auto;background:#f3f3f3;padding:6px}}video{{max-width:100%}}</style></head><body>
<h1>Rollout review ({len(eps)} episodes)</h1><p>Annotate, then <button onclick="exp()">export JSON</button> and save as
<code>research/failure_annotations.json</code>. Categories follow paper §9.2.2.</p>{''.join(cards)}
<script>
const K='rollout-review';let s={{}};try{{s=JSON.parse(localStorage.getItem(K)||'{{}}')}}catch(e){{}}
document.querySelectorAll('.card').forEach(c=>{{const k=c.dataset.key;c.querySelectorAll('input,select').forEach(el=>{{if(s[k]&&s[k][el.name])el.value=s[k][el.name];
el.addEventListener('change',()=>{{s[k]=s[k]||{{}};s[k][el.name]=el.value;try{{localStorage.setItem(K,JSON.stringify(s))}}catch(e){{}}}})}})}});
function exp(){{const b=new Blob([JSON.stringify(s,null,1)],{{type:'application/json'}});const a=document.createElement('a');a.href=URL.createObjectURL(b);a.download='failure_annotations.json';a.click()}}
</script></body></html>"""
    out = ROOT / "artifacts/tables/rollout_review.html"
    out.write_text(page)
    print(out, len(eps), "episodes")


if __name__ == "__main__":
    main()
