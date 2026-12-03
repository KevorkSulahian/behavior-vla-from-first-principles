#!/usr/bin/env python3
"""Turn a (scrubbed) Claude Code session trace into a readable, self-contained HTML timeline.

  python3 submissions/trace_viewer.py submissions/geco-trace/trace.jsonl submissions/geco-space/trace.html

Shows the person's messages, the agent's replies and every tool call (one line, expandable to its input and a
truncated output), with a search box and filters. Context-continuation summaries and system notices are folded.
Run it on the scrubbed trace only: it copies text as is.
"""
import collections
import html
import json
import sys
from pathlib import Path

MAX_OUT = 4000  # characters of each tool result shown (the full output is in the dataset)


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(text_of(c.get("text", c.get("content", ""))) if isinstance(c, dict) else str(c) for c in content)
    return str(content)


def short_input(name: str, inp: dict) -> str:
    """One-line summary of a tool call."""
    for k in ("description", "command", "file_path", "query", "prompt", "url", "message"):
        if isinstance(inp, dict) and inp.get(k):
            return str(inp[k]).splitlines()[0][:160]
    return json.dumps(inp)[:160]


def events(path: Path):
    results, out = {}, []
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    for d in rows:
        m = d.get("message")
        if d.get("type") == "user" and isinstance(m, dict) and isinstance(m.get("content"), list):
            for b in m["content"]:
                if isinstance(b, dict) and b.get("type") == "tool_result":
                    results[b.get("tool_use_id")] = (text_of(b.get("content", "")), bool(b.get("is_error")))
    for d in rows:
        m, ts = d.get("message"), d.get("timestamp", "")
        if not isinstance(m, dict):
            continue
        c = m.get("content")
        if d.get("type") == "user" and isinstance(c, str):
            t = c.strip()
            if not t:
                continue
            kind = ("summary" if t.startswith("This session is being continued") else
                    "notice" if t.startswith("<") else "user")
            out.append({"k": kind, "t": ts, "x": t})
        elif d.get("type") == "user" and isinstance(c, list):
            for b in c:
                if isinstance(b, dict) and b.get("type") == "text" and b.get("text", "").strip():
                    t = b["text"].strip()
                    out.append({"k": "notice" if t.startswith("<") else "user", "t": ts, "x": t})
        elif d.get("type") == "assistant" and isinstance(c, list):
            for b in c:
                if not isinstance(b, dict):
                    continue
                if b.get("type") == "text" and b.get("text", "").strip():
                    out.append({"k": "agent", "t": ts, "x": b["text"].strip()})
                elif b.get("type") == "tool_use":
                    res, err = results.get(b.get("id"), ("", False))
                    inp = b.get("input", {})
                    out.append({"k": "tool", "t": ts, "n": b.get("name", "?"), "s": short_input(b.get("name", ""), inp),
                                "i": json.dumps(inp, indent=1, ensure_ascii=False)[:MAX_OUT],
                                "o": res[:MAX_OUT] + ("\n… (truncated)" if len(res) > MAX_OUT else ""), "e": err})
    return out


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Agent Trace Viewer</title>
<style>
:root{--bg:#fbfaf7;--fg:#1d1d1b;--muted:#6b6a65;--card:#fff;--line:#e4e1da;--user:#e9f0fb;--userb:#3b6fb6;
--agent:#fff;--tool:#f4f2ee;--err:#b4412d;--accent:#3b6fb6}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#161615;--fg:#e8e6e1;--muted:#9a978f;
--card:#1f1e1c;--line:#34322e;--user:#1c2a3f;--userb:#6d9be0;--agent:#1f1e1c;--tool:#24231f;--err:#e2775f;--accent:#6d9be0}}
:root[data-theme="dark"]{--bg:#161615;--fg:#e8e6e1;--muted:#9a978f;--card:#1f1e1c;--line:#34322e;--user:#1c2a3f;
--userb:#6d9be0;--agent:#1f1e1c;--tool:#24231f;--err:#e2775f;--accent:#6d9be0}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}
main{max-width:920px;margin:0 auto;padding:24px 16px 80px}h1{font-size:1.5rem;margin:0 0 4px}
.sub{color:var(--muted);margin:0 0 16px}.stats{display:flex;flex-wrap:wrap;gap:8px;margin:12px 0}
.stat{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:6px 10px;font-size:.85rem}
.stat b{font-size:1.05rem}.bar{position:sticky;top:0;background:var(--bg);padding:10px 0;display:flex;gap:8px;
flex-wrap:wrap;border-bottom:1px solid var(--line);z-index:2}.bar button,.bar input{font:inherit;font-size:.9rem;
border:1px solid var(--line);background:var(--card);color:var(--fg);border-radius:6px;padding:5px 10px}
.bar button.on{border-color:var(--accent);color:var(--accent)}.bar input{flex:1;min-width:160px}
.ev{margin:10px 0;border-radius:8px;padding:10px 12px;border:1px solid var(--line);overflow-wrap:anywhere}
.user{background:var(--user);border-left:4px solid var(--userb)}.agent{background:var(--agent)}
.tool{background:var(--tool);padding:6px 12px;font-size:.88rem}.tool summary{cursor:pointer;list-style:none}
.tool summary::-webkit-details-marker{display:none}.tn{font-weight:600;color:var(--accent)}.tool.err .tn{color:var(--err)}
.who{font-size:.75rem;color:var(--muted);margin-bottom:4px;text-transform:uppercase;letter-spacing:.04em}
.x{white-space:pre-wrap}pre{white-space:pre-wrap;font-size:.8rem;background:var(--bg);border:1px solid var(--line);
border-radius:6px;padding:8px;max-height:420px;overflow:auto;margin:6px 0}.fold{color:var(--muted);font-size:.85rem}
.day{margin:28px 0 6px;font-weight:600;color:var(--muted);font-size:.85rem}
</style></head><body><main>
<h1>Agent trace: GeCO reproduction</h1>
<p class="sub">Claude Code session, __RANGE__ (UTC). Scrubbed of personal data. Raw log: <code>trace.jsonl</code>
in the linked dataset.</p>
<div class="stats">__STATS__</div>
<div class="bar"><button data-f="all" class="on">Everything</button><button data-f="talk">Conversation only</button>
<button data-f="user">Person's messages</button><input id="q" placeholder="Search the trace"></div>
<div id="log">__LOG__</div><p id="none" hidden>No matches.</p></main>
<script>
// every message is already in the page (readable without scripts); this only filters what is shown
const items = [...document.querySelectorAll("#log > .ev")], days = [...document.querySelectorAll("#log > .day")];
let filt = "all", q = "";
function apply(){
  let shown = 0;
  for (const el of items){
    const k = el.dataset.k;
    const ok = (filt === "all" || (filt === "talk" ? k === "user" || k === "agent" : k === filt)) &&
               (!q || el.textContent.toLowerCase().includes(q));
    el.hidden = !ok; shown += ok;
  }
  for (const d of days){ let n = d.nextElementSibling, any = false;
    while (n && !n.classList.contains("day")){ if (!n.hidden){ any = true; break; } n = n.nextElementSibling; }
    d.hidden = !any; }
  document.getElementById("none").hidden = shown > 0;
}
document.querySelectorAll(".bar button").forEach(b => b.onclick = () => {
  document.querySelectorAll(".bar button").forEach(x => x.classList.remove("on")); b.classList.add("on"); filt = b.dataset.f; apply(); });
let tmr; document.getElementById("q").oninput = e => { clearTimeout(tmr); tmr = setTimeout(() => { q = e.target.value.toLowerCase(); apply(); }, 200); };
</script></body></html>"""


def render_log(ev) -> str:
    """Every event as static HTML, so the page reads without JavaScript."""
    esc, out, day = html.escape, [], ""
    for e in ev:
        d, tm = (e["t"] or "")[:10], (e["t"] or "")[11:16]
        if d and d != day:
            day = d
            out.append(f'<div class="day">{d}</div>')
        k = e["k"]
        if k in ("user", "agent"):
            who = "Person" if k == "user" else "Agent"
            out.append(f'<div class="ev {k}" data-k="{k}"><div class="who">{who} · {tm}</div>'
                       f'<div class="x">{esc(e["x"])}</div></div>')
        elif k == "tool":
            out.append(f'<details class="ev tool{" err" if e["e"] else ""}" data-k="tool"><summary><span class="tn">'
                       f'{esc(e["n"])}</span> {esc(e["s"])}</summary><pre>{esc(e["i"])}</pre><pre>{esc(e["o"])}</pre></details>')
        else:
            label = "Context summary (the session was compacted)" if k == "summary" else "System notice"
            out.append(f'<details class="ev tool" data-k="{k}"><summary class="fold">{label} · {tm}</summary>'
                       f'<pre>{esc(e["x"])}</pre></details>')
    return "\n".join(out)


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    ev = events(src)
    ts = [e["t"] for e in ev if e["t"]]
    tools = collections.Counter(e["n"] for e in ev if e["k"] == "tool")
    stats = [("messages from the person", sum(e["k"] == "user" for e in ev)),
             ("agent replies", sum(e["k"] == "agent" for e in ev)), ("tool calls", sum(tools.values()))]
    stats += [(f"{n} calls", c) for n, c in tools.most_common(5)]
    page = (PAGE.replace("__RANGE__", f"{ts[0][:16].replace('T', ' ')} to {ts[-1][:16].replace('T', ' ')}")
            .replace("__STATS__", "".join(f'<span class="stat"><b>{v}</b> {html.escape(k)}</span>' for k, v in stats))
            .replace("__LOG__", render_log(ev)))
    dst.write_text(page)
    print(f"{len(ev)} events -> {dst} ({dst.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
