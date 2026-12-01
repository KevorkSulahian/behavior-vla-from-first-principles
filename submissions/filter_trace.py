#!/usr/bin/env python3
"""Build the published GeCO agent trace from the raw Claude Code session logs, keeping only the GeCO work.

  python3 submissions/filter_trace.py OUT.jsonl

A turn is one message from the person plus everything the agent did until the person's next message. Turns in
DROP_TURNS (by the minute, UTC, of the person's message) are left out: account and credential handling (tokens,
logins, credit sign-ups), the unrelated local training queue (starting, stopping, resuming, GPU questions), and
setting up another agent. Within kept turns only conversation and tool events are kept; the client's bookkeeping
records, token-usage counters and empty thinking-block signatures are removed. Scrub the output afterwards
(submissions/scrub.py) before publishing.
"""
import json
import sys
from pathlib import Path

LOGS = Path.home() / ".claude/projects/-home-hero-behavior-vla-from-first-principles"
SESSIONS = [("c685f693-060f-4762-9a41-2c6f63efeb33", "2026-11-30T19:52"),  # from the moment the hackathon came up
            ("ab170987-02c6-5810-8b90-08813813fadf", "")]
DROP_TURNS = {
    "2026-11-30T20:01": "Modal account sign-up form",
    "2026-11-30T20:08": "other credit offers (Maritime)",
    "2026-11-30T21:14": "Modal token",
    "2026-12-01T01:37": "resume the local training queue",
    "2026-12-01T09:01": "local GPU question",
    "2026-12-01T09:32": "local GPU question",
    "2026-12-01T10:49": "saving local models and videos",
    "2026-12-01T11:56": "local queue status",
    "2026-12-01T11:59": "stop the local GPU",
    "2026-12-01T12:00": "truncated message",
    "2026-12-01T16:10": "resume the local training queue",
    "2026-12-01T20:32": "another agent's access",
    "2026-12-01T20:34": "stop the local training queue",
    "2026-12-01T20:39": "another agent's installer",
    "2026-12-01T20:41": "another agent's settings",
    "2026-12-01T20:42": "another agent's credits",
    "2026-12-01T20:44": "HF token and publishing credentials",
    "2026-12-01T20:54": "editing this trace",
}
KEEP_TYPES = {"user", "assistant"}
# individual steps removed from kept turns (the Modal browser login), with any tool result they produced
DROP_BLOCK_TEXT = ("modal token new", "token-flow", "Web authentication finished")
DROP_BLOCK_BEFORE = "2026-12-01T00:00"  # later mentions are the scrub tool's own patterns


def person_text(d) -> str | None:
    """The person's own message text, or None for tool results and system notices."""
    if d.get("type") != "user" or not isinstance(d.get("message"), dict):
        return None
    c = d["message"].get("content")
    if isinstance(c, list):
        c = " ".join(b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text")
    if not isinstance(c, str) or not c.strip() or c.lstrip().startswith("<"):
        return None
    return c


def clean(d):
    m = d.get("message")
    if isinstance(m, dict):
        m.pop("usage", None)
        if isinstance(m.get("content"), list):
            m["content"] = [b for b in m["content"] if not (isinstance(b, dict) and b.get("type") == "thinking")]
    for k in ("requestId", "costUSD", "durationMs"):
        d.pop(k, None)
    return d


def drop_blocks(d, removed_ids):
    """Remove login steps from one event; returns False if nothing is left of it."""
    c = d.get("message", {}).get("content")
    if d.get("timestamp", "") >= DROP_BLOCK_BEFORE or not isinstance(c, list):
        return True
    keep = []
    for b in c:
        s = json.dumps(b)
        if isinstance(b, dict) and (b.get("tool_use_id") in removed_ids or any(t in s for t in DROP_BLOCK_TEXT)):
            if b.get("type") == "tool_use":
                removed_ids.add(b.get("id"))
            continue
        keep.append(b)
    d["message"]["content"] = keep
    return bool(keep)


def main():
    out, kept, dropped, dropping, removed_ids = [], 0, {}, False, set()
    for name, since in SESSIONS:
        for line in open(LOGS / f"{name}.jsonl"):
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            ts = d.get("timestamp", "")
            if since and (not ts or ts < since):
                continue
            if person_text(d) is not None:
                why = DROP_TURNS.get(ts[:16])
                dropping = why is not None
                if dropping:
                    dropped[ts[:16]] = why
            if dropping or d.get("type") not in KEEP_TYPES:
                continue
            d = clean(d)
            if not drop_blocks(d, removed_ids):
                continue
            if d.get("type") == "assistant" and not d.get("message", {}).get("content"):
                continue  # an assistant event that held only a thinking signature
            out.append(json.dumps(d, ensure_ascii=False))
            kept += 1
    Path(sys.argv[1]).write_text("\n".join(out) + "\n")
    missing = set(DROP_TURNS) - set(dropped)
    print(f"kept {kept} events; dropped {len(dropped)} turns" + (f"; NOT FOUND: {sorted(missing)}" if missing else ""))


if __name__ == "__main__":
    main()
