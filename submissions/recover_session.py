#!/usr/bin/env python3
"""Rebuild a local-format session log from transcript pages downloaded from the Claude Code Remote service.

  python3 submissions/recover_session.py submissions/geco-trace/recovered OUT.jsonl [--before ISO_TIMESTAMP]

Why: when this session was resumed on 2026-12-03, its local log was rewritten and kept only the events after
2026-12-02T21:52; the GeCO work between 2026-12-01 01:37 and then was gone from disk. The service still held the
full transcript. Its list_events pages (saved as page_NNN.json, newest first) carry each event's original message,
timestamp and uuid; this script writes them oldest first, one JSON object per line, in the shape filter_trace.py
reads ({"type", "uuid", "timestamp", "message", ...}). Events at or after --before are skipped (the local log
still has them).
"""
import json
import sys
from pathlib import Path


def events(folder: Path):
    for page in sorted(folder.glob("page_*.json")):
        d = json.loads(page.read_text())
        d = d.get("ccr", d)
        for e in d["data"]:
            kind = next(k for k in e if k != "created_at")
            body = e[kind].get("internal_anthropic_catchall", {})
            if "message" not in body or body.get("parent_tool_use_id") is not None:
                continue  # helper agents' own transcripts (kept apart in the local log too)
            out = {"type": kind, "uuid": e[kind].get("uuid"), "timestamp": body.get("timestamp") or e.get("created_at"),
                   "message": body["message"], "sessionId": body.get("session_id")}
            if body.get("tool_use_result") is not None:
                out["toolUseResult"] = body["tool_use_result"]
            yield out


def main():
    folder, out = Path(sys.argv[1]), Path(sys.argv[2])
    before = sys.argv[sys.argv.index("--before") + 1] if "--before" in sys.argv else None
    seen, rows = set(), []
    for e in events(folder):
        if e["uuid"] in seen or (before and e["timestamp"] >= before):
            continue
        seen.add(e["uuid"])
        rows.append(e)
    rows.sort(key=lambda e: e["timestamp"])
    out.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in rows))
    print(f"{len(rows)} events, {rows[0]['timestamp']} -> {rows[-1]['timestamp']} -> {out}" if rows else "no events")


if __name__ == "__main__":
    main()
