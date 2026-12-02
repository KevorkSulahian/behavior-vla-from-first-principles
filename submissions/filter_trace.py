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
import re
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
    "2026-12-01T17:40": "plain-language explanation of GeCO",
    "2026-12-01T17:44": "plain-language explanation of GeCO",
    "2026-12-01T17:49": "plain-language explanation of GeCO",
    "2026-12-01T17:54": "plain-language explanation of GeCO",
}
# the person's message alone is removed; the agent's work that followed stays, as a continuation of the turn before
DROP_MESSAGE_ONLY = {"2026-11-30T22:31", "2026-12-01T00:29",  # "Is it done?"
                     "2026-12-01T01:35", "2026-12-01T07:23", "2026-12-01T13:39",  # other status questions
                     "2026-12-02T06:29", "2026-12-02T10:57", "2026-12-02T13:28", "2026-12-02T16:19"}
# turns about editing this trace itself, or another agent's run status
DROP_TURNS.update({t: "editing this trace" for t in ("2026-12-01T20:54", "2026-12-01T20:56", "2026-12-01T20:58",
                                                    "2026-12-01T20:59", "2026-12-01T21:00", "2026-12-01T22:24")})
DROP_TURNS["2026-12-01T21:06"] = "another agent's run status"
DROP_TURNS.update({"2026-12-02T10:34": "book visuals (later)", "2026-12-02T10:35": "book conventions for agents",
                   "2026-12-02T10:52": "another agent's hardware", "2026-12-02T10:53": "another agent's run status",
                   "2026-12-02T11:37": "repository CI lint fixes", "2026-12-02T12:04": "re-explanation",
                   "2026-12-02T16:30": "unrelated local runs"})
# the person's message is kept as written, after this introduction
PREFIX = {"2026-12-02T12:00": "A second review of the revised Space by the same agent (Lor) reported the following. "
                              "Check each point and act on what holds.\n\n",
          "2026-12-01T21:32": "An independent review of the published Space, run by another agent (Lor) in its own "
                              "environment, reported the following. Check each point and act on what holds.\n\n"}
KEEP_TYPES = {"user", "assistant"}
# The person's messages in kept turns are replaced by neutral paraphrases (typos, chat and filler removed); the agent's
# work in those turns is unchanged. Each replaced message starts with PARAPHRASE_MARK so a reader can tell.
PARAPHRASE_MARK = ""  # no per-message marker (owner's choice); the dataset card says the messages were rewritten
PARAPHRASE = {
    "2026-11-30T19:52": "We have credits from the NeurIPS 2026 ML Intern reproduction hackathon "
                        "(huggingface.co/Neurips-2026-MLIntern-Repro). Could we use them for a paper that fits this project?",
    "2026-11-30T19:58": "Which option is the easiest and best, and also fits the book?",
    "2026-11-30T20:43": "Yes, go ahead.",
    "2026-11-30T21:32": "Go ahead and set it up.",
    "2026-12-01T12:01": "Focus on the paper results on Modal. Why did we not reproduce the claim: a problem with the "
                        "paper's code, or something we changed?",
    "2026-12-01T12:38": "Yes, run those tests.",
    "2026-12-01T13:09": "Give a status report against the hackathon requirements: what is done and what is missing?",
    "2026-12-01T13:15": "Do items 1 and 2. For item 3, the book chapter can serve as the write-up.",
    "2026-12-01T13:31": "Is this one chapter? One chapter per paper should be enough.",
    "2026-12-01T17:32": "What does this result mean for the paper?",
    "2026-12-01T17:34": "Could the paper's high score come from chance or a small test set?",
    "2026-12-01T17:37": "Does the paper make claims about VLAs, or only about its own architecture? How does its "
                        "architecture compare with a VLA?",
    "2026-12-01T17:55": "Give a status report and the plan for the remaining work.",
    "2026-12-01T17:59": "Yes, go ahead.",
    "2026-12-01T18:22": "Explain item 1. For item 2, I expected the trace to be visualised.",
    "2026-12-01T18:35": "What does the choice of verdict mean?",
    "2026-12-01T20:31": "Then the verdict is falsified.",
    "2026-12-01T21:38": "Yes: do A and B.",
    "2026-12-01T22:28": "Check on the Modal runs.",
    "2026-12-02T06:41": "Can GeCO also be tested on our own Phase 2 dataset? And is the step size really the cause?",
    "2026-12-02T06:46": "Yes, the Phase 2 dataset. Before deciding the verdict, look again for the paper's hyperparameters, "
                        "or find good ones ourselves. Remind me what the step size is.",
    "2026-12-02T06:50": "Can we check the authors' GitHub, or write to them directly?",
    "2026-12-02T07:09": "What exactly would confirming the verdict change?",
    "2026-12-02T08:52": "The verdict seems to sit between verified and inconclusive. What is the status of the local runs?",
    "2026-12-02T09:50": "I lean towards verified: we tested on SmolVLA, not on the paper's DiT, and SmolVLA's baseline may "
                        "simply be stronger by default.",
    "2026-12-02T10:17": "For the Space, add many more visuals and examples of the runs and failures, like the book.",
    "2026-12-02T10:38": "What could the second agent (Lor) run to test our result?",
    "2026-12-02T10:39": "It also has GPUs.",
    "2026-12-02T10:40": "Put the repository on GitHub so the reviewing agent can read it and propose changes.",
    "2026-12-02T10:44": "Write the full prompt for the reviewing agent.",
    "2026-12-02T11:01": "Why is LIBERO-Object success so low with GeCO as the action head?",
    "2026-12-02T11:06": "So it performs the task steps in the wrong order?",
    "2026-12-02T11:11": "Why does Spatial succeed while Object fails? How do the two suites differ?",
    "2026-12-02T11:19": "How can we fix it?",
    "2026-12-02T11:20": "Go ahead.",
    "2026-12-02T16:34": "Finish the remaining local work, then look at the reviewing agent's seed-2000 results: averaged over "
                        "both seeds, GeCO minus baseline AUROC is +0.064 [+0.033, +0.095].",
    "2026-12-02T21:24": "The reviewing agent's pull request is open.",
    "2026-12-02T21:40": "Merge it yourself, and protect the repository.",
}
# individual steps removed from kept turns (the Modal browser login), with any tool result they produced
DROP_BLOCK_TEXT = ("modal token new", "token-flow", "Web authentication finished")
DROP_BLOCK_BEFORE = "2026-12-01T00:00"  # later mentions are the scrub tool's own patterns
# tool calls (and their results) removed anywhere: a listing that printed the person's original messages
DROP_TOOL_IDS = {"toolu_01JgTHL7iCT3tBKq3PyL2AA8", "toolu_01WwgcvZxa6pMPpgz483ZQiZ", "toolu_01Ub8FzmhozNtYQuDxdX5Rxn"}


# phrases removed wherever they appear (e.g. in a notes file the agent read)
TEXT_EDITS = [(" with thin content, and the user called it plain stupid.", " with thin content."),
              ('The second review message still starts with your words "i got this from lor". Stripping that prefix, '
               'then rebuilding the Space and trace:', "Rebuilding the Space and trace:")]


def edit_strings(o):
    if isinstance(o, str):
        for a, b in TEXT_EDITS:
            o = o.replace(a, b)
        return o
    if isinstance(o, list):
        return [edit_strings(x) for x in o]
    if isinstance(o, dict):
        return {k: edit_strings(v) for k, v in o.items()}
    return o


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


# steps that work on this trace itself (building, filtering, checking it) are not part of the reproduction, and they
# would quote the original messages back into the trace
TRACE_MARKERS = ("filter_trace", "trace.jsonl", "trace.html", "trace_viewer", ".claude/projects/", "geco-trace")


def is_trace_work(b) -> bool:
    return isinstance(b, dict) and b.get("type") == "tool_use" and any(m in json.dumps(b) for m in TRACE_MARKERS)


def drop_blocks(d, removed_ids):
    """Remove login steps from one event; returns False if nothing is left of it."""
    c = d.get("message", {}).get("content")
    if not isinstance(c, list):
        return True
    for b in c:
        if is_trace_work(b):
            removed_ids.add(b.get("id"))
    c = [b for b in c if not (isinstance(b, dict) and (is_trace_work(b) or b.get("tool_use_id") in removed_ids))]
    d["message"]["content"] = c
    if not c:
        return False
    if d.get("timestamp", "") >= DROP_BLOCK_BEFORE:
        keep = [b for b in c if not (isinstance(b, dict) and
                                     (b.get("id") in DROP_TOOL_IDS or b.get("tool_use_id") in DROP_TOOL_IDS
                                      or b.get("tool_use_id") in removed_ids))]
        d["message"]["content"] = keep
        return bool(keep)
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
                if not why and ts[:16] in DROP_MESSAGE_ONLY:
                    dropping = False  # the work after this message is kept, even if the turn before was dropped
                    continue
                if not why:
                    if ts[:16] in PREFIX:
                        body = re.sub(r"(?i)^\s*i got this from lor\s*", "", person_text(d))
                        d["message"]["content"] = PREFIX[ts[:16]] + body
                        para = None
                    else:
                        para = PARAPHRASE.get(ts[:16])
                    if para is None and ts[:16] not in PREFIX:
                        sys.exit(f"no paraphrase for the person's message at {ts[:16]}: add one or drop the turn")
                    if para is not None:
                        d["message"]["content"] = PARAPHRASE_MARK + para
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
            out.append(json.dumps(edit_strings(d), ensure_ascii=False))
            kept += 1
    Path(sys.argv[1]).write_text("\n".join(out) + "\n")
    missing = set(DROP_TURNS) - set(dropped)
    dropped = {k: v for k, v in dropped.items()}
    print(f"kept {kept} events; dropped {len(dropped)} turns" + (f"; NOT FOUND: {sorted(missing)}" if missing else ""))


if __name__ == "__main__":
    main()
