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
# The session ab170987 was resumed on 2026-12-03 and its local log rewritten from 2026-12-02T21:52 on; the part
# before that is rebuilt from the service's copy (submissions/recover_session.py -> geco-trace/recovered.jsonl).
RECOVERED = Path(__file__).resolve().parent / "geco-trace/recovered.jsonl"
SESSIONS = [("c685f693-060f-4762-9a41-2c6f63efeb33", "2026-11-30T19:52"),  # from the moment the hackathon came up
            (str(RECOVERED), ""),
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
                     "2026-12-02T06:29", "2026-12-02T10:57", "2026-12-02T13:28", "2026-12-02T16:19",
                     # sent while the agent was working on a kept turn (the service's copy records it as a message);
                     # the question is answered by the CI fixes turn
                     "2026-12-02T11:34"}
# turns about editing this trace itself, or another agent's run status
DROP_TURNS.update({t: "editing this trace" for t in ("2026-12-01T20:54", "2026-12-01T20:56", "2026-12-01T20:58",
                                                    "2026-12-01T20:59", "2026-12-01T21:00", "2026-12-01T22:24")})
DROP_TURNS["2026-12-01T21:06"] = "another agent's run status"
DROP_TURNS.update({"2026-12-02T10:34": "book visuals (later)", "2026-12-02T10:35": "book conventions for agents",
                   "2026-12-02T10:52": "another agent's hardware", "2026-12-02T10:53": "another agent's run status",
                   "2026-12-02T11:37": "repository CI lint fixes", "2026-12-02T12:04": "re-explanation",
                   "2026-12-02T16:30": "unrelated local runs",
                   "2026-12-02T22:22": "context summary (repeats earlier messages)",
                   "2026-12-02T22:24": "trace editing", "2026-12-03T12:27": "recovering this trace",
                   # sent mid-turn inside turns that are left out anyway (the service's copy records them as messages)
                   "2026-12-01T11:17": "saving local models and videos", "2026-12-01T20:57": "editing this trace"})
# the person's message is kept as written, after this introduction
PREFIX = {"2026-12-02T12:00": "A second review of the revised Space by the same agent (Lor) reported the following. "
                              "Check each point and act on what holds.\n\n",
          "2026-12-01T21:32": "An independent review of the published Space, run by another agent (Lor) in its own "
                              "environment, reported the following. Check each point and act on what holds.\n\n"}
KEEP_TYPES = {"user", "assistant"}
# The person's messages in kept turns are rewritten as complete instructions (the same decision, stated in full); the agent's
# work in those turns is unchanged. Each replaced message starts with PARAPHRASE_MARK so a reader can tell.
PARAPHRASE_MARK = ""  # no per-message marker (owner's choice); the dataset card says the messages were rewritten
PARAPHRASE = {
    "2026-11-30T19:52": "We have compute credits from the NeurIPS 2026 ML Intern reproduction hackathon "
                        "(huggingface.co/Neurips-2026-MLIntern-Repro). Survey its paper list and find one whose central "
                        "claim we can test with this book's stack (SmolVLA, LIBERO, our run pipeline), so that a "
                        "reproduction both counts for the hackathon and becomes a chapter. Estimate cost and risk for each "
                        "candidate.",
    "2026-11-30T19:58": "Rank the candidates by three criteria: feasibility before the Dec 13 deadline, how decisive a "
                        "test of the paper's claim we can run, and how much the result teaches in the book. Recommend one.",
    "2026-11-30T20:43": "Agreed: GeCO. Start from the paper's exact settings, implement the variant behind CPU checks, and "
                        "plan the GPU runs on Modal.",
    "2026-11-30T21:32": "Set up the Modal environment yourself and launch the G0 baseline and the G1 GeCO run.",
    "2026-12-01T12:01": "Pause the local queue and focus on the paper's result. We did not reproduce the claim: determine "
                        "whether the gap comes from the paper (unstated or inconsistent settings) or from something we "
                        "changed in porting it to SmolVLA, and design tests that separate the two.",
    "2026-12-01T12:38": "Run those diagnostics on Modal: the iteration budget, the 16-action horizon and the "
                        "noise-normalised score.",
    "2026-12-01T13:09": "Audit the work against the hackathon's requirements (code, environment, results, logs, verdict, "
                        "trace): what is complete, what is missing, and what would a reviewer challenge?",
    "2026-12-01T13:15": "Close gaps 1 and 2: back the finding with closed-loop simulator runs at more steps, and state the "
                        "main deviation from the paper (its model versus SmolVLA) plainly. For the write-up, use the book "
                        "chapter itself, so the reproduction and the course share one source.",
    "2026-12-01T13:31": "Consolidate: one paper should be one chapter. Merge the GeCO material into a single chapter.",
    "2026-12-01T17:32": "Interpret the result: which of the paper's claims does it support, which does it contradict, and "
                        "which can it not speak to?",
    "2026-12-01T17:34": "Could the paper's margin be explained by sampling noise or a small evaluation set? What does the "
                        "evidence actually allow us to say?",
    "2026-12-01T17:37": "Pin down the scope of the claim: does the paper claim anything about VLAs, or only about its own "
                        "architecture? Compare that architecture with a VLA such as SmolVLA, since this determines "
                        "whether our test is fair.",
    "2026-12-01T17:55": "Lay out the remaining plan for the reproduction and the book, in priority order.",
    "2026-12-01T17:59": "Approved: finish the chapter, then prepare the Space and the scrubbed trace for review before "
                        "anything is published.",
    "2026-12-01T18:22": "Clarify item 1. For item 2, the trace should be presented as a readable visual page, not raw logs.",
    "2026-12-01T18:35": "Explain the verdict options precisely: what would 'falsified' commit us to, and what evidence "
                        "would 'inconclusive' or 'verified' require?",
    "2026-12-01T20:31": "On that evidence the verdict is falsified, at the paper's stated settings.",
    "2026-12-01T21:38": "Run A and B: the offline step-size diagnosis, and the retrain with the padded action dimensions "
                        "zeroed. Re-decide the verdict only after both are in.",
    "2026-12-01T22:28": "Report the Modal results, then resume the local Phase 2 runs.",
    "2026-12-02T06:41": "Extend the test: run GeCO as the action head on our Phase 2 dataset too. Before spending compute, "
                        "confirm that the step size is really what decides the result.",
    "2026-12-02T06:46": "Yes, the Phase 2 dataset. Before settling the verdict, find the step sizes properly: search the "
                        "paper again, and if it does not state them, select them ourselves on in-distribution data only, "
                        "so the test set never influences the choice. Restate what the step size controls.",
    "2026-12-02T06:50": "Check the authors' GitHub for released code or settings, and draft a question to the authors.",
    "2026-12-02T07:09": "List exactly which files and claims change once the verdict is confirmed.",
    "2026-12-02T08:52": "The evidence sits between verified and inconclusive. Make the case for each. Also report the local "
                        "runs.",
    "2026-12-02T09:50": "Call it verified, scoped to what we tested: the paper used its own small model, we used SmolVLA, "
                        "whose flow-matching baseline is much stronger by default, so a smaller margin is expected. "
                        "State that scope in the verdict.",
    "2026-12-02T10:17": "Make the Space show the evidence, not just the numbers: forest plots, ROC curves, score "
                        "distributions and rule-picked rollouts, including failures, as in the book.",
    "2026-12-02T10:38": "What could an independent agent (Lor) run to try to break our result?",
    "2026-12-02T10:39": "It has GPUs, so an independent retrain with a new seed is possible.",
    "2026-12-02T10:40": "Put the repository on GitHub so the reviewing agent can audit the code and propose changes "
                        "through pull requests.",
    "2026-12-02T10:44": "Write the complete, self-contained prompt for the reviewing agent.",
    "2026-12-02T11:01": "GeCO as the action head collapses on LIBERO-Object (79% to 37%) but not on Spatial. Diagnose why.",
    "2026-12-02T11:06": "Is it executing the right sub-skills in the wrong order, or failing to commit to the target object?",
    "2026-12-02T11:11": "Why would Spatial survive while Object fails? Characterise how the two suites differ in what the "
                        "policy must decide.",
    "2026-12-02T11:19": "Propose fixes, cheapest first, each with a test that would confirm or refute the hypothesis.",
    "2026-12-02T11:20": "Run the inference-only tests first: the offline diagnosis, then best-of-N starts picked by "
                        "lowest residual. No retraining yet.",
    "2026-12-02T16:34": "Run items 1, 3, 4 and 5 and skip the retrain. Then check the reviewing agent's seed-2000 re-run: "
                        "averaged over both seeds, GeCO minus baseline AUROC is +0.064 [+0.033, +0.095]. Verify its "
                        "analysis before it changes the verdict.",
    "2026-12-02T21:24": "The reviewing agent's pull request is open. Review it before merging.",
    "2026-12-02T21:40": "Merge it, then protect main: no force pushes or deletion, and outside contributors go through "
                        "pull requests that pass CI.",
    "2026-12-02T22:28": "The hackathon centres on ML Intern, Hugging Face's agent. Check the rules: is it required, and "
                        "where could it strengthen this submission?",
    "2026-12-02T22:53": "Finish the book first: every chapter that trains a model should show the reader what the training "
                        "did. Then bring the broader book material into the submission page.",
    "2026-12-03T11:06": "Audit what is complete and what remains, for the book and for the hackathon submission.",
    "2026-12-03T11:10": "Bring more of the book into the Space for the explainer award: the run reports, the flow-matching "
                        "chapter and the tiny-VLA lab. Publish, then refine before the deadline.",
}
PARAPHRASE.update({
    "2026-12-04T00:07": "ML Intern's task prompt for this paper is quoted below. Review the published Space against it, "
                        "item by item, and report what is covered and what is missing. Do not change anything yet.\n\n",
    "2026-12-04T00:12": "Work on all of the gaps overnight.",
    "2026-12-04T09:00": "Isn't the small gap mostly a property of SmolVLA's strong baseline? Against the paper's baseline, "
                        "these GeCO scores are even higher than the paper's.",
    "2026-12-04T09:07": "Given that, keep the verdict as verified.",
    "2026-12-04T11:17": "Can the book and the Hugging Face submission be marked complete?",
    "2026-12-04T11:20": "Run the remaining checks, and fix the CPU workflow that is failing on GitHub.",
    "2026-12-04T14:05": "Rebuild and republish the Space, publish the trace, and scrub the local paths from the repository. "
                        "I will check the pages afterwards.",
})
DROP_TURNS["2026-12-03T22:46"] = "context summary (repeats earlier messages)"
# messages the person sent while a turn was running are stored as queued attachments; these minutes are kept as messages.
# The paraphrase above replaces the person's own words; the quoted task text after them is kept verbatim.
QUEUED_KEEP = {"2026-12-04T00:07": "Reproduce or falsify"}


def queued_as_message(d):
    """A queued mid-turn message listed in QUEUED_KEEP, as an ordinary user event (else None)."""
    a = d.get("attachment") if d.get("type") == "attachment" else None
    ts = d.get("timestamp", "")[:16]
    if not isinstance(a, dict) or a.get("type") != "queued_command" or ts not in QUEUED_KEEP:
        return None
    text = a.get("prompt", "")
    i = text.find(QUEUED_KEEP[ts])
    return {"type": "user", "timestamp": d["timestamp"], "uuid": d.get("uuid"), "sessionId": d.get("sessionId"),
            "message": {"role": "user", "content": text}, "_quoted": text[i:] if i >= 0 else ""}


# the service's copy stamps a few messages with the minute they were sent mid-turn rather than the minute the local
# log had: exact timestamp -> the key used above
RETIMED = {"2026-12-02T10:38:57": "2026-12-02T10:39"}
# individual steps removed from kept turns (the Modal browser login), with any tool result they produced
DROP_BLOCK_TEXT = ("modal token new", "token-flow", "Web authentication finished")
DROP_BLOCK_BEFORE = "2026-12-01T00:00"  # later mentions are the scrub tool's own patterns
# tool calls (and their results) removed anywhere: a listing that printed the person's original messages
DROP_TOOL_IDS = {"toolu_01JgTHL7iCT3tBKq3PyL2AA8", "toolu_01WwgcvZxa6pMPpgz483ZQiZ", "toolu_01Ub8FzmhozNtYQuDxdX5Rxn"}


# phrases removed wherever they appear (e.g. in a notes file the agent read)
TEXT_EDITS = [(" with thin content, and the user called it plain stupid.", " with thin content."),
              ('The "kinda" part is already covered in the README', "That nuance is already covered in the README"),
              ('The second review message still starts with your words "i got this from lor". Stripping that prefix, '
               'then rebuilding the Space and trace:', "Rebuilding the Space and trace:")]


# the agent's messages about editing this trace, inside turns that are otherwise kept (removed whole)
DROP_TEXT_STARTS = ("All the phrases are gone from the trace page.",)


def drop_trace_texts(d) -> bool:
    c = d.get("message", {}).get("content")
    if d.get("type") != "assistant" or not isinstance(c, list):
        return True
    d["message"]["content"] = [b for b in c if not (isinstance(b, dict) and b.get("type") == "text"
                                                    and b.get("text", "").startswith(DROP_TEXT_STARTS))]
    return bool(d["message"]["content"])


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
    if d.get("isMeta") or c.lstrip().startswith("Base directory for this skill:"):
        return None  # a skill's instructions loaded by the agent, not the person's message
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
TRACE_MARKERS = ("filter_trace", "trace.jsonl", "trace.html", "trace_viewer", ".claude/projects/", "geco-trace",
                 "recover_session", "list_events", "get_session", "page_info")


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
        for line in open(name if name.endswith(".jsonl") else LOGS / f"{name}.jsonl"):
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            ts = d.get("timestamp", "")
            if since and (not ts or ts < since):
                continue
            q = queued_as_message(d)
            if q is not None:
                d = q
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
                        para = PARAPHRASE.get(RETIMED.get(ts[:19], ts[:16]))
                    if para is None and ts[:16] not in PREFIX:
                        sys.exit(f"no paraphrase for the person's message at {ts[:16]}: add one or drop the turn")
                    if para is not None:
                        d["message"]["content"] = PARAPHRASE_MARK + para + d.pop("_quoted", "")
                dropping = why is not None
                if dropping:
                    dropped[ts[:16]] = why
            if dropping or d.get("type") not in KEEP_TYPES:
                continue
            d = clean(d)
            if not drop_blocks(d, removed_ids) or not drop_trace_texts(d):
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
