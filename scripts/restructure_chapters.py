#!/usr/bin/env python3
"""Regroup each chapter's 25 template sections into a readable narrative layout (book layout v2).

The course brief required ~25 components per lesson. They are all kept; only the grouping changes:

  title + lead (Why this matters) + "At a glance" callout (objectives, prerequisites)
  ## The idea          intuition, analogy (tip callout), static figures
  ## How it works      notation & shapes (collapsed), step-by-step, ### Worked example
  ## In code           implementation, interactive visuals, ### In the authors' code
  ## Pitfalls          common mistakes, debugging
  ## Practice          exercises; checks + quiz, hints + solution (collapsed)
  ## References        citations; "For instructors" (collapsed): public/reference tests, acceptance criteria

Code-cell order is preserved (every section that can hold code keeps its relative order). Sections that are
not part of the template stay as their own ## sections right after the group of the section they followed.
Sections whose whole content is a placeholder ("n/a", "See above.") are dropped.

Safety: refuses to run on a chapter already marked v2; verifies that every substantive line survives.
Usage: python3 scripts/restructure_chapters.py [--dry-run] [chapter.qmd ...]
"""
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MARK = "<!-- layout: v2 -->"
PLACEHOLDERS = {"n/a", "n/a.", "none", "none.", "none (locked).", "see above.", "commands above.",
                "(table above, from saved runs.)", "n/a (no runs by design).", "", "-", "–"}

KEYS = [  # (key, heading prefix)
    ("why", "why this matters"), ("objectives", "learning objectives"), ("prereq", "prerequisites"),
    ("intuition", "plain-english intuition"), ("analogy", "everyday analogy"), ("notation", "notation dictionary"),
    ("units", "units and tensor shapes"), ("steps", "step-by-step"), ("worked", "hand-worked example"),
    ("code", "code implementation"), ("mapping", "mapping to exact"), ("visual", "interactive visual"),
    ("figures", "figures"), ("mistakes", "common mistakes"), ("debugging", "debugging"),
    ("checks", "checks for understanding"), ("starter", "starter exercise"), ("progressive", "progressive exercise"),
    ("challenge", "challenge exercise"), ("hints", "hints"), ("public", "public tests"),
    ("instructor", "instructor / reference tests"), ("solution", "solution"), ("quiz", "short quiz"),
    ("citations", "source citations"), ("acceptance", "acceptance criteria"),
]
# group each template key belongs to (for attaching non-template sections after it)
GROUP = {"why": "top", "objectives": "top", "prereq": "top", "intuition": "idea", "analogy": "idea", "figures": "idea",
         "notation": "how", "units": "how", "steps": "how", "worked": "how", "code": "code", "visual": "code",
         "mapping": "code", "mistakes": "pitfalls", "debugging": "pitfalls", "checks": "practice", "quiz": "practice",
         "starter": "practice", "progressive": "practice", "challenge": "practice", "hints": "practice",
         "solution": "practice", "citations": "refs", "public": "refs", "instructor": "refs", "acceptance": "refs"}
ORDER = ["top", "idea", "how", "code", "pitfalls", "practice", "refs"]


def classify(title):
    t = title.lower().strip()
    for k, p in KEYS:
        if t.startswith(p):
            return k
    return None


def split(text):
    lines = text.splitlines()
    head, pre, secs, cur, in_code, depth = None, [], [], None, False, 0
    for ln in lines:
        if ln.startswith("```"):
            in_code = not in_code
        if not in_code and ln.startswith(":::"):  # fenced div (callout): "## title" lines inside are not sections
            depth += -1 if ln.strip() == ":::" else 1
        if not in_code and head is None and ln.startswith("# "):
            head = ln
            continue
        if not in_code and depth == 0 and ln.startswith("## "):
            cur = {"title": ln[3:].strip(), "body": []}
            secs.append(cur)
            continue
        (cur["body"] if cur else pre).append(ln)
    for s in secs:
        while s["body"] and not s["body"][-1].strip():
            s["body"].pop()
        while s["body"] and not s["body"][0].strip():
            s["body"].pop(0)
        if s["body"] and s["body"][-1].strip() == "<!-- figs_extra -->":
            s["body"].pop()
    return head, pre, secs


def body(s):
    return "\n".join(s["body"]).strip()


def trivial(s):
    return body(s).lower() in PLACEHOLDERS


def callout(kind, title, content, collapse=True):
    c = ' collapse="true"' if collapse else ""
    return f'::: {{.callout-{kind}{c} title="{title}"}}\n{content}\n:::'


def subtitle(title):
    return title.split(":", 1)[1].strip() if ":" in title else ""


def build(text):
    head, pre, secs = split(text)
    by, extra_after = {}, {g: [] for g in ORDER}
    last_group = "top"
    for s in secs:
        k = classify(s["title"])
        if k is None:
            extra_after[last_group].append(s)
            continue
        last_group = GROUP[k]
        if trivial(s):
            continue
        by.setdefault(k, []).append(s)

    def get(k):
        return "\n\n".join(body(s) for s in by.get(k, []))

    out = [head, MARK]
    pre_txt = "\n".join(pre).replace("<!-- figs_extra -->", "").strip()
    if pre_txt:
        out.append(pre_txt)
    if get("why"):
        out.append(get("why"))
    glance = []
    if get("objectives"):
        glance.append("**You will learn to**\n\n" + get("objectives"))
    if get("prereq"):
        glance.append("**Before you start:** " + get("prereq"))
    if glance:
        out.append(callout("note", "At a glance", "\n\n".join(glance), collapse=False))
    for e in extra_after["top"]:
        out.append(f"## {e['title']}\n\n{body(e)}")

    idea = []
    if get("intuition"):
        idea.append(get("intuition"))
    if get("analogy"):
        idea.append(callout("tip", "Analogy", get("analogy"), collapse=False))
    if get("figures"):
        idea.append(get("figures"))
    if idea:
        out.append("## The idea\n\n" + "\n\n".join(idea))
    for e in extra_after["idea"]:
        out.append(f"## {e['title']}\n\n{body(e)}")

    how = []
    notation = "\n\n".join(x for x in [get("notation"), ("**Units and shapes.** " + get("units")) if get("units") else ""] if x)
    if notation:
        how.append(callout("note", "Notation and shapes", notation))
    steps = by.get("steps", [])
    if steps:
        sub = subtitle(steps[0]["title"])
        if sub:
            how.append(f"*{sub[0].upper() + sub[1:]}*")
        how.append(get("steps"))
    if get("worked"):
        how.append("### Worked example\n\n" + get("worked"))
    if how:
        out.append("## How it works\n\n" + "\n\n".join(how))
    for e in extra_after["how"]:
        out.append(f"## {e['title']}\n\n{body(e)}")

    code = [x for x in [get("code"), get("visual")] if x]
    if get("mapping"):
        code.append("### In the authors' code\n\n" + get("mapping"))
    if code:
        out.append("## In code\n\n" + "\n\n".join(code))
    for e in extra_after["code"]:
        out.append(f"## {e['title']}\n\n{body(e)}")

    pit = [x for x in [get("mistakes"), ("**Debugging.** " + get("debugging")) if get("debugging") else ""] if x]
    if pit:
        out.append("## Pitfalls\n\n" + "\n\n".join(pit))
    for e in extra_after["pitfalls"]:
        out.append(f"## {e['title']}\n\n{body(e)}")

    prac = []
    ex = [(lab, get(k)) for lab, k in [("Starter", "starter"), ("Progressive", "progressive"), ("Challenge", "challenge")] if get(k)]
    if ex:
        prac.append("\n\n".join(f"**{lab}.** {txt}" for lab, txt in ex))
    chk = "\n\n".join(x for x in [get("checks"), ("**Quick quiz**\n\n" + get("quiz")) if get("quiz") else ""] if x)
    if chk:
        prac.append(callout("tip", "Check your understanding (answers in italics)", chk))
    hs = "\n\n".join(x for x in [("**Hints.** " + get("hints")) if get("hints") else "",
                                 ("**Solution.** " + get("solution")) if get("solution") else ""] if x)
    if hs:
        prac.append(callout("note", "Hints and solution", hs))
    if prac:
        out.append("## Practice\n\n" + "\n\n".join(prac))
    for e in extra_after["practice"]:
        out.append(f"## {e['title']}\n\n{body(e)}")

    refs = []
    if get("citations"):
        refs.append(get("citations"))
    inst = "\n\n".join(x for x in [("**Public tests.** " + get("public")) if get("public") else "",
                                   ("**Reference tests.** " + get("instructor")) if get("instructor") else "",
                                   ("**Acceptance criteria**\n\n" + get("acceptance")) if get("acceptance") else ""] if x)
    if inst:
        refs.append(callout("note", "For instructors: tests and acceptance criteria", inst))
    if refs:
        out.append("## References\n\n" + "\n\n".join(refs))
    for e in extra_after["refs"]:
        out.append(f"## {e['title']}\n\n{body(e)}")
    return "\n\n".join(out).rstrip() + "\n", secs


def substantive(text, secs=None):
    """Content lines that must survive (headings, markers, placeholders excluded)."""
    c = Counter()
    for ln in text.splitlines():
        s = ln.strip()
        if not s or s.startswith("#") and not s.startswith("#|") or s in (MARK, "<!-- figs_extra -->") or s.lower() in PLACEHOLDERS:
            continue
        c[s] += 1
    return c


def main():
    dry = "--dry-run" in sys.argv
    files = [Path(a) for a in sys.argv[1:] if not a.startswith("--")] or sorted((ROOT / "book/chapters").glob("*.qmd"))
    for f in files:
        txt = f.read_text()
        if MARK in txt:
            print(f"skip (already v2): {f.name}")
            continue
        new, secs = build(txt)
        lost = substantive(txt) - substantive(new)
        # prefixes added by the layout ("**Debugging.** x") change a line; accept if the original text is contained
        lost = Counter({ln: n for ln, n in lost.items() if ln not in new})
        if lost:
            print(f"ABORT {f.name}: lost lines {list(lost)[:3]}")
            sys.exit(1)
        n_old = sum(1 for ln in txt.splitlines() if ln.startswith("## "))
        n_new = sum(1 for ln in new.splitlines() if ln.startswith("## "))
        print(f"{f.name}: {n_old} -> {n_new} sections")
        if not dry:
            f.write_text(new)


if __name__ == "__main__":
    main()
