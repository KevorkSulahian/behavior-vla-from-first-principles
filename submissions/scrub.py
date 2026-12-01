#!/usr/bin/env python3
"""Remove personal data from files before they are published (hackathon rule: scrub logs and traces).

  python3 submissions/scrub.py FILE_OR_DIR [...]          # rewrite text files in place
  python3 submissions/scrub.py --check FILE_OR_DIR [...]  # only report remaining hits (exit 1 if any)

Replacements come from SCRUB_PATTERNS below plus the private terms in submissions/scrub_terms.txt (one per line,
not committed; e.g. the owner's email, full name, machine user name, Modal workspace).
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRUB_PATTERNS = [
    (r"(?<![\\\w.+-])[\w.+-]+@[\w-]+\.[\w.-]+", "<email>"),            # any email address (not after a backslash: escaped "\n@decorator")
    (r"/home/[^/\s\"']+/behavior-vla-from-first-principles", "<repo>"),  # local checkout path
    (r"/home/[^/\s\"']+", "<home>"),                                   # any other home path
    (r"/tmp/claude-\d+/[^\s\"']*", "<tmp>"),                            # agent scratch paths
    (r"modal\.com/apps/[\w-]+/", "modal.com/apps/<workspace>/"),       # Modal workspace in app URLs
    (r"hf_[A-Za-z0-9]{30,}", "<hf-token>"),                            # HF tokens, if any slipped in
    (r"(?i)(ak|as)-[A-Za-z0-9]{20,}", "<modal-token>"),                # Modal token ids/secrets
    (r"token-flow/tf-[A-Za-z0-9]+", "token-flow/<redacted>"),          # Modal login links
]
TEXT = {".py", ".md", ".json", ".jsonl", ".log", ".txt", ".out", ".sh", ".yaml", ".yml", ".toml", ".qmd", ".html"}


def patterns():
    pats = [(re.compile(p), r) for p, r in SCRUB_PATTERNS]
    terms = HERE / "scrub_terms.txt"
    if terms.exists():
        for t in terms.read_text().splitlines():
            if t.strip() and not t.startswith("#"):
                pats.append((re.compile(re.escape(t.strip()), re.I), "<redacted>"))
    return pats


def scrub_str(s, pats):
    for p, r in pats:
        s = p.sub(r, s)
    return s


def scrub_obj(o, pats):
    """Scrub every string inside parsed JSON, so replacements never break escaping."""
    if isinstance(o, str):
        return scrub_str(o, pats)
    if isinstance(o, list):
        return [scrub_obj(x, pats) for x in o]
    if isinstance(o, dict):
        return {scrub_str(k, pats): scrub_obj(v, pats) for k, v in o.items()}
    return o


def scrub_text(f, s, pats):
    """JSON / JSONL are scrubbed structurally (string values), everything else as plain text."""
    if f.suffix == ".jsonl":
        return "".join(json.dumps(scrub_obj(json.loads(l), pats), ensure_ascii=False) + "\n"
                       for l in s.splitlines() if l.strip())
    if f.suffix == ".json":
        try:
            return json.dumps(scrub_obj(json.loads(s), pats), ensure_ascii=False, indent=1)
        except json.JSONDecodeError:
            pass
    return scrub_str(s, pats)


def strings(f, s):
    """The text the patterns should see: decoded strings for JSON / JSONL, the raw text otherwise."""
    def walk(o):
        if isinstance(o, str):
            yield o
        elif isinstance(o, list):
            for x in o:
                yield from walk(x)
        elif isinstance(o, dict):
            for k, v in o.items():
                yield k
                yield from walk(v)
    try:
        if f.suffix == ".jsonl":
            return [x for l in s.splitlines() if l.strip() for x in walk(json.loads(l))]
        if f.suffix == ".json":
            return list(walk(json.loads(s)))
    except json.JSONDecodeError:
        pass
    return [s]


def files(args):
    for a in args:
        p = Path(a)
        yield from (f for f in (p.rglob("*") if p.is_dir() else [p]) if f.is_file() and f.suffix in TEXT)


def main():
    check = "--check" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--check"]
    pats, hits = patterns(), 0
    for f in files(args):
        s = f.read_text(errors="replace")
        n = sum(len(p.findall(x)) for x in strings(f, s) for p, _ in pats)
        if not n:
            continue
        hits += n
        if check:
            print(f"{f}: {n} hits")
        else:
            f.write_text(scrub_text(f, s, pats))
            print(f"scrubbed {f}: {n}")
    if check and hits:
        sys.exit(1)
    print("clean" if check else f"done, {hits} replacements")


if __name__ == "__main__":
    main()
