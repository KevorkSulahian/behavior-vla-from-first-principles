#!/usr/bin/env python3
"""Remove personal data from files before they are published (hackathon rule: scrub logs and traces).

  python3 submissions/scrub.py FILE_OR_DIR [...]          # rewrite text files in place
  python3 submissions/scrub.py --check FILE_OR_DIR [...]  # only report remaining hits (exit 1 if any)

Replacements come from SCRUB_PATTERNS below plus the private terms in submissions/scrub_terms.txt (one per line,
not committed; e.g. the owner's email, full name, machine user name, Modal workspace).
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRUB_PATTERNS = [
    (r"[\w.+-]+@[\w-]+\.[\w.-]+", "<email>"),                        # any email address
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
        n = sum(len(p.findall(s)) for p, _ in pats)
        if not n:
            continue
        hits += n
        if check:
            print(f"{f}: {n} hits")
        else:
            for p, r in pats:
                s = p.sub(r, s)
            f.write_text(s)
            print(f"scrubbed {f}: {n}")
    if check and hits:
        sys.exit(1)
    print("clean" if check else f"done, {hits} replacements")


if __name__ == "__main__":
    main()
