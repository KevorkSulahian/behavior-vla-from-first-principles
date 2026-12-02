#!/usr/bin/env python3
"""Keep only the first copy of each identical large inline <script> in a self-contained HTML page.

  python3 submissions/dedupe_scripts.py PAGE.html

Quarto's embed-resources inlines plotly.js once per chart (4.8 MB each); the copies are byte-identical, and the
first one defines window.Plotly for every chart after it, so the rest can go.
"""
import hashlib
import re
import sys
from pathlib import Path

p = Path(sys.argv[1])
s = p.read_text()
seen, removed = set(), 0


def keep_first(m):
    global removed
    body = m.group(0)
    if len(body) < 200_000:
        return body
    h = hashlib.sha256(body.encode()).hexdigest()
    if h in seen:
        removed += 1
        return ""
    seen.add(h)
    return body


out = re.sub(r"<script[^>]*>.*?</script>", keep_first, s, flags=re.S)
p.write_text(out)
print(f"{p}: removed {removed} duplicate scripts, {len(s) / 1e6:.1f} MB -> {len(out) / 1e6:.1f} MB")
