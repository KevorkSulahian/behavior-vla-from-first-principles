#!/usr/bin/env bash
# Build and scrub the static Hugging Face Space for the rendered Quarto book.
# Output: submissions/book-space/ (ready for `hf upload ... --repo-type=space`).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/submissions/book-space"
SITE="$ROOT/book/_site"
PY="$ROOT/.venv/bin/python"

if [ ! -f "$SITE/index.html" ]; then
  echo "book/_site/index.html not found; run 'make book' first." >&2
  exit 1
fi

# Preserve README.md, refresh everything else from book/_site
TMP_README="$(mktemp)"
cp "$OUT/README.md" "$TMP_README"
rm -rf "$OUT"
mkdir -p "$OUT"
cp -a "$SITE/." "$OUT/"
mv "$TMP_README" "$OUT/README.md"

# Rewrite links to the personal GitHub repo to local Space paths (pseudonymous Hub account)
"$PY" - "$OUT" <<'PY'
import re
import sys
from pathlib import Path

out = Path(sys.argv[1])
pattern = re.compile(r"https://github\.com/KevorkSulahian/behavior-vla-from-first-principles/(?:tree|blob)/main/")
for html in out.rglob("*.html"):
    text = html.read_text(errors="replace")
    if "KevorkSulahian" not in text:
        continue
    depth = len(html.relative_to(out).parts) - 1
    prefix = "../" * depth
    new = pattern.sub(f"{prefix}downloads/", text)
    new = new.replace("https://github.com/KevorkSulahian/behavior-vla-from-first-principles", "#")
    html.write_text(new)
PY

# Bundle code/ch08..ch23 and src/minivla so rewritten links resolve inside the Space
mkdir -p "$OUT/downloads/code" "$OUT/downloads/src"
cp -a "$ROOT/code/README.md" "$OUT/downloads/code/"
for d in "$ROOT"/code/ch*; do
  [ -d "$d" ] && cp -a "$d" "$OUT/downloads/code/"
done
rm -rf "$OUT"/downloads/code/ch*/__pycache__
cp -a "$ROOT/src/minivla" "$OUT/downloads/src/"
rm -rf "$OUT/downloads/src/minivla/__pycache__"

# Scrub any personal terms / paths and verify clean
"$PY" "$ROOT/submissions/scrub.py" "$OUT"
"$PY" "$ROOT/submissions/scrub.py" --check "$OUT"

echo "Built and scrubbed Space in $OUT ($(du -sh "$OUT" | cut -f1))."
