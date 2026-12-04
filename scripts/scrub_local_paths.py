"""Replace the local home directory in tracked text files with repository-relative or ~ paths.

Run logs, run.json command lines and LeRobot's eval_info.json record absolute paths of the machine that produced them
(the checkout, caches, a conda install). They carry no information a reader needs, and a home directory is personal
data in a public repository. Code that reads these files uses only the last path parts (videos/<suite>_<task>/<file>),
so relative paths keep working.

  python3 scripts/scrub_local_paths.py           # rewrite tracked files in place
  python3 scripts/scrub_local_paths.py --check   # exit 1 if any tracked text file still contains a home path
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOME = str(Path.home())
RULES = [(re.escape(str(ROOT)) + "/", ""), (re.escape(str(ROOT)) + r"(?![\w.-])", "."), (re.escape(HOME) + "/", "~/")]


def tracked_text_files():
    out = subprocess.run(["git", "grep", "-I", "-l", "-F", HOME], cwd=ROOT, capture_output=True, text=True).stdout
    return [ROOT / p for p in out.splitlines() if p and not p.endswith("scrub_local_paths.py")]


def main():
    files = tracked_text_files()
    if "--check" in sys.argv:
        for f in files:
            print(f.relative_to(ROOT))
        sys.exit(1 if files else 0)
    for f in files:
        # newline="" keeps every \r and \r\n as it is (progress bars in logs use bare \r); text mode would turn them
        # into \n and rewrite the whole file
        with open(f, encoding="utf-8", newline="") as fh:
            t = fh.read()
        for pat, rep in RULES:
            t = re.sub(pat, rep, t)
        with open(f, "w", encoding="utf-8", newline="") as fh:
            fh.write(t)
    left = tracked_text_files()
    print(f"rewrote {len(files)} files; {len(left)} still contain the home path")
    for f in left:
        print("  ", f.relative_to(ROOT))


if __name__ == "__main__":
    main()
