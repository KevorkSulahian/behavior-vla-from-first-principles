"""Check every rendered book page for horizontal page overflow at phone and desktop widths.

A page overflows when its document is wider than the viewport, so the reader has to scroll sideways. Wide tables and
code blocks that scroll inside their own box are fine; only the page itself is checked. For each overflowing page the
widest offending elements are listed.

  python3 scripts/check_overflow.py            # after `make book`; exits 1 if any page overflows
  python3 scripts/check_overflow.py --widths 390,1200
Needs the `playwright` Python package; set CHROMIUM=/path/to/chrome to use an already installed browser build.
"""
import argparse
import os
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

SITE = Path(__file__).resolve().parents[1] / "book" / "_site"

MEASURE = """() => {
  const vw = document.documentElement.clientWidth;
  const over = document.documentElement.scrollWidth - vw;
  const culprits = [];
  if (over > 1) {
    for (const el of document.querySelectorAll('body *')) {
      const r = el.getBoundingClientRect();
      if (r.right > vw + 1 && r.width > 0) {
        let p = el.parentElement, clipped = false;
        while (p) {  // inside a box that scrolls or clips horizontally: not a page overflow
          const s = getComputedStyle(p);
          if (['auto', 'scroll', 'hidden', 'clip'].includes(s.overflowX)) { clipped = true; break; }
          p = p.parentElement;
        }
        if (!clipped) culprits.push([Math.round(r.right - vw), el.tagName.toLowerCase() + (el.id ? '#' + el.id : '') +
                                     (el.className && typeof el.className === 'string' ? '.' + el.className.split(' ')[0] : '')]);
      }
    }
  }
  culprits.sort((a, b) => b[0] - a[0]);
  return {over, culprits: culprits.slice(0, 3)};
}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", default="390,1200")
    a = ap.parse_args()
    widths = [int(w) for w in a.widths.split(",")]
    pages = sorted([*SITE.glob("*.html"), *(SITE / "chapters").glob("*.html")])
    bad = []
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.environ.get("CHROMIUM") or None)
        for w in widths:
            page = browser.new_page(viewport={"width": w, "height": 900})
            for f in pages:
                page.goto(f.as_uri(), wait_until="load")
                page.wait_for_timeout(300)  # let Plotly size its figures
                r = page.evaluate(MEASURE)
                if r["over"] > 1:
                    bad.append((w, f.relative_to(SITE), r["over"], r["culprits"]))
            page.close()
        browser.close()
    for w, f, over, culprits in bad:
        print(f"{w}px  {f}: {over}px too wide; widest: {culprits}")
    print(f"Checked {len(pages)} pages at {widths} px: {len(bad)} overflow.")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
