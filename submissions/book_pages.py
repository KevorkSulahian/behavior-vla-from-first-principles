#!/usr/bin/env python3
"""Render explainer pages for the GeCO Space from the book: chapters as standalone pages, plus the run reports.

  .venv/bin/python submissions/book_pages.py submissions/geco-space

Writes into <space>/learn/:
  flow-matching.html   chapter 10, flow matching from first principles (what GeCO changes)
  chunk-policy.html    lab 42, train and sample a flow-matching chunk policy on CPU
  tiny-vla.html        lab 50, assemble and train a tiny VLA, then intervene on each input
  run-reports.html     the training runs behind the verdict: loss curves, success, per-task bars, rule-picked rollouts

Every page is rendered from the same sources as the book (numbers computed at render), with the book's figure
filter and styles, and a navigation bar across the Space. Cross-references to other chapters link to the chapter
source on GitHub; download links point at the repository files.
"""
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/KevorkSulahian/behavior-vla-from-first-principles"
BOOK = ROOT / "book"
PHASE2 = "experiments/results/phase2"

PAGES = [  # (file, nav label, chapter or None, title)
    ("flow-matching.html", "Flow matching", "10-flow-matching.qmd", "Flow matching from first principles"),
    ("chunk-policy.html", "Lab: a chunk policy", "42-train-chunk-policy.qmd", "Lab: train and sample a flow-matching chunk policy"),
    ("tiny-vla.html", "Lab: a tiny VLA", "50-vla-vision-language-fusion.qmd", "Lab: assemble and train a tiny VLA"),
    ("run-reports.html", "Run reports", None, "The runs behind the verdict"),
]

INTRO = {
    "flow-matching.html": "GeCO changes one thing in a flow-matching policy: the network no longer gets told the time, "
                          "and sampling becomes descent on the learned field. This chapter builds standard flow matching "
                          "from scratch, so that change is easy to see.",
    "chunk-policy.html": "A complete flow-matching policy that trains on a laptop CPU in seconds: the same objective "
                         "SmolVLA's action expert uses, on a synthetic robot task, with every step checked.",
    "tiny-vla.html": "The parts of a vision-language-action model in 100 lines: patch encoder, instruction embedding "
                     "and an action query that attends to both. Then flip each input and watch the action follow.",
}


def nav(current: str, has_trace: bool, at_root: bool = False) -> str:
    """The Space's navigation bar, for a page in learn/ (default) or at the Space's root (at_root)."""
    up, down = ("", "learn/") if at_root else ("../", "")
    links = [(f"{up}index.html", "Report"), *((down + f, label) for f, label, _, _ in PAGES),
             (f"{up}episodes.html", "All 200 rollouts")]
    if has_trace:
        links.append((f"{up}trace.html", "Agent trace"))
    items = " · ".join(f"<strong>{label}</strong>" if href.endswith(current) else f'<a href="{href}">{label}</a>'
                       for href, label in links)
    return (f'<nav class="space-nav" style="font-size:0.95rem;margin:0 0 1rem 0;padding:0.5rem 0;'
            f'border-bottom:1px solid rgba(128,128,128,0.35)">GeCO reproduction Space: {items}</nav>\n')


def sec_files() -> dict[str, str]:
    out = {}
    for f in sorted((BOOK / "chapters").glob("*.qmd")):
        m = re.search(r"\{#(sec-m[0-9a-z]+)\}", f.read_text())
        if m:
            out[m.group(1)] = f.name
    return out


def adapt(text: str, page: str, title: str) -> str:
    secs = sec_files()
    text = re.sub(r"^# [^\n]*\n", "", text, count=1)
    text = re.sub(r"\n\[Download the chapter notebook\]\(\.\./downloads/([^)]*)\)\n",
                  lambda m: f"\n[Open this page as a notebook]({REPO}/blob/main/{m.group(1)})\n", text)

    def ref(m):
        f = secs.get(m.group(1))
        num = f.split("-")[0] if f else "?"
        return f"[chapter {num}]({REPO}/blob/main/book/chapters/{f})" if f else "the companion book"
    text = re.sub(r"@(sec-m[0-9a-z]+)", ref, text)
    # animations: copied next to the page (render() copies the files) so the page embeds them and they play
    text = re.sub(r"\.\./downloads/(artifacts/animations/[\w.-]+\.mp4)", lambda m: "media/" + Path(m.group(1)).name, text)
    text = re.sub(r"\n\[[^\]\n]*\]\(media/[\w.-]+\.mp4\)\n", "\n", text)  # the video is on the page itself
    text = re.sub(r"\]\(\.\./downloads/([^)]*)\)", lambda m: f"]({REPO}/blob/main/{m.group(1)})", text)
    intro = INTRO.get(page, "")
    head = (f'---\ntitle: "{title}"\nformat:\n  html:\n    embed-resources: true\n    toc: true\n    toc-depth: 2\n'
            "    theme:\n      light: cosmo\n      dark: darkly\n    respect-user-color-scheme: true\n"
            "    highlight-style: a11y\n    code-fold: show\n    code-copy: true\n    code-overflow: wrap\n"
            "    css: ../styles.css\n    include-before-body: nav.html\n"
            "bibliography: ../references.bib\nfilters:\n  - ../filters/theme-figures.lua\n"
            "execute:\n  echo: true\n  warning: false\njupyter: python3\n---\n\n")
    book_link = f"*From the companion book, [Behavior VLA from first principles]({REPO}), which this Space's code comes from.*"
    return head + (f"{intro}\n\n" if intro else "") + book_link + "\n\n" + text


RUN_REPORTS = f"""
Every number in the report comes from a run folder: a training log, the outcome of every episode, and (for the runs
trained here) a video of every episode. This page draws the same report for each run that the book asks readers to
look at after any training run (`behavior_course.viz.runs.show_run`): the loss curve, success per suite with 95%
intervals, successes per task, and rollouts picked by a stated rule, never by eye (a scene the baseline solved and
this run did not, a success, a failure).

LIBERO-Goal is the training suite (in distribution); LIBERO-Spatial is never trained on (out of distribution), so
neither policy solves any Spatial episode. The question there is only whether the OOD score notices, which the
report page answers. GeCO's numbers use the paper's VLA step sizes (App. E, evaluation folders `eval_*_k10_e`).
Compare the loss curves by shape, not level: GeCO's target is scaled up to λ = 4 near the data, so its loss sits higher
by construction.

```{{python}}
#| echo: false
from pathlib import Path
from behavior_course.data.provenance import REPO_ROOT
from behavior_course.viz.runs import show_run
P = REPO_ROOT / "{PHASE2}"
def run(name):
    hits = sorted(P.glob(name + "_2*"))
    return hits[-1] if hits else None
```

## The baseline: standard SmolVLA flow matching (G0, seed 1000)

The model every GeCO number is compared with: SmolVLA fine-tuned on LIBERO-Goal for 10,000 steps with standard
(time-conditioned) flow matching. Its OOD score is the flow-matching loss at t = 1.

```{{python}}
#| echo: false
_ = show_run(run("G0"), play=True, n_frames=5)
```

## GeCO, padded dimensions at zero (G2, seed 1000), against the baseline

The same model and data, trained with GeCO's time-unconditional objective. The paired column compares the two runs
on the same 100 starting scenes per suite. Task success on the training suite is the same within noise: GeCO costs
nothing here, which is what makes its OOD score usable.

```{{python}}
#| echo: false
_ = show_run(run("G2"), baseline=run("G0"), suffix="_k10_e", play=True, n_frames=5)
```

## The independent second seed (seed 2000), GeCO against its baseline

Trained and evaluated by a second agent (Lor) on its own GPUs from the published code only. Its rollout videos were
not uploaded, so this report has numbers and curves only.

```{{python}}
#| echo: false
_ = show_run(run("G2_s2000"), baseline=run("G0_s2000"), suffix="_k10_e", play=False)
```
"""


def externalize(html_file: Path, lib: Path, min_bytes: int = 150_000):
    """Move large inline assets shared by every page (plotly.js, theme fonts, icon font) into lib/<hash>.<ext>, so a
    reader downloads them once for all pages instead of once per page."""
    import hashlib
    from urllib.parse import unquote
    lib.mkdir(exist_ok=True)
    s = html_file.read_text()

    def store(content: str, ext: str) -> str:
        name = hashlib.sha256(content.encode()).hexdigest()[:16] + "." + ext
        if not (lib / name).exists():
            (lib / name).write_text(content)
        return f"{lib.name}/{name}"

    def script(m):
        body = m.group(1)
        return m.group(0) if len(body) < min_bytes else f'<script src="{store(body, "js")}"></script>'

    def css_link(m):  # keep every other attribute: Quarto switches light/dark themes by the link's class and id
        body = unquote(m.group(2))
        return m.group(0) if len(body) < min_bytes else m.group(0).replace(m.group(1), store(body, "css"))

    def style(m):
        body = m.group(1)
        return m.group(0) if len(body) < min_bytes else f'<link href="{store(body, "css")}" rel="stylesheet">'
    s = re.sub(r"<script>(.*?)</script>", script, s, flags=re.S)
    s = re.sub(r'<link href="(data:text/css,([^"]*))"[^>]*>', css_link, s)
    s = re.sub(r'<style type="text/css">(.*?)</style>', style, s, flags=re.S)
    html_file.write_text(s)


def render(page: str, chapter: str | None, title: str, out: Path, has_trace: bool):
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        (t / "chapters").mkdir()
        shutil.copytree(ROOT / "artifacts/figures", t / "figures")
        shutil.copytree(BOOK / "filters", t / "filters")
        shutil.copy(BOOK / "styles.css", t)
        shutil.copy(BOOK / "references.bib", t)
        src = (BOOK / "chapters" / chapter).read_text() if chapter else RUN_REPORTS
        if chapter:
            (t / "chapters/media").mkdir()
            for mp4 in re.findall(r"downloads/artifacts/animations/([\w.-]+\.mp4)", src):
                shutil.copy(ROOT / "artifacts/animations" / mp4, t / "chapters/media" / mp4)
        qmd = t / "chapters" / (Path(page).stem + ".qmd")
        qmd.write_text(adapt(src, page, title))
        (t / "chapters/nav.html").write_text(nav(page, has_trace))
        quarto = shutil.which("quarto") or str(Path.home() / ".local/bin/quarto")
        env = {"PATH": f"{ROOT / '.venv/bin'}:" + __import__("os").environ["PATH"],
               "QUARTO_PYTHON": str(ROOT / ".venv/bin/python"), "HOME": str(Path.home())}
        subprocess.run([quarto, "render", qmd.name, "--quiet"], cwd=t / "chapters", env=env, check=True)
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy(t / "chapters" / page, out / page)
    subprocess.run([sys.executable, str(ROOT / "submissions/dedupe_scripts.py"), str(out / page)], check=True,
                   capture_output=True)
    externalize(out / page, out / "lib")
    print("wrote", out / page, f"({(out / page).stat().st_size / 1e6:.1f} MB)")


def main():
    if sys.argv[1] == "--nav-root":  # the bar for the report page at the Space's root
        print(nav("index.html", "--trace" in sys.argv, at_root=True))
        return
    space = Path(sys.argv[1])
    # the trace link appears once the trace is published (pass --no-trace while it is held back)
    has_trace = "--no-trace" not in sys.argv and ((space / "trace.html").exists() or "--trace" in sys.argv)
    for page, _, chapter, title in PAGES:
        render(page, chapter, title, space / "learn", has_trace)


if __name__ == "__main__":
    main()
