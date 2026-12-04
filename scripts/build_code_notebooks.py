"""Build and execute the notebooks in code/chNN/ from their percent-format sources.

Each `code/chNN/exercise-solutions.py` is a plain Python file with cells marked `# %%` (code) and `# %% [markdown]`
(markdown, every line starting with `# `). This script turns it into `exercise-solutions.ipynb`, runs it from the
repository root, and saves it with its outputs, so the notebook on GitHub shows the results.

  python3 scripts/build_code_notebooks.py            # all chapters
  python3 scripts/build_code_notebooks.py ch08       # one chapter
"""
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]


def cells_from_percent(text: str):
    cells, kind, lines = [], None, []

    def flush():
        body = "\n".join(lines).strip("\n")
        if kind == "markdown":
            body = "\n".join(ln[2:] if ln.startswith("# ") else ln.lstrip("#") for ln in body.splitlines())
            cells.append(nbformat.v4.new_markdown_cell(body))
        elif kind == "code" and body:
            cells.append(nbformat.v4.new_code_cell(body))

    for line in text.splitlines():
        if line.startswith("# %%"):
            flush()
            kind, lines = ("markdown" if "[markdown]" in line else "code"), []
        else:
            lines.append(line)
    flush()
    return cells


def build(source: Path):
    nb = nbformat.v4.new_notebook(cells=cells_from_percent(source.read_text()))
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
    target = source.with_suffix(".ipynb")
    nbformat.write(nb, target)
    print("wrote", target.relative_to(ROOT))


def main():
    only = set(sys.argv[1:])
    for source in sorted(ROOT.glob("code/ch*/exercise-solutions.py")):
        if not only or source.parent.name in only:
            build(source)


if __name__ == "__main__":
    main()
