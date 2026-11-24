"""Regenerate notebooks/ from book/chapters/*.qmd (quarto convert), grouped by curriculum area."""

import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUARTO = shutil.which("quarto") or str(Path.home() / ".local/bin/quarto")


def area(n: int) -> str:
    if n <= 3:
        return "foundations"
    if n <= 7:
        return "math"
    if n <= 9:
        return "transformers"
    if n <= 11 or 17 <= n <= 20:
        return "flow_matching"
    if n <= 13:
        return "data"
    if n <= 16:
        return "system2"
    if n <= 23:
        return "inference"
    return "evaluation"


for qmd in sorted((ROOT / "book/chapters").glob("*.qmd")):
    n = int(qmd.name[:2])
    out = ROOT / "notebooks" / area(n) / f"{qmd.stem}.ipynb"
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([QUARTO, "convert", str(qmd), "--output", str(out)], check=True, capture_output=True)
    out.write_text(re.sub(r"\.\./figures/", "../../artifacts/figures/", out.read_text()))
    print(out.relative_to(ROOT))
