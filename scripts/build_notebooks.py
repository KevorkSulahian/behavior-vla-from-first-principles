"""Convert configured Quarto chapters, check coverage, or stage their downloadable files."""
import argparse
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
BOOK = ROOT / "book"
QUARTO = shutil.which("quarto") or str(Path.home() / ".local/bin/quarto")


def chapter_paths():
    config = yaml.safe_load((BOOK / "_quarto.yml").read_text())
    paths = []
    for item in config["book"]["chapters"]:
        entries = item["chapters"] if isinstance(item, dict) else [item]
        paths.extend(BOOK / name for name in entries if name.startswith("chapters/"))
    return paths


def notebook_for(chapter):
    link = re.search(r"\(../downloads/(notebooks/[\w/-]+\.ipynb)\)", chapter.read_text())
    if not link:
        raise ValueError(f"Missing notebook download in {chapter.name}")
    target = ROOT / link[1]
    if target.stem != chapter.stem:
        raise ValueError(f"Notebook name disagrees with {chapter.name}")
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--check", action="store_true")
    actions.add_argument("--stage", action="store_true")
    args = parser.parse_args()
    chapters = chapter_paths()
    targets = {chapter: notebook_for(chapter) for chapter in chapters}
    anchors = {re.search(r"\{#(sec-[\w-]+)", p.read_text())[1]: out for p, out in targets.items()}
    for chapter, target in targets.items():
        if args.stage:
            links = re.findall(r"\(../downloads/([\w./-]+)\)", chapter.read_text())
            for link in links:
                dest = BOOK / "downloads" / link
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / link, dest)
        elif not args.check:
            target.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run([QUARTO, "convert", str(chapter), "--output", str(target)], check=True)
            notebook = json.loads(target.read_text())
            for cell in notebook["cells"]:
                if cell["cell_type"] != "markdown":
                    continue
                source = "".join(cell["source"])
                source = re.sub(r"\[Download the chapter notebook\]\([^)]*\)", "", source)
                source = source.replace("../figures/", "../../artifacts/figures/").replace("../downloads/", "../../")
                source = source.replace("../prerequisites.qmd", "../../book/prerequisites.qmd")
                def chapter_link(match, parent=target.parent):
                    other = anchors[match[1]]
                    return f"[Chapter {other.stem[:2]}]({os.path.relpath(other, parent)})"
                source = re.sub(r"@(sec-m[\w-]+)", chapter_link, source)
                source = re.sub(r"(?m)^:::.*?title=\"([^\"]+)\".*$", r"**\1**", source)
                source = re.sub(r"(?m)^:::.*$|<!-- layout: v2 -->", "", source)
                source = re.sub(r"\{(?:#sec-|fig-alt=|\.claim)[^}]*\}", "", source)
                source = re.sub(r"\s*\[@[\w-]+\]", "", source)  # direct reading links remain
                source = source.replace("{mermaid}", "mermaid")
                cell["source"] = source.splitlines(keepends=True)
            target.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n")
        if not target.is_file():
            raise FileNotFoundError(target)
    print(f"{len(chapters)} configured chapters have notebooks.")


if __name__ == "__main__":
    main()
