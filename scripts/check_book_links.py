"""Check local navigation, evidence, downloads and illustrations in both book editions."""
import json
import re
from html.parser import HTMLParser
from urllib.parse import unquote, urlsplit

from build_notebooks import BOOK, chapter_paths, notebook_for


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.links = []
        self.ids = set()
        self.feed(path.read_text())

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.add(attrs["id"])
        attribute = {"a": "href", "img": "src", "video": "src"}.get(tag)
        if attribute and attribute in attrs:
            self.links.append(attrs[attribute])


def main():
    site = BOOK / "_site"
    pages = {p.resolve(): Page(p) for p in [*site.glob("*.html"), *(site / "chapters").glob("*.html")]}
    issues = []
    for chapter in chapter_paths():
        notebook = notebook_for(chapter)
        html = site / "chapters" / chapter.with_suffix(".html").name
        page = pages[html.resolve()]
        download = "../downloads/" + str(notebook.relative_to(BOOK.parent))
        if download not in page.links or (html.parent / download).read_bytes() != notebook.read_bytes():
            issues.append(f"{chapter.name}: missing or stale download")
        for cell in json.loads(notebook.read_text())["cells"]:
            if cell["cell_type"] == "markdown":
                for link in re.findall(r"\]\(([^)\s]+)\)", "".join(cell["source"])):
                    url = urlsplit(link)
                    if not url.scheme and not url.netloc and url.path and not (notebook.parent / unquote(url.path)).exists():
                        issues.append(f"{notebook.name}: {link}")
    for path, page in pages.items():
        for link in page.links:
            url = urlsplit(link)
            if url.scheme or url.netloc or link == "#":
                continue
            dest = (path.parent / unquote(url.path)).resolve() if url.path else path
            if not dest.exists() or (url.fragment and dest in pages and unquote(url.fragment) not in pages[dest].ids):
                issues.append(f"{path.name}: {link}")
    if issues:
        raise SystemExit("\n".join(sorted(set(issues))))
    print(f"Verified local links and downloads for {len(chapter_paths())} chapters.")


if __name__ == "__main__":
    main()
