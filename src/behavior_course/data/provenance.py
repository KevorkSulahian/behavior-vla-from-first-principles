"""Module 00 — the claim registry as executable data.

research/claims.yaml is the source of truth for every material technical statement.
This module loads it, validates it, and builds the provenance dashboard.
"""

from __future__ import annotations

import csv
import html
from collections import Counter
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]

STATUSES = {
    "VERIFIED_CODE", "VERIFIED_PRIMARY_DOC", "VERIFIED_TRANSCRIPT", "VERIFIED_CHECKPOINT",
    "CONFLICT", "TOY_ANALOGUE", "PROPOSED_ABLATION", "OPTIONAL_EXTENSION", "UNVERIFIED",
}
CLAIM_FIELDS = [
    "id", "claim", "status", "transcript_timestamp", "paper_section", "paper_equation", "repo",
    "commit", "file", "symbol", "permalink", "external_source", "verified_date",
    "verifier_notes", "lesson_ids", "tests", "open_questions",
]
TRACE_COLUMNS = [
    "claim_id", "concept", "transcript_timestamp", "paper_section", "equation", "repo", "commit",
    "file", "symbol", "permalink", "lesson", "educational_code", "historical_code", "unit_test",
    "integration_test", "figure", "exercise", "verification_status", "conflict_notes",
]
PINNED_COMMITS = {
    "IliaLarchenko/behavior-1k-solution": "ca556f74a455cef7987a2be4537b5ac85cc56dd7",
    "StanfordVL/BEHAVIOR-1K": "684a83050ddd398de231e6aa7fc605bc34458d4b",
    "wensi-ai/openpi": "01177e0242a1c7e8fad2547caa0e987def614cda",
}


def load_claims(path: Path | None = None) -> list[dict]:
    path = path or REPO_ROOT / "research" / "claims.yaml"
    return yaml.safe_load(path.read_text())["claims"]


def validate_claims(claims: list[dict]) -> list[str]:
    """Return a list of human-readable problems (empty list == valid)."""
    problems = []
    seen = set()
    for c in claims:
        cid = c.get("id", "<missing id>")
        missing = [f for f in CLAIM_FIELDS if f not in c]
        if missing:
            problems.append(f"{cid}: missing fields {missing}")
        if cid in seen:
            problems.append(f"{cid}: duplicate id")
        seen.add(cid)
        if c.get("status") not in STATUSES:
            problems.append(f"{cid}: bad status {c.get('status')!r}")
        if c.get("status") == "VERIFIED_CODE":
            if not (c.get("file") and c.get("symbol") and c.get("commit")):
                problems.append(f"{cid}: VERIFIED_CODE requires file, symbol, commit")
            repo = c.get("repo")
            if repo in PINNED_COMMITS and c.get("commit") != PINNED_COMMITS[repo]:
                problems.append(f"{cid}: commit is not the pinned commit for {repo}")
            if c.get("permalink") and c["commit"] not in c["permalink"]:
                problems.append(f"{cid}: permalink does not embed the pinned commit")
        if c.get("status") == "VERIFIED_TRANSCRIPT" and not c.get("transcript_timestamp"):
            problems.append(f"{cid}: VERIFIED_TRANSCRIPT requires transcript_timestamp")
        if c.get("status") == "VERIFIED_PRIMARY_DOC" and not (c.get("paper_section") or c.get("external_source")):
            problems.append(f"{cid}: VERIFIED_PRIMARY_DOC requires paper_section or external_source")
        if c.get("status") == "CONFLICT" and not c.get("verifier_notes"):
            problems.append(f"{cid}: CONFLICT requires verifier_notes describing each version")
    return problems


def load_traceability(path: Path | None = None) -> list[dict]:
    path = path or REPO_ROOT / "research" / "traceability.csv"
    with path.open() as f:
        return list(csv.DictReader(f))


def status_counts(claims: list[dict]) -> Counter:
    return Counter(c["status"] for c in claims)


def render_dashboard(claims: list[dict], out: Path) -> Path:
    """Write a self-contained, filterable HTML provenance dashboard (no external JS)."""
    counts = status_counts(claims)
    rows = []
    for c in claims:
        link = c.get("permalink") or c.get("external_source") or ""
        link_html = f'<a href="{html.escape(link)}">source</a>' if link.startswith("http") else html.escape(link)
        rows.append(
            "<tr data-status='{s}'><td>{id}</td><td><span class='st st-{s}'>{s}</span></td>"
            "<td>{claim}</td><td>{ts}</td><td>{sec}</td><td><code>{file}</code><br><code>{sym}</code></td>"
            "<td>{link}</td><td>{notes}</td></tr>".format(
                s=html.escape(c["status"]), id=html.escape(c["id"]), claim=html.escape(c["claim"]),
                ts=html.escape(str(c.get("transcript_timestamp") or "")),
                sec=html.escape(str(c.get("paper_section") or "")),
                file=html.escape(str(c.get("file") or "")), sym=html.escape(str(c.get("symbol") or "")),
                link=link_html, notes=html.escape(str(c.get("verifier_notes") or "")),
            )
        )
    chips = " ".join(
        f"<button onclick=\"f('{s}')\">{s} ({n})</button>" for s, n in sorted(counts.items())
    )
    doc = f"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Provenance Dashboard</title><style>
body{{font:14px/1.45 system-ui,sans-serif;margin:16px;background:#fff;color:#1b1b1b}}
table{{border-collapse:collapse;width:100%}}td,th{{border-bottom:1px solid #ddd;padding:6px;vertical-align:top;text-align:left}}
th{{position:sticky;top:0;background:#f6f6f6}}.st{{font-size:11px;padding:1px 5px;border-radius:4px;background:#eee;white-space:nowrap}}
.st-CONFLICT{{background:#fde2e1}}.st-VERIFIED_CODE{{background:#dff3e4}}.st-VERIFIED_PRIMARY_DOC{{background:#e1ecfd}}
.st-VERIFIED_TRANSCRIPT{{background:#fff3cd}}.st-VERIFIED_CHECKPOINT{{background:#e8e1fd}}
button{{margin:2px;padding:3px 8px}}code{{font-size:12px}}
</style></head><body>
<h1>Provenance dashboard</h1>
<p>Generated from <code>research/claims.yaml</code> by <code>scripts/build_dashboard.py</code>.
{len(claims)} claims. Filter: <button onclick="f('')">all</button> {chips}</p>
<table><thead><tr><th>id</th><th>status</th><th>claim</th><th>transcript</th><th>paper</th><th>code</th><th>link</th><th>notes</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
<script>function f(s){{document.querySelectorAll('tbody tr').forEach(r=>r.style.display=(!s||r.dataset.status===s)?'':'none')}}</script>
</body></html>"""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc)
    return out
