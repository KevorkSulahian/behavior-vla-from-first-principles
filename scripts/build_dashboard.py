"""Module 00 deliverable: render the provenance dashboard from research/claims.yaml."""
from behavior_course.data.provenance import (
    REPO_ROOT,
    load_claims,
    render_dashboard,
    validate_claims,
)

claims = load_claims()
problems = validate_claims(claims)
if problems:
    raise SystemExit("claims.yaml invalid:\n" + "\n".join(problems))
print(render_dashboard(claims, REPO_ROOT / "artifacts" / "tables" / "provenance_dashboard.html"))
