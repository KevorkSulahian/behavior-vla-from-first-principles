"""Gate A: registry schema, pinned commits, and traceability coverage."""
from behavior_course.data import provenance as P


def test_claims_valid():
    claims = P.load_claims()
    assert P.validate_claims(claims) == []
    assert len(claims) >= 50


def test_every_claim_in_traceability():
    ids = {c["id"] for c in P.load_claims()}
    rows = P.load_traceability()
    assert set(rows[0].keys()) == set(P.TRACE_COLUMNS)
    assert {r["claim_id"] for r in rows} == ids


def test_all_conflicts_listed_in_ledger():
    ledger = (P.REPO_ROOT / "research" / "contradictions.md").read_text()
    for c in P.load_claims():
        if c["status"] == "CONFLICT":
            assert c["id"] in ledger, c["id"]


def test_validator_catches_bad_record():
    bad = [{"id": "X", "status": "VERIFIED_CODE", "claim": "x"}]
    assert P.validate_claims(bad)
