import pytest


def test_trace_beta(ex):
    t = ex("ex00_trace_claim").trace("C-CORR-003")
    assert t["status"] == "VERIFIED_CODE" and "ca556f74" in t["permalink"] and t["paper"] == "5.3"


def test_missing(ex):
    with pytest.raises(KeyError):
        ex("ex00_trace_claim").trace("C-NOPE")
