"""C-SRC-001/002: the historical clone must stay at the frozen revisions."""
import subprocess

PINS = {
    ".": "ca556f74a455cef7987a2be4537b5ac85cc56dd7",
    "BEHAVIOR-1K": "684a83050ddd398de231e6aa7fc605bc34458d4b",
    "openpi": "01177e0242a1c7e8fad2547caa0e987def614cda",
}


def test_pinned_revisions(upstream):
    for sub, sha in PINS.items():
        head = subprocess.check_output(["git", "-C", str(upstream / sub), "rev-parse", "HEAD"], text=True).strip()
        assert head == sha, f"{sub} drifted: {head}"


def test_openpi_is_wensi_fork(upstream):
    assert "wensi-ai/openpi" in (upstream / ".gitmodules").read_text()
