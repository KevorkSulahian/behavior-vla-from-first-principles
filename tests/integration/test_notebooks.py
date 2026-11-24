"""Tier 0: notebooks parse. Tier 1 (slow): notebooks execute top to bottom."""
from pathlib import Path

import nbformat
import pytest

NBS = sorted((Path(__file__).resolve().parents[2] / "notebooks").rglob("*.ipynb"))


@pytest.mark.parametrize("nb", NBS, ids=[p.name for p in NBS])
def test_notebook_valid(nb):
    nbformat.validate(nbformat.read(nb, as_version=4))


@pytest.mark.slow
@pytest.mark.parametrize("nb", NBS, ids=[p.name for p in NBS])
def test_notebook_executes(nb):
    from nbclient import NotebookClient
    n = nbformat.read(nb, as_version=4)
    NotebookClient(n, timeout=300, kernel_name="python3", resources={"metadata": {"path": str(nb.parent)}}).execute()
