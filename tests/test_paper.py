import runpy
import shutil
from pathlib import Path

import pytest


@pytest.mark.skipif(shutil.which("pdftotext") is None, reason="pdftotext (Poppler) is missing")
def test_numbers_in_the_paper_match_the_results(monkeypatch):
    root = Path(__file__).parents[1]
    monkeypatch.chdir(root)
    monkeypatch.syspath_prepend(str(root / "scripts"))
    runpy.run_path(str(root / "scripts/check_paper.py"), run_name="__main__")
