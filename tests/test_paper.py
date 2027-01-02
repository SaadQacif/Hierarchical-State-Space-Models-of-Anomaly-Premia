import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from check_paper import plain, upward  # noqa: E402


@pytest.mark.skipif(shutil.which("pdftotext") is None, reason="pdftotext (Poppler) is missing")
def test_numbers_in_the_paper_match_the_results(monkeypatch):
    monkeypatch.chdir(ROOT)
    runpy.run_path(str(ROOT / "scripts/check_paper.py"), run_name="__main__")


def test_the_comparison_keeps_digits_and_signs():
    printed = plain("the esti-\nmated slope is \u22120.28, not 0.38")
    assert plain("estimated slope is $-0.28$") in printed
    assert plain("estimated slope is $0.28$") not in printed
    assert plain("not 0.39") not in printed


def test_bounds_are_rounded_up():
    assert upward(0.01201) == "0.013" and upward(2.4921, 2) == "2.50" and upward(0.012) == "0.012"


def test_no_source_of_the_paper_is_tracked():
    command = ["git", "ls-files", "*.tex", "*.bib"]
    assert subprocess.run(command, cwd=ROOT, capture_output=True, text=True).stdout == ""
