import runpy
from pathlib import Path


def test_numbers_in_the_paper_match_the_results(monkeypatch):
    root = Path(__file__).parents[1]
    monkeypatch.chdir(root)
    runpy.run_path(str(root / "scripts/check_paper.py"), run_name="__main__")
