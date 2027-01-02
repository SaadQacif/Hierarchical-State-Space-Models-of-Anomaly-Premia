"""Compare a rerun of the holdout with the stored result.

    python scripts/compare_holdout.py FOLDER

FOLDER is the results folder of another run of the frozen commit. Verdicts, counts and names have
to be equal and numbers have to agree to a relative difference of one part in a million, since
another processor may round differently. The record of when and where the run took place is left
out. Used by .github/workflows/reproduce.yml.
"""

import csv
import json
import math
import sys
from pathlib import Path

TOLERANCE = 1e-6


def differences(here, there, where: str = "") -> list[tuple[str, float]]:
    """Every number with its relative difference; anything else has to be equal."""
    if isinstance(here, dict) and isinstance(there, dict):
        if here.keys() != there.keys():
            return [(f"{where}: other fields", math.inf)]
        return [d for k in here for d in differences(here[k], there[k], f"{where}/{k}")]
    if isinstance(here, list) and isinstance(there, list):
        if len(here) != len(there):
            return [(f"{where}: other length", math.inf)]
        pairs = enumerate(zip(here, there, strict=True))
        return [d for k, (x, y) in pairs for d in differences(x, y, f"{where}/{k}")]
    if isinstance(here, float) and isinstance(there, float):
        return [(where, abs(here - there) / max(abs(here), abs(there), 1e-3))]
    return [(where, 0.0 if here == there else math.inf)]


def read(folder: Path) -> dict:
    result = json.loads((folder / "holdout.json").read_text())
    del result["provenance"]

    def number(text: str) -> float | str:
        try:
            return float(text)
        except ValueError:
            return text

    with (folder / "holdout_scores.csv").open() as file:
        rows = [{k: number(v) for k, v in row.items()} for row in csv.DictReader(file)]
    return {"result": result, "scores": rows}


def main(other: str) -> None:
    found = differences(read(Path("results")), read(Path(other)))
    name, worst = max(found, key=lambda pair: pair[1])
    print(f"{len(found)} values compared, largest relative difference {worst:.1e} at {name}")
    if worst > TOLERANCE:
        raise SystemExit("the rerun does not agree with the stored result")


if __name__ == "__main__":
    main(sys.argv[1])
