"""Compare a rerun of the holdout with the result that is on record.

    python scripts/compare_holdout.py FOLDER
    python scripts/compare_holdout.py --reference

FOLDER is the results folder of another run of the frozen commit. Four things are checked in this
order, and the first failure ends the comparison.

The reference is authentic: the stored result, its monthly scores and its log have the digests in
results/reference.json and, in a clone with its history, are the files of the commit that recorded
the run. The other run is another run: its files lie elsewhere and it started at another time. Its
provenance is right: it used the frozen commit, source, returns and versions, and its log has one
start and one end of that run. Its content agrees: both files have every expected field and row,
every number is finite, verdicts, counts and names are equal and numbers agree to one part in a
million, since another processor may round differently.

With --reference only the first check and the form of the stored files are examined. Used by
.github/workflows/ci.yml and .github/workflows/reproduce.yml.
"""

import argparse
import csv
import hashlib
import json
import math
import subprocess
from pathlib import Path

TOLERANCE = 1e-6
STORED = Path("results")
FILES = ("holdout.json", "holdout_scores.csv", "holdout_log.jsonl")
SCORES = (
    "model,year,month,count,joint,marginal,squared_error,cross,square,weight,inside,distance"
).split(",")
YEARS = [str(year) for year in range(2015, 2026)]
TEST = {"slope", "p_above_zero", "p_above_half", "set"}
MODEL = {"v_common", "v_cluster", "v_own", "gamma", "haircut_sample", "haircut_published"}
MODEL |= {"mu_sd", "walk", "shock"}
FIELDS: dict[str, type] = {
    "period": list,
    "half_life": float,
    "months": int,
    "gamma": dict,
    "forecasts_differ": bool,
    "primary": dict,
    "bootstrap": dict,
    "weighted": dict,
    "yearly_error": dict,
    "H3_p_values": dict,
    "H1": bool,
    "H2": bool,
    "H3": str,
    "joint_difference": dict,
    "marginal_difference": dict,
    "squared_error_difference": dict,
    "static_calibration": dict,
    "drift_calibration": dict,
    "converged": bool,
    "hyperparameters": dict,
    "errors_by_year": dict,
    "provenance": dict,
}


class Mismatch(Exception):
    """The comparison failed, for the reason given."""


def need(condition: bool, reason: str) -> None:
    if not condition:
        raise Mismatch(reason)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def differences(here, there, where: str = "") -> list[tuple[str, float]]:
    """Every value with its relative difference, infinite where no comparison is possible.

    Types have to be the same, so a verdict cannot be replaced by a number. A value that is not
    finite never agrees, not even with itself.
    """
    if type(here) is not type(there):
        return [(f"{where}: other type", math.inf)]
    if isinstance(here, dict):
        if here.keys() != there.keys():
            return [(f"{where}: other fields", math.inf)]
        return [d for k in here for d in differences(here[k], there[k], f"{where}/{k}")]
    if isinstance(here, list):
        if len(here) != len(there):
            return [(f"{where}: other length", math.inf)]
        pairs = enumerate(zip(here, there, strict=True))
        return [d for k, (x, y) in pairs for d in differences(x, y, f"{where}/{k}")]
    if isinstance(here, float):
        if not (math.isfinite(here) and math.isfinite(there)):
            return [(f"{where}: not finite", math.inf)]
        return [(where, abs(here - there) / max(abs(here), abs(there), 1e-3))]
    return [(where, 0.0 if here == there else math.inf)]


def largest(found: list[tuple[str, float]]) -> tuple[str, float]:
    need(bool(found), "nothing was compared")
    return max(found, key=lambda pair: math.inf if math.isnan(pair[1]) else pair[1])


def _no_constant(text: str) -> float:
    raise Mismatch(f"the result holds {text}, which is not a number")


def read(folder: Path) -> tuple[dict, list[dict]]:
    """Result and monthly scores, after a check of every expected field and row."""
    for name in FILES:
        need((folder / name).is_file(), f"{folder / name} is missing")
    result = json.loads((folder / "holdout.json").read_text(), parse_constant=_no_constant)
    need(isinstance(result, dict) and result.keys() == FIELDS.keys(), "other fields in the result")
    for name, kind in FIELDS.items():
        need(type(result[name]) is kind, f"{name} is not of type {kind.__name__}")
    need(result["period"] == [2015, 2025] and result["months"] == 132, "another period")
    for name in ("primary", "bootstrap", "weighted"):
        need(result[name].keys() == TEST, f"other fields in {name}")
        need(bool(result[name]["set"]), f"the confidence set of {name} is empty")
    for name in ("gamma", "hyperparameters"):
        need(list(result[name]) == YEARS, f"{name} does not cover the years 2015 to 2025")
    for fits in result["hyperparameters"].values():
        need(list(fits) == ["static", "drifting"], "other models in the hyperparameters")
        need(all(fit.keys() == MODEL for fit in fits.values()), "other hyperparameters")
    errors = result["errors_by_year"]
    need(errors.keys() == result["yearly_error"].keys() and len(errors) == 8, "other methods")
    need(all(len(e) == len(YEARS) for e in errors.values()), "a method lacks a year")

    with (folder / "holdout_scores.csv").open(newline="") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
    need(reader.fieldnames == SCORES, "other columns in the scores")
    order = [(m, y, str(k)) for m in ("static", "drift") for y in YEARS for k in range(1, 13)]
    need([(r["model"], r["year"], r["month"]) for r in rows] == order, "other rows in the scores")
    scores = []
    for row in rows:
        try:
            values = {k: float(row[k]) for k in SCORES[4:]}
            count = int(row["count"])
        except (TypeError, ValueError) as error:
            raise Mismatch(f"a score of {row['year']}/{row['month']} is not a number") from error
        need(all(map(math.isfinite, values.values())), f"a score of {row['year']} is not finite")
        scores.append(
            {"at": f"{row['model']} {row['year']}-{row['month']}", "count": count, **values}
        )
    return result, scores


def git(*words: str) -> bytes | None:
    done = subprocess.run(["git", *words], capture_output=True)
    return done.stdout if done.returncode == 0 else None


def authenticate(stored: Path = STORED, history: bool = True) -> dict:
    """Digests of the reference, and its identity with the commit that recorded the run."""
    reference = json.loads((stored / "reference.json").read_text())
    need(reference["files"].keys() == set(FILES), "the reference does not name the three files")
    for name, expected in reference["files"].items():
        need(digest(stored / name) == expected, f"{name} is not the file on record")
    if history:
        for name in FILES:
            kept = git("show", f"{reference['recorded_in']}:results/{name}")
            need(kept is not None, "the commit of the run is not in this clone")
            need(kept == (stored / name).read_bytes(), f"{name} differs from the commit of the run")
    return reference


def check_provenance(folder: Path, result: dict, stored: dict, frozen: dict) -> None:
    """Whether FOLDER holds another run of the frozen study, whatever its numbers are."""
    ran, kept = result["provenance"], stored["provenance"]
    need(ran.keys() == kept.keys(), "other fields in the provenance")
    need(ran["started"] != kept["started"], "this is the recorded run and not another one")
    need(ran["started"] > frozen["frozen"], "the run started before the freeze")
    need(ran["commit"] == kept["commit"], "the run used another commit")
    need(ran["source"] == frozen["source"], "the run used another source")
    need(ran["data_sha256"] == frozen["data_sha256"], "the run used other returns")
    need(ran["versions"] == kept["versions"], "the run used other versions")
    need(
        ran["python"].split(".")[:2] == kept["python"].split(".")[:2], "the run used another Python"
    )
    log = [json.loads(line) for line in (folder / "holdout_log.jsonl").read_text().splitlines()]
    # The frozen commit holds no log, so the log of a rerun has the rerun alone.
    need([e.get("event") for e in log] == ["started", "finished"], "the log is not of one run")
    need(log[0] == {"event": "started", **ran}, "the log does not belong to the result")
    need(log[1]["commit"] == ran["commit"], "the log ends with another commit")
    need(log[1]["ended"] >= ran["started"], "the run ended before it started")


def compare(other: Path, stored: Path = STORED, history: bool = True) -> tuple[int, str, float]:
    """Number of values compared and the largest difference with its place."""
    authenticate(stored, history)
    for name in FILES:
        need((other / name).is_file(), f"{other / name} is missing")
        need(not (other / name).samefile(stored / name), "a result cannot confirm itself")
    here, there = read(stored), read(other)
    frozen = json.loads(Path("FREEZE.json").read_text())
    check_provenance(other, there[0], here[0], frozen)
    for result, _ in (here, there):
        del result["provenance"]
    found = differences(list(here), list(there))
    place, worst = largest(found)
    need(worst <= TOLERANCE, f"the results differ by {worst:.1e} at {place}")
    return len(found), place, worst


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", nargs="?", type=Path)
    parser.add_argument("--reference", action="store_true")
    args = parser.parse_args()
    if args.reference == (args.folder is not None):
        parser.error("give a folder or --reference")
    try:
        if args.reference:
            authenticate()
            read(STORED)
            print("the stored holdout is the one on record, complete and finite")
        else:
            count, place, worst = compare(args.folder)
            print(f"{count} values agree, largest relative difference {worst:.1e} at {place}")
    except Mismatch as error:
        raise SystemExit(f"refused: {error}") from error


if __name__ == "__main__":
    main()
