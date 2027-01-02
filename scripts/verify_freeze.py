"""Check that what was frozen is what ran, and that it still stands.

    python scripts/verify_freeze.py

The files named in FREEZE.json are compared with their digests. The history of the repository has
to show the preregistration before the freeze, the freeze before the result, and a holdout run on
the frozen source with one start and one end. The package may differ from the frozen one only in the
files that AMENDMENTS.json names, each with the digest it has now, and the amended package has to
give the registered tests from the stored monthly scores as before. The program also says which of
the scripts that evaluated the holdout have changed since. The exit status is not zero if any check
fails. A clone needs its full history.
"""

import csv
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

from anomdrift.inference import group_inference

FILES = {
    "sha256": "PREREGISTRATION.md",
    "requirements_lock_sha256": "requirements.lock",
    "development_result_sha256": "results/development.json",
}
SUMS = ("count", "cross", "square")
PROGRAMS = ("scripts/run_study.py", "scripts/run_ablations.py", "scripts/run_drift_test.py")


def git(*words: str) -> str:
    return subprocess.run(
        ["git", *words], capture_output=True, text=True, check=True
    ).stdout.strip()


def sha256(data: bytes) -> str:
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def is_ancestor(first: str, second: str) -> bool:
    return subprocess.run(["git", "merge-base", "--is-ancestor", first, second]).returncode == 0


def recorded() -> dict[str, tuple[str, str]]:
    files = json.loads(Path("AMENDMENTS.json").read_text())["files"]
    return {name: (f["frozen_blob"], f["current_blob"]) for name, f in files.items()}


def amended() -> dict[str, tuple[str, str]]:
    """Files of the package that are not the frozen ones, with their digests then and now."""
    commit = json.loads(Path("AMENDMENTS.json").read_text())["frozen_commit"]
    lines = git("ls-tree", "-r", commit, "src").splitlines()
    then = {name: about.split()[2] for about, name in (line.split("\t") for line in lines)}
    now = {name: git("hash-object", name) for name in git("ls-files", "src").splitlines()}
    return {
        name: (then.get(name, ""), now.get(name, ""))
        for name in then.keys() | now.keys()
        if then.get(name) != now.get(name)
    }


def repeats() -> bool:
    """H1, H2 and the confidence set, computed again from the monthly scores on record."""
    stored = json.loads(Path("results/holdout.json").read_text())["primary"]
    with Path("results/holdout_scores.csv").open() as file:
        rows = [r for r in csv.DictReader(file) if r["model"] == "drift"]
    count, cross, square = (np.array([float(r[k]) for r in rows]) for k in SUMS)
    year = np.array([int(r["year"]) for r in rows])
    found = group_inference(count * cross, count * square, year)
    pairs = [
        (found.confidence.estimate, stored["slope"]),
        (found.above_zero, stored["p_above_zero"]),
        (found.above_half, stored["p_above_half"]),
        *zip(found.confidence.intervals[0], stored["set"][0], strict=True),
    ]
    # The scores are stored with ten digits.
    return len(found.confidence.intervals) == 1 and all(abs(x - y) < 1e-8 for x, y in pairs)


def checks() -> dict[str, bool]:
    frozen = json.loads(Path("FREEZE.json").read_text())
    ran = json.loads(Path("results/holdout.json").read_text())["provenance"]
    log = [json.loads(line) for line in Path("results/holdout_log.jsonl").read_text().splitlines()]
    data = json.loads(Path("data_digests.json").read_text())
    added = git("log", "--diff-filter=A", "--format=%H", "--", "results/holdout.json")
    out = {
        f"{name} is as frozen": sha256(Path(name).read_bytes()) == frozen[key]
        for key, name in FILES.items()
    }
    out |= {
        "the package is the frozen one with the recorded amendments": amended() == recorded(),
        "the amended package repeats the registered tests": repeats(),
        "the source that ran is the frozen one": ran["source"]
        == frozen["source"]
        == git("rev-parse", f"{ran['commit']}:src"),
        "the returns are the frozen ones": frozen["data_sha256"]
        == ran["data_sha256"]
        == data["PredictorPortsFull.parquet"]["sha256"],
        "the preregistration precedes the run": is_ancestor(frozen["commit"], ran["commit"]),
        "the run precedes its result": added.count("\n") == 0
        and added != ran["commit"]
        and is_ancestor(ran["commit"], added),
        "one start and one end are on record": [e["event"] for e in log] == ["started", "finished"]
        and {e["commit"] for e in log} == {ran["commit"]},
    }
    return out


def main() -> None:
    found = checks()
    for name, holds in found.items():
        print("holds " if holds else "FAILS ", name)
    commit = json.loads(Path("results/holdout.json").read_text())["provenance"]["commit"]
    for name in PROGRAMS:
        same = git("rev-parse", f"{commit}:{name}") == git("hash-object", name)
        print("same   " if same else "edited ", name, "since the holdout run")
    if not all(found.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
