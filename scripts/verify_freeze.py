"""Check that what was frozen is what ran, and that it still stands.

    python scripts/verify_freeze.py

The files named in FREEZE.json are compared with their digests. The history of the repository has
to show the preregistration before the freeze, the freeze before the result, and a holdout run on
the frozen source with one start and one end. It also says which of the programs that evaluated
the holdout have changed since. The exit status is not zero if any check fails. A clone needs its
full history.
"""

import hashlib
import json
import subprocess
from pathlib import Path

FILES = {
    "sha256": "PREREGISTRATION.md",
    "requirements_lock_sha256": "requirements.lock",
    "development_result_sha256": "results/development.json",
}
PROGRAMS = ("scripts/run_study.py", "scripts/run_ablations.py", "scripts/run_drift_test.py")


def git(*words: str) -> str:
    return subprocess.run(
        ["git", *words], capture_output=True, text=True, check=True
    ).stdout.strip()


def sha256(data: bytes) -> str:
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def is_ancestor(first: str, second: str) -> bool:
    return subprocess.run(["git", "merge-base", "--is-ancestor", first, second]).returncode == 0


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
        "the source is as frozen": git("rev-parse", "HEAD:src") == frozen["source"],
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
