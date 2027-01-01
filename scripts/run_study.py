"""Evaluate one period on the pinned returns.

    python scripts/run_study.py development
    python scripts/run_study.py validation
    python scripts/run_study.py holdout

Development chooses the half-life of the discounted rule. The later periods read it from
results/development.json. They are refused if their result exists, since each is run once.

The holdout needs the freeze. FREEZE.json names the digest of the preregistration, of the returns,
of the package source, of the locked versions and of the development result, and every one of them
has to match a clean working tree. Each start is
written to results/holdout_log.jsonl before the returns are read, and so is its end, whether it is
a result or an error, so no attempt can go unrecorded.
"""

import argparse
import json
import platform
import subprocess
import time
import traceback
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from anomdrift.data import (
    DIGESTS,
    FILE,
    FREEZE,
    build,
    digest,
    fetch,
    holdout_is_open,
    read_returns,
)
from anomdrift.metadata import signal_doc
from anomdrift.study import PERIODS, choose_half_life, evaluate, summary

LOG = Path("results/holdout_log.jsonl")


def git(*words: str) -> str:
    return subprocess.run(
        ["git", *words], capture_output=True, text=True, check=True
    ).stdout.strip()


def provenance() -> dict:
    return {
        "commit": git("rev-parse", "HEAD"),
        "source": git("rev-parse", "HEAD:src"),
        "python": platform.python_version(),
        "versions": {name: version(name) for name in ("numpy", "scipy", "pandas", "pyarrow")},
        "data_sha256": json.loads(DIGESTS.read_text())[FILE]["sha256"],
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def check_freeze(found: dict) -> None:
    """Refuse the holdout unless everything that was frozen is what will run."""
    if not holdout_is_open():
        raise SystemExit("the holdout opens with the freeze of the preregistration")
    frozen = json.loads(FREEZE.read_text())
    if git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("tracked files have uncommitted changes")
    for name in ("source", "data_sha256"):
        if frozen[name] != found[name]:
            raise SystemExit(f"{name} is not the one that was frozen")
    for name, path in (
        ("requirements_lock_sha256", "requirements.lock"),
        ("development_result_sha256", "results/development.json"),
    ):
        if frozen[name] != digest(Path(path)):
            raise SystemExit(f"{path} is not the one that was frozen")


def log(event: dict) -> None:
    with LOG.open("a") as file:
        file.write(json.dumps(event) + "\n")


def study(period: str) -> tuple[dict, pd.DataFrame]:
    first, last = PERIODS[period]
    table = signal_doc()
    panel = build(read_returns(fetch(), last), table, last).panel
    record: dict = {"period": [first, last]}
    if period == "development":
        half_life, average = choose_half_life(panel, first, last)
        record["half_life_errors"] = average
    else:
        half_life = json.loads(Path("results/development.json").read_text())["half_life"]
    record["half_life"] = half_life
    result = evaluate(panel, first, last, half_life)
    fits = result.models.fits
    record |= summary(result)
    record["converged"] = all(f.static.converged and f.drifting.converged for f in fits.values())
    record["hyperparameters"] = {
        year: {"static": asdict(f.static.hyper), "drifting": asdict(f.drifting.hyper)}
        for year, f in fits.items()
    }
    record["errors_by_year"] = {name: e.tolist() for name, e in result.errors.error.items()}
    rows = [{"model": model, **asdict(score)} for model, s in result.scores.items() for score in s]
    return record, pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("period", choices=PERIODS)
    period = parser.parse_args().period
    out = Path(f"results/{period}.json")
    if period != "development" and out.exists():
        raise SystemExit(f"the {period} has been run, and it is run once")
    if period != "holdout":
        record, _ = study(period)
    else:
        found = provenance()
        check_freeze(found)
        log({"event": "started", **found})
        try:
            record, scores = study(period)
        except BaseException:
            log({"event": "failed", "error": traceback.format_exc()})
            raise
        record["provenance"] = found
        scores.to_csv("results/holdout_scores.csv", index=False, float_format="%.10g")
        ended = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        log({"event": "finished", "commit": found["commit"], "ended": ended})
    out.write_text(json.dumps(record, indent=1, default=float) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main()
