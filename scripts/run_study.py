"""Evaluate one period on the pinned returns.

    python scripts/run_study.py development
    python scripts/run_study.py validation
    python scripts/run_study.py holdout

Development chooses the half-life of the discounted rule. The later periods read it from
results/development.json. They are refused if their result exists, since each is run once, and
the holdout needs the freeze.
"""

import argparse
import json
from pathlib import Path

from anomdrift.data import build, fetch, read_returns
from anomdrift.metadata import signal_doc
from anomdrift.study import PERIODS, choose_half_life, evaluate, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("period", choices=PERIODS)
    period = parser.parse_args().period
    first, last = PERIODS[period]
    out = Path(f"results/{period}.json")
    if period != "development" and out.exists():
        raise SystemExit(f"the {period} has been run, and it is run once")
    table = signal_doc()
    panel = build(read_returns(fetch(), last), table, last).panel
    record: dict = {"period": [first, last]}
    if period == "development":
        half_life, average = choose_half_life(panel, first, last)
        record["half_life_errors"] = average
    else:
        half_life = json.loads(Path("results/development.json").read_text())["half_life"]
    record["half_life"] = half_life
    record |= summary(evaluate(panel, first, last, half_life))
    out.write_text(json.dumps(record, indent=1, default=float) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main()
