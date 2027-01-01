"""The ablations of the preregistration on one period of the pinned returns.

    python scripts/run_ablations.py development
    python scripts/run_ablations.py holdout --workers 4

They are descriptive and none can change the verdict on H1. For the later periods they wait for
the main result, so that they cannot inform it.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from anomdrift.ablations import ABLATIONS, compare
from anomdrift.data import build, fetch, read_returns
from anomdrift.metadata import signal_doc
from anomdrift.study import PERIODS


def one(name: str, period: str) -> dict:
    first, last = PERIODS[period]
    panel = build(read_returns(fetch(), last), signal_doc(), last).panel
    return compare(panel, ABLATIONS[name], first, last)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("period", choices=PERIODS)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if not Path(f"results/{args.period}.json").exists():
        raise SystemExit(f"run_study.py {args.period} comes first")
    with ProcessPoolExecutor(args.workers) as pool:
        found = pool.map(one, ABLATIONS, [args.period] * len(ABLATIONS))
        record = dict(zip(ABLATIONS, found, strict=True))
    out = Path(f"results/ablations_{args.period}.json")
    out.write_text(json.dumps(record, indent=1, default=float) + "\n")
    print(f"{'version':28s}{'slope':>9s}{'static':>10s}{'drift':>10s}{'distance':>10s}")
    for name, r in record.items():
        slope = "none" if r["slope"] is None else f"{r['slope']:.3f}"
        print(f"{name:28s}{slope:>9s}{r['yearly_error']['static']:10.5f}", end="")
        print(f"{r['yearly_error']['drift']:10.5f}{r['distance']:10.2f}")


if __name__ == "__main__":
    main()
