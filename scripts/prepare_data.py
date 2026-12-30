"""Read the pinned release, check it and report what is missing.

    python scripts/prepare_data.py
    python scripts/prepare_data.py --until 2009

The report holds names, years and counts and no returns. Months from 2015 on stay closed until
FREEZE.json records the digest of the preregistration.
"""

import argparse
import json
from pathlib import Path

from anomdrift.data import DIGESTS, HOLDOUT, RELEASE, build, coverage, fetch, read_returns
from anomdrift.metadata import signal_doc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--until", type=int, default=HOLDOUT - 1)
    args = parser.parse_args()
    table = signal_doc()
    path = fetch()
    study = build(read_returns(path, args.until), table, args.until)
    found = {"release": RELEASE, **json.loads(DIGESTS.read_text()), "until": args.until}
    found |= coverage(study, table)
    out = Path(f"results/data_{args.until}.json")
    out.write_text(json.dumps(found, indent=1) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main()
