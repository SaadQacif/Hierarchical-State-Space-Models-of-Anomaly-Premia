"""The test of H4 on everything known in January 2015, which uses no month of the holdout.

    python scripts/run_drift_test.py --workers 4

It follows the validation run and is done once. Each of the 199 null panels has its own random
stream, so the result does not depend on the number of workers. Finished draws are kept in
results/raw/drift_test.jsonl, and a stopped run continues from there.
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from functools import cache
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import numpy as np  # noqa: E402

from anomdrift.data import build, fetch, read_returns  # noqa: E402
from anomdrift.drift_test import (  # noqa: E402
    MIXTURE,
    NullModel,
    likelihood_ratio,
    null_model,
    p_value,
)
from anomdrift.fit import fit_nested  # noqa: E402
from anomdrift.metadata import signal_doc  # noqa: E402
from anomdrift.noise import estimate_noise  # noqa: E402

KNOWN, DRAWS, SEED = 2014, 199, 20150102
OUT, RAW = Path("results/drift_test.json"), Path("results/raw/drift_test.jsonl")


@cache
def observed() -> tuple[NullModel, dict]:
    full = build(read_returns(fetch(), KNOWN), signal_doc(), KNOWN).panel
    panel = full.known_at(KNOWN + 1)
    noise = estimate_noise(panel)
    weighted = panel.weighted(noise.weight)
    nested = fit_nested(weighted, noise.cov)
    record = {
        "known_until": KNOWN,
        "anomalies": panel.n,
        "likelihood_ratio": nested.likelihood_ratio,
        "static": asdict(nested.static.hyper),
        "drifting": asdict(nested.drifting.hyper),
        "converged": nested.static.converged and nested.drifting.converged,
    }
    return null_model(weighted, noise, nested.static), record


def draw(number: int) -> tuple[int, float]:
    rng = np.random.default_rng(np.random.SeedSequence([SEED, number]))
    return number, likelihood_ratio(observed()[0].draw(rng), starts=(0.03, 0.3))[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    if OUT.exists():
        raise SystemExit("the test has been run, and it is run once")
    if not Path("results/validation.json").exists():
        raise SystemExit("run_study.py validation comes first")
    RAW.parent.mkdir(parents=True, exist_ok=True)
    null = {}
    if RAW.exists():
        null = {int(k): v for k, v in map(json.loads, RAW.read_text().splitlines())}
    todo = [k for k in range(DRAWS) if k not in null]
    with ProcessPoolExecutor(args.workers) as pool, RAW.open("a") as file:
        for done in as_completed([pool.submit(draw, k) for k in todo]):
            number, ratio = done.result()
            null[number] = ratio
            file.write(json.dumps([number, ratio]) + "\n")
            file.flush()
    record = observed()[1]
    values = np.array([null[k] for k in range(DRAWS)])
    record |= {"draws": DRAWS, "p_value": p_value(record["likelihood_ratio"], values)}
    record["H4"] = record["p_value"] <= 0.025 and record["likelihood_ratio"] > MIXTURE
    record["null"] = sorted(values.tolist(), reverse=True)
    OUT.write_text(json.dumps(record, indent=1, default=float) + "\n")
    print({k: v for k, v in record.items() if k != "null"}, values.max())


if __name__ == "__main__":
    main()
