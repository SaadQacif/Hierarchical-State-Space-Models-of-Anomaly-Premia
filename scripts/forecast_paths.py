"""What the two models forecast each January and what followed, over the three periods.

    python scripts/forecast_paths.py --workers 3

This is a description made after the holdout run for the figures of the paper. It tests nothing.
It repeats the forecasts of the stored results and stops if they are not reproduced. The output,
results/paths.json, has averages over anomalies and yearly terms, and no return of any anomaly.
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import numpy as np  # noqa: E402

from anomdrift.baselines import Models  # noqa: E402
from anomdrift.data import build, fetch, read_returns  # noqa: E402
from anomdrift.forecast import real_time_scores  # noqa: E402
from anomdrift.metadata import signal_doc  # noqa: E402
from anomdrift.noise import estimate_noise  # noqa: E402
from anomdrift.study import PERIODS  # noqa: E402


def describe(period: str) -> dict[str, dict]:
    first, last = PERIODS[period]
    panel = build(read_returns(fetch(), last), signal_doc(), last).panel
    models = Models()
    rules = {
        "static": lambda *a: models.fit(*a).static.hyper,
        "drift": lambda *a: models.fit(*a).drifting.hyper,
    }
    scores = real_time_scores(panel, rules, first, last)["drift"]
    out = {}
    for year in range(first, last + 1):
        known = panel.known_at(year)
        noise = estimate_noise(known)
        known = known.weighted(noise.weight)
        static, drift = models.static(year, known, noise), models.drift(year, known, noise)
        ahead = panel.y[np.ix_(panel.year == year, panel.eligible(year))]
        seen = (~np.isnan(ahead)).any(axis=0)
        outcome = np.nanmean(ahead[:, seen], axis=0)
        revision, error = (drift - static)[seen], outcome - static[seen]
        fit = models.fits[year]
        rows = [s for s in scores if s.year == year]
        out[str(year)] = {
            "period": period,
            "anomalies": int(seen.sum()),
            "gamma": fit.drifting.hyper.gamma,
            "likelihood_ratio": fit.likelihood_ratio,
            "own_share": noise.own,
            "static": float(static[seen].mean()),
            "drift": float(drift[seen].mean()),
            "realised": float(outcome.mean()),
            "revision_sd": float(revision.std()),
            # Revision times error of the yearly forecast, split into the average over anomalies and
            # the deviations from it. The two parts add up to the average product.
            "common_product": float(revision.mean() * error.mean()),
            "common_square": float(revision.mean() ** 2),
            "cross_product": float(np.mean(revision * error) - revision.mean() * error.mean()),
            "cross_square": float(revision.var()),
            "a": float(np.mean([s.count * s.cross for s in rows])),
            "b": float(np.mean([s.count * s.square for s in rows])),
        }
    stored = json.loads(Path(f"results/{period}.json").read_text())["primary"]["slope"]
    slope = sum(r["a"] for r in out.values()) / sum(r["b"] for r in out.values())
    if abs(slope - stored) > 1e-6:
        raise RuntimeError(f"{period}: slope {slope}, stored was {stored}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    record: dict[str, dict] = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for part in pool.map(describe, PERIODS):
            record |= part
    Path("results/paths.json").write_text(json.dumps(record, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
