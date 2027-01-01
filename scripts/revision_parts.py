"""The revision split into what drift adds and what re-estimated parameters add.

    python scripts/revision_parts.py

The two forecasts of the study share a prior family and the noise, but each maximises its own
likelihood, so variances, haircuts and the yearly shock differ between them. A third forecast uses
the parameters of the drifting fit with the rate set to zero. The step from the static forecast to
it is due to the parameters, and the step from it to the drifting forecast is due to drift alone.
Both steps use the weights and the noise of the study, so the terms of the slope add up exactly.

This description was made after the holdout run and tests nothing that was registered. It repeats
the stored slopes and stops if they are not reproduced. The output is results/revision_parts.json.
"""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import numpy as np  # noqa: E402

from anomdrift.baselines import Models  # noqa: E402
from anomdrift.data import build, fetch, read_returns  # noqa: E402
from anomdrift.forecast import real_time_scores  # noqa: E402
from anomdrift.inference import group_inference  # noqa: E402
from anomdrift.metadata import signal_doc  # noqa: E402
from anomdrift.study import PERIODS  # noqa: E402


def terms(scores) -> tuple[np.ndarray, np.ndarray]:
    """Revision times error and revision squared, both weighted by the inverse noise, by month."""
    count = np.array([s.count for s in scores], dtype=float)
    return count * [s.cross for s in scores], count * [s.square for s in scores]


def slope(cross: np.ndarray, square: np.ndarray, year: np.ndarray) -> dict:
    found = group_inference(cross, square, year)
    return {
        "slope": found.confidence.estimate,
        "set": [list(pair) for pair in found.confidence.intervals],
        "p_above_zero": found.above_zero,
    }


def split(period: str) -> dict:
    first, last = PERIODS[period]
    panel = build(read_returns(fetch(), last), signal_doc(), last).panel
    models = Models()
    rules = {
        "static": lambda *a: models.fit(*a).static.hyper,
        "drift": lambda *a: models.fit(*a).drifting.hyper,
        "held": lambda *a: replace(models.fit(*a).drifting.hyper, gamma=0.0),
    }
    whole = real_time_scores(panel, rules, first, last, reference="static")
    inner = real_time_scores(panel, rules, first, last, reference="held")
    year = np.array([s.year for s in whole["drift"]])
    a, b = terms(whole["drift"])
    a_parameters, b_parameters = terms(whole["held"])
    # Against the forecast with the rate set to zero, the error is that of the forecast itself.
    a_own, b_drift = terms(inner["drift"])
    both = 0.5 * (b - b_parameters - b_drift)
    a_drift = a_own + both
    if not np.allclose(a_drift + a_parameters, a, atol=1e-8):
        raise RuntimeError("the two parts do not add up")
    stored = json.loads(Path(f"results/{period}.json").read_text())["primary"]["slope"]
    if abs(a.sum() / b.sum() - stored) > 1e-6:
        raise RuntimeError(f"{period}: the stored slope is not reproduced")
    moments = np.array([[b_drift.sum(), both.sum()], [both.sum(), b_parameters.sum()]])
    joint = np.linalg.solve(moments, [a_drift.sum(), a_parameters.sum()])
    return {
        "all": slope(a, b, year),
        "drift alone": slope(a_own, b_drift, year),
        "parameters alone": slope(a_parameters, b_parameters, year),
        "joint coefficients": {"drift": joint[0], "parameters": joint[1]},
        "share of the revision": {
            "drift": b_drift.sum() / b.sum(),
            "parameters": b_parameters.sum() / b.sum(),
            "both": 2.0 * both.sum() / b.sum(),
        },
        "share of the product": {
            "drift": a_drift.sum() / a.sum(),
            "parameters": a_parameters.sum() / a.sum(),
        },
        "squared error": {
            name: float(
                np.average([s.squared_error for s in rows], weights=[s.count for s in rows])
            )
            for name, rows in whole.items()
        },
        # Terms of the slope by month, from which scripts/sign_test.py counts signs.
        "months": {
            "year": year.tolist(),
            "a": a.tolist(),
            "b": b.tolist(),
            "a_own": a_own.tolist(),
            "b_drift": b_drift.tolist(),
        },
        "by year": {
            int(y): {
                "drift": float(a_drift[year == y].mean()),
                "parameters": float(a_parameters[year == y].mean()),
            }
            for y in np.unique(year)
        },
    }


def main() -> None:
    with ProcessPoolExecutor(3) as pool:
        record = dict(zip(PERIODS, pool.map(split, PERIODS), strict=True))
    Path("results/revision_parts.json").write_text(
        json.dumps(record, indent=1, default=float) + "\n"
    )
    for period, r in record.items():
        print(period, {k: v for k, v in r.items() if k not in ("by year", "months")})


if __name__ == "__main__":
    main()
