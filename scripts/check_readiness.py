"""Checks on the returns up to 2014 that have to hold before the holdout is opened.

    python scripts/check_readiness.py --workers 4

Each check can fail. The record goes to results/readiness.json, and the exit status is not zero
unless every check holds. No month from 2015 on is read.
"""

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import ttest_1samp  # noqa: E402

from anomdrift.baselines import Models, simple_rules  # noqa: E402
from anomdrift.data import DIGESTS, FILE, build, digest, fetch, read_returns  # noqa: E402
from anomdrift.forecast import real_time_scores  # noqa: E402
from anomdrift.metadata import signal_doc  # noqa: E402
from anomdrift.noise import estimate_noise  # noqa: E402
from anomdrift.panel import POST_PUBLICATION, Panel  # noqa: E402
from anomdrift.reference import dense_covariance  # noqa: E402
from anomdrift.study import PERIODS, evaluate, summary  # noqa: E402

LAST = 2014
CUT = pd.Period("2012-06", "M")
HALF_LIFE = 2.0


def panel_of(wide: pd.DataFrame, last: int = LAST) -> Panel:
    return build(wide, signal_doc(), last).panel


def returns(last: int = LAST) -> pd.DataFrame:
    return read_returns(fetch(), last)


def monthly(panel: Panel, first: int, last: int) -> dict:
    models = Models()
    rules = {
        "static": lambda *a: models.fit(*a).static.hyper,
        "drift": lambda *a: models.fit(*a).drifting.hyper,
    }
    return real_time_scores(panel, rules, first, last)


def yearly(panel: Panel, year: int) -> dict[str, np.ndarray]:
    """The January forecasts of all eight methods."""
    known = panel.known_at(year)
    noise = estimate_noise(known)
    known = known.weighted(noise.weight)
    models = Models()
    rules = {"drift": models.drift, "static": models.static, **simple_rules(HALF_LIFE)}
    return {name: rule(year, known, noise) for name, rule in rules.items()}


def spoiled(wide: pd.DataFrame, where: np.ndarray) -> pd.DataFrame:
    """The raw returns with the marked entries replaced by unrelated large numbers."""
    noise = np.random.default_rng(1).normal(5.0, 30.0, wide.shape)
    values = wide.to_numpy().copy()
    values[where & ~np.isnan(values)] = noise[where & ~np.isnan(values)]
    return pd.DataFrame(values, index=wide.index, columns=wide.columns)


def no_future() -> dict:
    """Raw returns after June 2012 are replaced, before scaling. Nothing earlier may change."""
    wide = returns()
    after = np.asarray(wide.index > CUT)[:, None] & np.ones(wide.shape, dtype=bool)
    clean, dirty = panel_of(wide), panel_of(spoiled(wide, after))
    a, b = monthly(clean, 2011, 2012), monthly(dirty, 2011, 2012)
    early = all(a[rule][:18] == b[rule][:18] for rule in a)
    late = all(a[rule][18] != b[rule][18] for rule in a)
    fa, fb = yearly(clean, 2012), yearly(dirty, 2012)
    same = all(np.array_equal(fa[name], fb[name]) for name in fa)
    return {
        "monthly_scores_to_june_2012_identical": early,
        "first_changed_month_differs": late,
        "january_forecasts_of_all_methods_identical": same,
    }


def no_unpublished() -> dict:
    """All returns, past ones too, of anomalies not yet published in 2011 are replaced."""
    wide, table = returns(), signal_doc()
    clean = panel_of(wide)
    hidden = ~clean.eligible(2011)
    names = np.asarray(table["acronym"])[hidden]
    where = np.isin(np.asarray(wide.columns), names)[None, :] & np.ones(wide.shape, dtype=bool)
    dirty = panel_of(spoiled(wide, where))
    a, b = monthly(clean, 2011, 2011), monthly(dirty, 2011, 2011)
    fa, fb = yearly(clean, 2011), yearly(dirty, 2011)
    return {
        "unpublished_anomalies_replaced": int(hidden.sum()),
        "monthly_scores_identical": a == b,
        "january_forecasts_of_all_methods_identical": all(
            np.array_equal(fa[name], fb[name]) for name in fa
        ),
    }


def scale_is_causal() -> dict:
    """The panel built from a file that ends in 2009 equals the same rows of the longer panel."""
    short, long = panel_of(returns(2009), 2009), panel_of(returns())
    rows = long.year <= 2009
    return {"scaled_returns_identical": bool(np.array_equal(short.y, long.y[rows], equal_nan=True))}


def second_route() -> dict:
    """January 1992 forecasts of both models from one large Gaussian vector and no filter."""
    year = 1992
    known = panel_of(returns()).known_at(year)
    noise = estimate_noise(known)
    known = known.weighted(noise.weight)
    models = Models()
    nested = models.fit(year, known, noise)
    extra = Panel(
        np.vstack([known.y, np.zeros((12, known.n))]),
        np.append(known.year, np.full(12, year)),
        known.sample_end,
        known.published,
        known.cluster,
        np.append(known.weight, np.ones(12)),
    )
    assert np.all(extra.stage()[-1] == POST_PUBLICATION)
    past = np.append(~np.isnan(known.y), np.zeros((12, known.n), dtype=bool), axis=0).ravel()
    first = np.arange(known.n) + known.y.size
    gap = 0.0
    for fit, rule in ((nested.drifting, models.drift), (nested.static, models.static)):
        joint = dense_covariance(fit.hyper, extra, noise.cov)
        seen = extra.y.ravel()[past]
        exact = joint[np.ix_(first, past)] @ np.linalg.solve(joint[np.ix_(past, past)], seen)
        gap = max(gap, float(np.max(np.abs(exact - rule(year, known, noise)))))
    return {"returns_conditioned_on": int(past.sum()), "largest_gap": gap, "agrees": gap < 1e-8}


def replication(period: str) -> dict:
    """The stored result again, and its p-values from the monthly terms by another program."""
    first, last = PERIODS[period]
    panel = panel_of(returns(last), last)
    result = evaluate(panel, first, last, HALF_LIFE)
    found = summary(result)
    stored = json.loads(Path(f"results/{period}.json").read_text())
    table = pd.DataFrame(
        {
            "year": [s.year for s in result.scores["drift"]],
            "a": [s.count * s.cross for s in result.scores["drift"]],
            "b": [s.count * s.square for s in result.scores["drift"]],
        }
    )
    means = table.groupby("year").mean()
    above = ttest_1samp(means["a"], 0.0, alternative="greater").pvalue
    half = ttest_1samp(means["a"] - 0.5 * means["b"], 0.0, alternative="greater").pvalue
    gaps = [
        abs(found["primary"][k] - stored["primary"][k])
        for k in ("slope", "p_above_zero", "p_above_half")
    ]
    gaps += [abs(found["yearly_error"][k] - v) for k, v in stored["yearly_error"].items()]
    second = [
        abs(float(above) - stored["primary"]["p_above_zero"]),
        abs(float(half) - stored["primary"]["p_above_half"]),
    ]
    fits = result.models.fits.values()
    return {
        "largest_gap_to_stored_result": max(gaps),
        "largest_gap_of_scipy_p_values": max(second),
        "agrees": max(gaps) < 1e-6 and max(second) < 1e-6,
        "every_fit_converged": all(f.static.converged and f.drifting.converged for f in fits),
    }


def environment() -> dict:
    lock = dict(
        line.split("==") for line in Path("requirements.lock").read_text().split() if "==" in line
    )
    used = {name: version(name) for name in ("numpy", "scipy", "pandas", "pyarrow")}
    recorded = json.loads(DIGESTS.read_text())[FILE]["sha256"]
    changed = subprocess.run(
        ["git", "diff", "--stat", "5cec38a", "HEAD", "--", "src"], capture_output=True, text=True
    )
    return {
        "data_sha256": recorded,
        "data_match": digest(fetch()) == recorded,
        "versions": used,
        "versions_match_the_lock_file": all(lock[name] == v for name, v in used.items()),
        "source_unchanged_since_before_the_validation": changed.returncode == 0
        and not changed.stdout.strip(),
    }


CHECKS: dict[str, Callable[[], dict]] = {
    "no later return changes a forecast": no_future,
    "no unpublished anomaly changes a forecast": no_unpublished,
    "scaling uses the past only": scale_is_causal,
    "forecasts agree with a second implementation": second_route,
    "environment": environment,
}


def run(name: str) -> dict:
    return replication(name) if name in PERIODS else CHECKS[name]()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    jobs = ["development", "validation", *CHECKS]
    with ProcessPoolExecutor(args.workers) as pool:
        record = dict(zip(jobs, pool.map(run, jobs), strict=True))
    passed = all(v for found in record.values() for v in found.values() if isinstance(v, bool))
    Path("results/readiness.json").write_text(
        json.dumps({"passed": passed, **record}, indent=1, default=float) + "\n"
    )
    print(json.dumps({"passed": passed, **record}, indent=1, default=float))
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
