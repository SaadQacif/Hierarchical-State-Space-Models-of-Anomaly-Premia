"""Size, coverage and power of tests for the forecast-revision slope under adaptive forecasting.

A balanced panel splits into independent scalar modes (docs/theory.md, Section 3), so the static
and the drifting forecaster can be run exactly and cheaply for thousands of panels. History is
1963 to 2014 and evaluation is the 132 months of 2015 to 2025, as in the study. Months may be
turbulent, and the forecasters do not know it.

    python scripts/inference_study.py --replications 4000
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import t as student

from anomdrift.inference import resampling_weights
from anomdrift.metadata import signal_doc
from anomdrift.model import Hyper, prior_covariance
from anomdrift.simulate import Design, block_noise
from anomdrift.theory import modes

HISTORY, YEARS, LOADING = 52, 11, 0.42
MONTHS = 12 * YEARS
DRAWS, TAIL = 999, 0.025


def rate(half_life: float) -> float:
    return np.log(2.0) / half_life


# name: (true half-life, forecaster half-life, month sizes, share of modes with a break)
SCENARIOS = {
    "no drift, calm": (np.inf, 20.0, "calm", 0.0),
    "no drift, turbulent": (np.inf, 20.0, "turbulent", 0.0),
    "no drift, persistent": (np.inf, 20.0, "persistent", 0.0),
    "no drift, small revisions": (np.inf, 400.0, "persistent", 0.0),
    "too fast a filter": (60.0, 6.0, "persistent", 0.0),
    "drift, calm": (20.0, 20.0, "calm", 0.0),
    "drift, turbulent": (20.0, 20.0, "turbulent", 0.0),
    "drift, persistent": (20.0, 20.0, "persistent", 0.0),
    "breaks, persistent": (np.inf, 20.0, "persistent", 0.4),
}


def month_sizes(kind: str, reps: int, months: int, rng: np.random.Generator) -> np.ndarray:
    """Standard deviations of whole months, with mean square one."""
    if kind == "calm":
        return np.ones((reps, months))
    if kind == "turbulent":
        return np.sqrt(3.0 / rng.chisquare(5, (reps, months)))
    log = np.empty((reps, months))
    log[:, 0] = rng.normal(0, 0.45, reps)
    for t in range(1, months):
        log[:, t] = 0.95 * log[:, t - 1] + rng.normal(0, 0.45 * np.sqrt(1 - 0.95**2), reps)
    return np.exp(log - 0.45**2)


def simulate(name: str, signal: np.ndarray, reps: int, rng: np.random.Generator):
    """Monthly cross and square terms of the slope, per replication."""
    truth, used, kind, breaks = SCENARIOS[name]
    n = signal.size
    size = month_sizes(kind, reps, 12 * HISTORY + MONTHS, rng)
    z = rng.normal(size=(reps, n)) * np.sqrt(signal)
    keep = np.exp(-rate(truth))
    when = rng.integers(HISTORY - 15, HISTORY + YEARS, (reps, n))
    moves = rng.random((reps, n)) < breaks
    state = {g: (np.zeros((reps, n)), signal.copy()) for g in (0.0, rate(used))}
    cross, square = np.zeros((reps, MONTHS)), np.zeros((reps, MONTHS))

    def update(y: np.ndarray, h: float, variance: float) -> None:
        for g, (mean, var) in state.items():
            gain = var * h / (h * h * var + variance)
            state[g] = (mean + gain * (y - h * mean), var * (1.0 - gain * h))

    for year in range(HISTORY + YEARS):
        if year:
            z = keep * z + np.sqrt(signal * (1 - keep**2)) * rng.normal(size=(reps, n))
            z = np.where(moves & (when == year), 0.0, z)
            for g, (mean, var) in state.items():
                p = np.exp(-g)
                state[g] = (p * mean, p * p * var + (1 - p * p) * signal)
        now = size[:, 12 * year : 12 * (year + 1)]
        if year < HISTORY:
            sd = np.sqrt((now**2).sum(axis=1, keepdims=True)) / 12.0
            update(z + sd * rng.normal(size=(reps, n)), 1.0, 1.0 / 12.0)
            continue
        for month in range(12):
            t = 12 * (year - HISTORY) + month
            y = LOADING * z + now[:, [month]] * rng.normal(size=(reps, n))
            base = LOADING * state[0.0][0]
            move = LOADING * state[rate(used)][0] - base
            cross[:, t] = np.sum(move * (y - base), axis=1)
            square[:, t] = np.sum(move * move, axis=1)
            update(y, LOADING, 1.0)
    return cross, square


def year_test(x: np.ndarray) -> np.ndarray:
    """One-sided p-values of a t test on the yearly averages, for a mean above zero."""
    g = x.reshape(len(x), YEARS, 12).mean(axis=2)
    t = g.mean(axis=1) / (g.std(axis=1, ddof=1) / np.sqrt(YEARS))
    return student.sf(t, YEARS - 1)


def bootstrap_test(x: np.ndarray, weights: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """One-sided bootstrap p-values; replications share the resampling weights."""
    deviation = x @ (weights - centre).T
    return (1 + np.sum(deviation >= x.mean(axis=1, keepdims=True), axis=1)) / (1 + len(weights))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replications", type=int, default=4000)
    parser.add_argument("--scenario", choices=SCENARIOS)
    args = parser.parse_args()
    design = Design.from_metadata(signal_doc())
    v = prior_covariance(Hyper(0.05**2, 0.05**2, 0.07**2), design.cluster)
    signal = modes(v, block_noise(design.cluster, 0.5, 0.05))
    folder = Path("results/raw/inference")
    folder.mkdir(parents=True, exist_ok=True)
    for index, name in enumerate(SCENARIOS):
        if args.scenario and name != args.scenario:
            continue
        rng = np.random.default_rng([20261228, 100 + index])
        parts = [simulate(name, signal, 250, rng) for _ in range(args.replications // 250)]
        cross, square = (np.concatenate(p) for p in zip(*parts, strict=True))
        # The value the slope estimates: a ratio of expectations, known when a model is right.
        slope = cross.sum() / square.sum()
        row = {
            "replications": len(cross),
            "population_slope": float(slope),
            "mean_slope": float(np.mean(cross.sum(1) / square.sum(1))),
            "median_root_B": float(np.median(np.sqrt(square.sum(1)))),
            "tests": {},
        }
        methods = {"year t": None}
        for kind in ("moving", "stationary", "wild"):
            for block in (6, 12, 24):
                methods[f"{kind} {block}"] = resampling_weights(
                    MONTHS, kind, block, DRAWS, np.random.default_rng(block)
                )
        for label, resampling in methods.items():

            def p_value(x, resampling=resampling):
                return year_test(x) if resampling is None else bootstrap_test(x, *resampling)

            at_truth = cross - slope * square
            row["tests"][label] = {
                "above_truth": float(np.mean(p_value(at_truth) < TAIL)),
                "below_truth": float(np.mean(p_value(-at_truth) < TAIL)),
                "above_zero": float(np.mean(p_value(cross) < TAIL)),
                "above_half": float(np.mean(p_value(cross - 0.5 * square) < TAIL)),
            }
        path = folder / f"{index}.json"
        path.write_text(json.dumps({name: row}, indent=1) + "\n")
        print(name, {k: v for k, v in row.items() if k != "tests"})
        for label, value in row["tests"].items():
            print(f"  {label:14s}", {k: round(v, 3) for k, v in value.items()})


if __name__ == "__main__":
    main()
