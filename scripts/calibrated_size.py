"""Rates of support for H1 and H2 under the frozen specification, with full yearly estimation.

    python scripts/calibrated_size.py --workers 4

Every panel comes from the static model fitted to the returns up to December 2009, as in
calibrated_study.py, and contains yearly shocks. There are four worlds. In the first, whole
residual months are drawn at random and their sizes in blocks of a year. In the second, the
residual months of a year come in blocks of three consecutive months from the years around it, so
that volatility and the correlations across anomalies move through the decades as they did, and a
month keeps its size. The years 2010 to 2025 repeat the surroundings of 1994 to 2009. Each month or
block gets a random sign, the same for all anomalies. Residuals average to zero over a year only
with the weights of months, so without the signs turbulent months would leave each stretch of years
with a mean of its own, and expected returns would not be constant.

The other two worlds are the second one with a single change and the same random numbers. In one of
them three in ten anomalies leave out the twentieth part of their years in which their noise was
worst, so that missing years are informative. In the other the decline around publication is
gradual: the loading falls along a line from the end of the sample until ten years after
publication, where the forecasters assume two steps.

The forecasts are those of the study, with yearly estimation of the noise, of the specific share
and of all hyperparameters, and the evaluation is the one of the holdout. No return after 2009 is
used. The simulation was added after the holdout run and changes nothing in it.

The number of panels was fixed before the run by a target for its precision: with one panel in a
hundred supporting H1, the exact 95 percent upper limit of the rate has to be below five percent in
each world without drift and with moving conditions. That takes 110 panels. Random months are the
easier case and get 40. The gradual decline moves expected returns, so no error rate is measured
there, and 40 panels describe it. The population slope of a world is estimated from panels with an
odd number and the coverage of its confidence sets from the others, and the other way round.

Rows go to results/raw/full_size, and a stopped run continues where it was.
"""

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from calibrated_study import FIRST, KNOWN, LAST, SEED, source

from anomdrift.drift_test import NullModel, _distinct, _fill
from anomdrift.fit import NestedFit, fit_nested
from anomdrift.forecast import real_time_scores
from anomdrift.inference import group_inference
from anomdrift.model import Hyper
from anomdrift.noise import Noise
from anomdrift.panel import Panel

FOLDER = Path("results/raw/full_size")
PANELS = {
    "moving conditions": 110,
    "moving conditions, hidden years": 110,
    "random months": 40,
    "moving conditions, gradual decline": 40,
}
REACH, BLOCK = 7, 3
HIDING, HIDDEN = 0.3, 0.05  # share of anomalies that hide years, and share of their years
DECLINE = 10  # years after publication until which a gradual decline lasts


def nearby_months(year: np.ndarray, known: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """For each month a row of the past, in blocks of three from years within seven of its own."""
    out = np.empty(year.size, dtype=int)
    for y in np.unique(year):
        rows = np.flatnonzero(year == y)
        centre = y if y <= KNOWN else y - (LAST - KNOWN)
        pool = np.flatnonzero(np.abs(known - centre) <= REACH)
        first = rng.integers(0, BLOCK)
        starts = np.arange(pool[0] + first, pool[-1] - BLOCK + 2, BLOCK)
        chosen = rng.choice(starts, -(-rows.size // BLOCK), replace=False)
        out[rows] = (chosen[:, None] + np.arange(BLOCK)).ravel()[: rows.size]
    return out


def gradual_loading(panel: Panel, hyper: Hyper) -> np.ndarray:
    """A line from one at the end of the sample to the last loading ten years after publication."""
    year = panel.year[:, None]
    length = panel.published + DECLINE - panel.sample_end
    done = np.clip((year - panel.sample_end) / length, 0.0, 1.0)
    return 1.0 - hyper.haircut_published * done


def worst_years(noise: np.ndarray, row: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Marks the years, for three in ten anomalies, in which their average noise was lowest."""
    seen = np.isfinite(noise)
    shape = (row.max() + 1, noise.shape[1])
    total, count = np.zeros(shape), np.zeros(shape)
    np.add.at(total, row, np.where(seen, noise, 0.0))
    np.add.at(count, row, seen)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = total / count
    lowest = mean <= np.nanquantile(mean, HIDDEN, axis=0)
    return (lowest & (rng.random(noise.shape[1]) < HIDING))[row]


def world_panel(model: NullModel, hyper: Hyper, rng: np.random.Generator, world: str) -> Panel:
    """Expected returns from ``hyper``, yearly shocks, and residual months with random signs."""
    panel = model.panel
    years, row = np.unique(panel.year, return_inverse=True)
    groups = int(panel.cluster.max()) + 1

    def deviation() -> np.ndarray:
        out = np.sqrt(hyper.v_common) * rng.standard_normal()
        out = out + np.sqrt(hyper.v_cluster) * rng.standard_normal(groups)[panel.cluster]
        return out + np.sqrt(hyper.v_own) * rng.standard_normal(panel.n)

    path = [deviation()]
    step, fresh = hyper.transition(1)
    for _ in years[1:]:
        path.append(step * path[-1] + (np.sqrt(fresh) * deviation() if fresh > 0.0 else 0.0))
    theta = model.level + np.array(path)[row]
    pool = len(model.size)
    sign: np.ndarray | float = 1.0
    if world.startswith("model noise"):
        size = rng.choice(model.size, panel.year.size)
        shape = rng.standard_normal(panel.y.shape) @ np.linalg.cholesky(model.noise).T
    elif world.startswith("moving conditions"):
        rows = nearby_months(panel.year, panel.year[:pool], rng)
        month = np.arange(panel.year.size) % 12
        sign = rng.choice([-1.0, 1.0], (years.size, 12 // BLOCK))[row, month // BLOCK]
        size = model.size[rows]
    else:
        rows = _distinct(panel.year, pool, rng)
        sign = rng.choice([-1.0, 1.0], panel.year.size)
        starts = rng.integers(0, pool, -(-panel.year.size // model.block))
        order = (starts[:, None] + np.arange(model.block)).ravel()[: panel.year.size] % pool
        size = model.size[order]
    if not world.startswith("model noise"):
        shape = _fill(model.residual[rows], model.noise, rng)
    gradual = world.endswith("gradual decline")
    loading = gradual_loading(panel, hyper) if gradual else hyper.loading[panel.stage()]
    y = loading * theta + (sign * size)[:, None] * shape
    root = np.linalg.cholesky(hyper.shock_covariance(model.noise))
    y += (rng.standard_normal((years.size, panel.n)) @ root.T)[row]
    y[np.isnan(panel.y)] = np.nan
    if world.endswith("hidden years"):
        y[worst_years(y - loading * theta, row, rng)] = np.nan
    return Panel(y, panel.year, panel.sample_end, panel.published, panel.cluster)


def seed(world: str, rep: int) -> list[int]:
    """The worlds with moving conditions share their random numbers panel by panel."""
    return [SEED, 101 if world.startswith("moving conditions") else 100, rep]


def replicate(world: str, rep: int) -> dict:
    began = time.perf_counter()
    model, truths = source()
    hyper = truths["constant"]
    rng = np.random.default_rng(np.random.SeedSequence(seed(world, rep)))
    panel = world_panel(model, hyper, rng, world)
    fits: dict[int, NestedFit] = {}
    noises: list[Noise] = []

    def nested(year, known, noise) -> NestedFit:
        if year not in fits:
            fits[year] = fit_nested(known, noise.cov, starts=(0.03,), previous=fits.get(year - 1))
            noises.append(noise)
        return fits[year]

    rules = {
        "static": lambda *a: nested(*a).static.hyper,
        "drift": lambda *a: nested(*a).drifting.hyper,
    }
    drift = real_time_scores(panel, rules, FIRST, LAST)["drift"]
    year = np.array([s.year for s in drift])
    count = np.array([s.count for s in drift], dtype=float)
    cross = count * np.array([s.cross for s in drift])
    square = count * np.array([s.square for s in drift])
    both = [(f.static, f.drifting) for f in fits.values()]
    row: dict = {
        "world": world,
        "rep": rep,
        "seed": seed(world, rep),
        "a_by_year": [float(cross[year == y].sum()) for y in fits],
        "b_by_year": [float(square[year == y].sum()) for y in fits],
        "positive_months": int(np.sum(cross > 0.0)),
        "differ": bool(square.sum() > 1e-8),
        "distance": float(np.mean([s.distance for s in drift])),
        "gamma": [f.hyper.gamma for _, f in both],
        "likelihood_ratio": [f.likelihood_ratio for f in fits.values()],
        "own_share": [n.own for n in noises],
        "tail": [n.tail for n in noises],
        "converged": [f.converged and g.converged for f, g in both],
        "slope_left": [max(f.slope, g.slope) for f, g in both],
        "evaluations": [g.evaluations for _, g in both],
        "at_bound": [[*f.at_bound, "|", *g.at_bound] for f, g in both],
    }
    if row["differ"]:
        found = group_inference(cross, square, year)
        row["slope"] = found.confidence.estimate
        row["p_above_zero"], row["p_above_half"] = found.above_zero, found.above_half
        row["set"] = [list(pair) for pair in found.confidence.intervals]
    row["seconds"] = round(time.perf_counter() - began, 1)
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    FOLDER.mkdir(parents=True, exist_ok=True)
    path = FOLDER / "rows.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    done = {(row["world"], row["rep"]) for row in rows}
    jobs = [(world, rep) for rep in range(max(PANELS.values())) for world in PANELS]
    jobs = [(world, rep) for world, rep in jobs if rep < PANELS[world]]
    with ProcessPoolExecutor(args.workers) as pool, path.open("a") as out:
        for future in as_completed([pool.submit(replicate, *j) for j in jobs if j not in done]):
            row = future.result()
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(row["world"], row["rep"], row["seconds"], flush=True)


if __name__ == "__main__":
    main()
