"""Rate of false support for H1 and H2 under the frozen specification, in two worlds without drift.

    python scripts/calibrated_size.py --panels 20 --workers 4

Both worlds come from the static model fitted to the returns up to December 2009, as in
calibrated_study.py, and both contain yearly shocks. In the first, whole residual months are drawn
at random. In the second, the residual months of a year come in blocks of three consecutive months
from the years around it, so that volatility and the correlations across anomalies move through the
decades as they did, and a month keeps its size. The years 2010 to 2025 repeat the surroundings of
1994 to 2009. Each month or block gets a random sign, the same for all anomalies. Residuals average
to zero over a year only with the weights of months, so without the signs turbulent months would
leave each stretch of years with a mean of its own, and expected returns would not be constant.

The forecasts are those of the study, with yearly estimation of the noise, of the specific share
and of all hyperparameters, and the evaluation is the one of the holdout. No return after 2009 is
used. The simulation was added after the holdout run and changes nothing in it.

Rows go to results/raw/size, and a stopped run continues where it was.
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
from anomdrift.panel import Panel

FOLDER = Path("results/raw/size")
WORLDS = ("random months", "moving conditions")
REACH, BLOCK = 7, 3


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
    elif world == "moving conditions":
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
    y = hyper.loading[panel.stage()] * theta + (sign * size)[:, None] * shape
    root = np.linalg.cholesky(hyper.shock_covariance(model.noise))
    y += (rng.standard_normal((years.size, panel.n)) @ root.T)[row]
    y[np.isnan(panel.y)] = np.nan
    return Panel(y, panel.year, panel.sample_end, panel.published, panel.cluster)


def replicate(world: str, rep: int) -> dict:
    began = time.perf_counter()
    model, truths = source()
    hyper = truths["constant"]
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 100 + WORLDS.index(world), rep]))
    panel = world_panel(model, hyper, rng, world)
    fits: dict[int, NestedFit] = {}
    share: list[float] = []

    def nested(year, known, noise) -> NestedFit:
        if year not in fits:
            fits[year] = fit_nested(known, noise.cov, starts=(0.03,), previous=fits.get(year - 1))
            share.append(noise.own)
        return fits[year]

    rules = {
        "static": lambda *a: nested(*a).static.hyper,
        "drift": lambda *a: nested(*a).drifting.hyper,
    }
    drift = real_time_scores(panel, rules, FIRST, LAST)["drift"]
    count = np.array([s.count for s in drift], dtype=float)
    cross = count * np.array([s.cross for s in drift])
    square = count * np.array([s.square for s in drift])
    row: dict = {
        "world": world,
        "rep": rep,
        "likelihood_ratio": fits[FIRST].likelihood_ratio,
        "gamma": [f.drifting.hyper.gamma for f in fits.values()],
        "own_share": share,
        "distance": float(np.mean([s.distance for s in drift])),
        "converged": all(f.static.converged and f.drifting.converged for f in fits.values()),
        "differ": bool(square.sum() > 1e-8),
        "positive_months": int(np.sum(cross > 0.0)),
    }
    if row["differ"]:
        found = group_inference(cross, square, np.array([s.year for s in drift]))
        row["slope"] = found.confidence.estimate
        row["p_above_zero"], row["p_above_half"] = found.above_zero, found.above_half
        row["set"] = [list(pair) for pair in found.confidence.intervals]
    row["seconds"] = round(time.perf_counter() - began, 1)
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--panels", type=int, default=20, help="panels in each world")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    FOLDER.mkdir(parents=True, exist_ok=True)
    path = FOLDER / "rows.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    done = {(row["world"], row["rep"]) for row in rows}
    jobs = [(world, rep) for rep in range(args.panels) for world in WORLDS]
    with ProcessPoolExecutor(args.workers) as pool, path.open("a") as out:
        for future in as_completed([pool.submit(replicate, *j) for j in jobs if j not in done]):
            row = future.result()
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(row["world"], row["rep"], row["seconds"], flush=True)


if __name__ == "__main__":
    main()
