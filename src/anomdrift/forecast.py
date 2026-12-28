"""One-month-ahead predictive densities, produced and scored in real time."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular

from anomdrift.model import LOG_2PI, Filter, Hyper, check_noise, run
from anomdrift.noise import Noise, estimate_noise, month_weight
from anomdrift.panel import Panel, blocks


@dataclass(frozen=True)
class Score:
    """Scores of one month, all per anomaly.

    ``joint`` and ``marginal`` are log densities. With d the forecast minus the reference
    forecast, e the error of the reference and C the noise covariance, ``cross`` is d' C^-1 e and
    ``square`` is d' C^-1 d (docs/theory.md, Section 4). ``weight`` is the realised precision of
    the month.
    """

    year: int
    month: int
    count: int
    joint: float
    marginal: float
    squared_error: float
    cross: float
    square: float
    weight: float


def log_scores(y: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> tuple[float, float]:
    """Joint and average marginal Gaussian log density, both divided by the dimension."""
    chol = np.linalg.cholesky(cov)
    z = solve_triangular(chol, y - mean, lower=True)
    joint = -0.5 * (z @ z) - np.log(np.diag(chol)).sum() - 0.5 * y.size * LOG_2PI
    var = np.diag(cov)
    marginal = -0.5 * np.mean((y - mean) ** 2 / var + np.log(var) + LOG_2PI)
    return float(joint / y.size), float(marginal)


HyperRule = Callable[[int, Panel, Noise], Hyper]


def real_time_scores(
    panel: Panel,
    rules: dict[str, HyperRule],
    first_year: int,
    last_year: int,
    reference: str = "static",
) -> dict[str, list[Score]]:
    """Score every rule on the eligible anomalies, year by year.

    On 1 January the forecaster holds the eligible anomalies with their history, sets
    the noise covariance and asks each rule for hyperparameters. Within the year each month is
    predicted, scored and only then used to update the state. The weight of a month is computed
    after it is scored, from its distance to the historical averages, and is the same for all
    rules.
    """
    out: dict[str, list[Score]] = {name: [] for name in rules}
    order = [reference, *(name for name in rules if name != reference)]
    for year in range(first_year, last_year + 1):
        known = panel.known_at(year)
        noise = estimate_noise(known)
        check_noise(noise.cov, known.n)
        known = known.weighted(noise.weight)
        history = blocks(known)
        average = np.nanmean(known.y, axis=0)
        columns = panel.eligible(year)
        rows = np.flatnonzero(panel.year == year)
        current = Panel(
            panel.y[np.ix_(rows, columns)],
            panel.year[rows],
            known.sample_end,
            known.published,
            known.cluster,
        )
        base: dict[int, np.ndarray] = {}
        for name in order:
            filt = Filter(rules[name](year, known, noise), known.cluster, noise.cov)
            run(filt, history)
            filt.next_year(year - int(known.year[-1]))
            for t in range(rows.size):
                present = np.flatnonzero(~np.isnan(current.y[t]))
                if present.size == 0:
                    continue
                own = noise.cov[np.ix_(present, present)]
                gap = current.y[t, present] - average[present]
                weight = month_weight(gap @ np.linalg.solve(own, gap), present.size, noise.tail)
                month = Panel(
                    current.y[[t]],
                    current.year[[t]],
                    known.sample_end,
                    known.published,
                    known.cluster,
                    np.array([weight]),
                )
                block = blocks(month)[0]
                mean, cov = filt.predict(block.present, block.stage)
                cov = cov + noise.typical * own
                if name == reference:
                    base[t] = mean
                move = mean - base[t]
                weighted = np.linalg.solve(own, move)
                joint, marginal = log_scores(block.mean, mean, cov)
                error = float(np.mean((block.mean - mean) ** 2))
                n = block.present.size
                cross = float(weighted @ (block.mean - base[t])) / n
                square = float(weighted @ move) / n
                out[name].append(
                    Score(year, t + 1, n, joint, marginal, error, cross, square, weight)
                )
                filt.update(block)
    return out
