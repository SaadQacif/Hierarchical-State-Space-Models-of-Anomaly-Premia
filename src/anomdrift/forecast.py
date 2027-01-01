"""One-month-ahead predictive densities, produced and scored in real time."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular
from scipy.stats import norm

from anomdrift.criterion import compress
from anomdrift.model import LOG_2PI, Filter, Hyper, check_noise
from anomdrift.noise import Noise, estimate_noise, month_weight
from anomdrift.panel import Panel

HALF_WIDTH = float(norm.ppf(0.95))


@dataclass(frozen=True)
class Score:
    """Scores of one month, all per anomaly.

    ``joint`` and ``marginal`` are log densities. With d the forecast minus the reference
    forecast, e the error of the reference and C the noise covariance, ``cross`` is d' C^-1 e and
    ``square`` is d' C^-1 d (docs/theory.md, Section 4). ``weight`` is the realised precision of
    the month. For calibration, ``inside`` is the share of returns within their central 90
    percent interval and ``distance`` the squared Mahalanobis distance of the month, with
    expectation one.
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
    inside: float
    distance: float


def log_scores(
    y: np.ndarray, mean: np.ndarray, cov: np.ndarray
) -> tuple[float, float, float, float]:
    """Joint and average marginal log density per dimension, and two calibration statistics."""
    chol = np.linalg.cholesky(cov)
    z = solve_triangular(chol, y - mean, lower=True)
    joint = -0.5 * (z @ z) - np.log(np.diag(chol)).sum() - 0.5 * y.size * LOG_2PI
    var = np.diag(cov)
    marginal = -0.5 * np.mean((y - mean) ** 2 / var + np.log(var) + LOG_2PI)
    inside = np.mean(np.abs(y - mean) <= HALF_WIDTH * np.sqrt(var))
    return float(joint / y.size), float(marginal), float(inside), float(z @ z / y.size)


NoiseModel = Callable[[Panel], Noise]
HyperRule = Callable[[int, Panel, Noise], Hyper]


def real_time_scores(
    panel: Panel,
    rules: dict[str, HyperRule],
    first_year: int,
    last_year: int,
    reference: str = "static",
    noise_model: NoiseModel = estimate_noise,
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
        noise = noise_model(known)
        check_noise(noise.cov, known.n)
        known = known.weighted(noise.weight)
        history = compress(known, noise.cov)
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
        stage = current.stage()[0]
        base: dict[int, np.ndarray] = {}
        for name in order:
            hyper = rules[name](year, known, noise)
            filt = Filter(hyper, known.cluster, noise.cov)
            for k, past in enumerate(history):
                filt.condition(past.present, past.stage, past.mean, past.total(hyper))
                following = history[k + 1].year if k + 1 < len(history) else year
                filt.next_year(following - past.year)
            # Expected returns plus the shock of the year form one vector that is constant until
            # December, so the months of the year update its mean and covariance directly.
            centre, spread = filt.predict(np.arange(known.n), stage)
            spread = spread + hyper.shock_covariance(noise.cov)
            for t in range(rows.size):
                present = np.flatnonzero(~np.isnan(current.y[t]))
                if present.size == 0:
                    continue
                own = noise.cov[np.ix_(present, present)]
                y = current.y[t, present]
                gap = y - average[present]
                weight = month_weight(gap @ np.linalg.solve(own, gap), present.size, noise.tail)
                mean, level = centre[present], spread[np.ix_(present, present)]
                cov = level + noise.typical * own
                if name == reference:
                    base[t] = mean
                move = mean - base[t]
                weighted = np.linalg.solve(own, move)
                joint, marginal, inside, distance = log_scores(y, mean, cov)
                error = float(np.mean((y - mean) ** 2))
                n = present.size
                cross = float(weighted @ (y - base[t])) / n
                square = float(weighted @ move) / n
                out[name].append(
                    Score(
                        year,
                        t + 1,
                        n,
                        joint,
                        marginal,
                        error,
                        cross,
                        square,
                        weight,
                        inside,
                        distance,
                    )
                )
                gain = np.linalg.solve(level + own / weight, spread[present]).T
                centre = centre + gain @ (y - mean)
                spread = spread - gain @ spread[present]
    return out
