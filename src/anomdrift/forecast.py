"""One-month-ahead predictive densities, produced and scored in real time."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular

from anomdrift.model import LOG_2PI, Filter, Hyper, run
from anomdrift.noise import noise_covariance
from anomdrift.panel import Panel, blocks


@dataclass(frozen=True)
class Score:
    """Scores of one month. ``joint`` and ``marginal`` are log densities per anomaly."""

    year: int
    month: int
    count: int
    joint: float
    marginal: float
    squared_error: float


def log_scores(y: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> tuple[float, float]:
    """Joint and average marginal Gaussian log density, both divided by the dimension."""
    chol = np.linalg.cholesky(cov)
    z = solve_triangular(chol, y - mean, lower=True)
    joint = -0.5 * (z @ z) - np.log(np.diag(chol)).sum() - 0.5 * y.size * LOG_2PI
    var = np.diag(cov)
    marginal = -0.5 * np.mean((y - mean) ** 2 / var + np.log(var) + LOG_2PI)
    return float(joint / y.size), float(marginal)


HyperRule = Callable[[int, Panel, np.ndarray], Hyper]


def real_time_scores(
    panel: Panel, rules: dict[str, HyperRule], first_year: int, last_year: int
) -> dict[str, list[Score]]:
    """Score every rule on the anomalies already published, year by year.

    On 1 January the forecaster holds the anomalies published by then with their history, sets
    the noise covariance and asks each rule for hyperparameters. Within the year each month is
    predicted, scored and only then used to update the state.
    """
    out: dict[str, list[Score]] = {name: [] for name in rules}
    for year in range(first_year, last_year + 1):
        known = panel.known_at(year)
        noise = noise_covariance(known)
        history = blocks(known)
        columns = panel.published < year
        rows = np.flatnonzero(panel.year == year)
        current = Panel(
            panel.y[np.ix_(rows, columns)],
            panel.year[rows],
            known.sample_end,
            known.published,
            known.cluster,
        )
        for name, rule in rules.items():
            filt = Filter(rule(year, known, noise), known.cluster, noise)
            run(filt, history)
            filt.next_year(year - int(known.year[-1]))
            for t in range(rows.size):
                month = Panel(
                    current.y[[t]],
                    current.year[[t]],
                    known.sample_end,
                    known.published,
                    known.cluster,
                )
                block = blocks(month)[0]
                if block.present.size == 0:
                    continue
                mean, cov = filt.predict(block.present, block.stage)
                cov = cov + noise[np.ix_(block.present, block.present)]
                joint, marginal = log_scores(block.mean, mean, cov)
                error = float(np.mean((block.mean - mean) ** 2))
                out[name].append(Score(year, t + 1, block.present.size, joint, marginal, error))
                filt.update(block)
    return out
