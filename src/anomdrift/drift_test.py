"""The test of gamma = 0 (hypothesis H4) with a null distribution drawn from the data.

The likelihood ratio has no tabulated law here: the parameter is on its boundary and the noise is
estimated from the same returns. Each null panel is built from the fitted static model, yearly
shocks of the estimated size and residual months, and goes through the whole estimation again,
noise included.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from anomdrift.criterion import compress
from anomdrift.fit import Fit, fit_nested
from anomdrift.model import Filter, Hyper
from anomdrift.noise import Noise, estimate_noise
from anomdrift.panel import Panel

# 97.5th percentile of the law of the ratio when the noise is known: zero or chi-squared with one
# degree of freedom, each with probability one half. H4 needs the ratio to exceed it as well.
MIXTURE = 3.8415


@dataclass(frozen=True)
class NullModel:
    """Everything a null panel is drawn from.

    ``shape`` holds one row per month: residuals divided by the size of the month, for every
    anomaly. Rows are drawn whole and at random, which keeps dependence across anomalies and heavy
    tails of single ones and removes any movement of the mean over time. No year receives a row
    twice, since two equal months would look like one month without noise. ``size`` holds the
    sizes, which are drawn in blocks of consecutive months to keep volatility persistent. The
    months drawn from need not be the months of ``panel``, which gives dates, categories and the
    pattern of missing months.
    """

    panel: Panel
    static: Fit
    level: float
    noise: np.ndarray
    residual: np.ndarray
    size: np.ndarray
    block: int = 12

    def draw(self, rng: np.random.Generator, hyper: Hyper | None = None) -> Panel:
        """A panel from the static fit, or from ``hyper``, whose expected returns may drift."""
        panel, hyper = self.panel, hyper or self.static.hyper
        months, n = panel.y.shape

        def deviation() -> np.ndarray:
            """One draw with the covariance V of the three levels of the hierarchy."""
            groups = rng.standard_normal(int(panel.cluster.max()) + 1)
            out = np.sqrt(hyper.v_common) * rng.standard_normal()
            out = out + np.sqrt(hyper.v_cluster) * groups[panel.cluster]
            return out + np.sqrt(hyper.v_own) * rng.standard_normal(n)

        years, row = np.unique(panel.year, return_inverse=True)
        path = np.empty((years.size, n))
        path[0] = deviation()
        for k, gap in enumerate(np.diff(years), 1):
            step, fresh = hyper.transition(int(gap))
            path[k] = step * path[k - 1]
            if fresh > 0.0:
                path[k] += np.sqrt(fresh) * deviation()
        pool = len(self.size)
        shape = _fill(self.residual[_distinct(panel.year, pool, rng)], self.noise, rng)
        starts = rng.integers(0, pool, -(-months // self.block))
        order = (starts[:, None] + np.arange(self.block)).ravel()[:months] % pool
        y = hyper.loading[panel.stage()] * (self.level + path[row]) + self.size[order, None] * shape
        if hyper.shock > 0.0:
            root = np.linalg.cholesky(hyper.shock_covariance(self.noise))
            y += (rng.standard_normal((years.size, n)) @ root.T)[row]
        y[np.isnan(panel.y)] = np.nan
        return Panel(y, panel.year, panel.sample_end, panel.published, panel.cluster)


def _distinct(year: np.ndarray, pool: int, rng: np.random.Generator) -> np.ndarray:
    """A random one of ``pool`` rows for each month, without repetition inside a year."""
    out = np.empty(year.size, dtype=int)
    for y in np.unique(year):
        rows = np.flatnonzero(year == y)
        out[rows] = rng.choice(pool, rows.size, replace=False)
    return out


def null_model(panel: Panel, noise: Noise, static: Fit) -> NullModel:
    """``panel`` carries the month weights of ``noise``, and ``static`` was fitted to it."""
    filt = Filter(static.hyper, panel.cluster, noise.cov)
    for year in compress(panel, noise.cov):
        filt.condition(year.present, year.stage, year.mean, year.total(static.hyper))
    residual = np.full(panel.y.shape, np.nan)
    for year in np.unique(panel.year):
        rows = panel.year == year
        y, w = panel.y[rows], panel.weight[rows][:, None]
        seen = ~np.isnan(y)
        mass = np.sum(w * seen, axis=0)
        usable = seen & (seen.sum(axis=0) >= 2)
        with np.errstate(invalid="ignore", divide="ignore"):
            gap = y - np.sum(np.where(seen, w * y, 0.0), axis=0) / mass
            # The average absorbs the share w / mass of the month, as in the noise estimator.
            residual[rows] = np.where(usable, gap * np.sqrt(w / (1.0 - w / mass)), np.nan)
    # Shapes and sizes multiply back to the average variance of the past.
    size = 1.0 / np.sqrt(panel.weight)
    return NullModel(panel, static, float(filt.state.mean[0]), noise.cov, residual, size)


def _fill(shape: np.ndarray, noise: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Complete each month for the anomalies it lacks, given those it has.

    A month from 1970 may be placed in 2010, when more anomalies exist. The rest is drawn from the
    Gaussian law with the estimated covariance, conditional on what the month shows.
    """
    out = shape.copy()
    seen = ~np.isnan(shape)
    patterns, member = np.unique(seen, axis=0, return_inverse=True)
    for k, pattern in enumerate(patterns):
        if pattern.all():
            continue
        months = np.flatnonzero(member.ravel() == k)
        have, lack = np.flatnonzero(pattern), np.flatnonzero(~pattern)
        cov, mean = noise[np.ix_(lack, lack)], np.zeros((months.size, lack.size))
        if have.size:
            across = np.linalg.solve(noise[np.ix_(have, have)], noise[np.ix_(have, lack)])
            mean = shape[np.ix_(months, have)] @ across
            cov = cov - noise[np.ix_(lack, have)] @ across
        root = np.linalg.cholesky(cov)
        out[np.ix_(months, lack)] = mean + rng.standard_normal(mean.shape) @ root.T
    return out


def likelihood_ratio(panel: Panel, starts: tuple[float, ...] = (0.03,)) -> tuple[float, Fit, Noise]:
    """Noise, static fit and likelihood ratio, from a panel without weights."""
    noise = estimate_noise(panel)
    nested = fit_nested(panel.weighted(noise.weight), noise.cov, starts=starts)
    return nested.likelihood_ratio, nested.static, noise


def drift_test(
    panel: Panel, draws: int, rng: np.random.Generator
) -> tuple[float, float, np.ndarray]:
    """Likelihood ratio, its p-value and the null draws."""
    observed, static, noise = likelihood_ratio(panel)
    model = null_model(panel.weighted(noise.weight), noise, static)
    null = np.array([likelihood_ratio(model.draw(rng))[0] for _ in range(draws)])
    return observed, p_value(observed, null), null


def p_value(observed: float, null: np.ndarray) -> float:
    return float((1 + np.sum(null >= observed)) / (1 + null.size))
