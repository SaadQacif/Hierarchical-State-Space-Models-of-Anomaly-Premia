"""Simpler forecasts of next year's expected returns, and the yearly comparison of hypothesis H3.

Every rule sees the same thing on 1 January: the scaled returns of the anomalies published by then,
the month weights and the noise covariance. It returns one number per anomaly, its forecast of the
average scaled return over the calendar year that begins. All anomalies it is asked about are
published, so a rule that knows a publication haircut applies it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from anomdrift.criterion import compress
from anomdrift.fit import STUDY, NestedFit, Variant, fit_nested, fit_static
from anomdrift.model import Filter, Hyper, check_noise
from anomdrift.noise import Noise, estimate_noise
from anomdrift.panel import POST_PUBLICATION, Panel

Rule = Callable[[int, Panel, Noise], np.ndarray]
HALF_LIVES = (1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0, 40.0)  # years


def weighted_mean(panel: Panel, use: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Average return per anomaly with the month weights, and the summed weight behind it."""
    seen = ~np.isnan(panel.y)
    if use is not None:
        seen &= use
    mass = panel.weight @ seen
    with np.errstate(invalid="ignore", divide="ignore"):
        return panel.weight @ np.where(seen, panel.y, 0.0) / mass, mass


def zero(year: int, known: Panel, noise: Noise) -> np.ndarray:
    return np.zeros(known.n)


def expanding_mean(year: int, known: Panel, noise: Noise) -> np.ndarray:
    """The anomaly's own average over all months so far."""
    return weighted_mean(known)[0]


def publication_adjusted(year: int, known: Panel, noise: Noise) -> np.ndarray:
    """The average of the original sample, cut by the average decline after publication.

    The share kept is the slope through the origin of post-publication on original-sample averages,
    weighted by the post-publication months behind them, over the anomalies with at least a year
    of both (after McLean and Pontiff, 2016). Before any anomaly has such a year nothing is cut.
    An anomaly without months in its original sample gets the average of the others.
    """
    stage = known.stage()
    before, _ = weighted_mean(known, stage == 0)
    after, mass = weighted_mean(known, stage == POST_PUBLICATION)
    months = np.sum((stage == POST_PUBLICATION) & ~np.isnan(known.y), axis=0)
    both = (months >= 12) & np.isfinite(before)
    kept = 1.0
    if both.any():
        x, y, w = before[both], after[both], mass[both]
        kept = float(np.sum(w * x * y) / np.sum(w * x * x))
    return kept * np.where(np.isfinite(before), before, np.nanmean(before))


def discoveries(year: int, known: Panel, noise: Noise, rate: float = 0.05) -> np.ndarray:
    """Own average for anomalies that pass Benjamini and Hochberg (1995), zero for the others."""
    mean, mass = weighted_mean(known)
    p = 2.0 * norm.sf(np.abs(mean) * np.sqrt(mass / np.diag(noise.cov)))
    order = np.argsort(p)
    passed = np.flatnonzero(p[order] <= rate * np.arange(1, p.size + 1) / p.size)
    out = np.zeros(known.n)
    if passed.size:
        keep = order[: passed[-1] + 1]
        out[keep] = mean[keep]
    return out


def posterior(hyper: Hyper, known: Panel, noise: np.ndarray, year: int) -> np.ndarray:
    """Expected return of each published anomaly in ``year`` given the data."""
    filt = Filter(hyper, known.cluster, noise)
    past = compress(known, noise)
    for k, block in enumerate(past):
        filt.condition(block.present, block.stage, block.mean, block.total(hyper))
        following = past[k + 1].year if k + 1 < len(past) else year
        filt.next_year(following - block.year)
    everyone = np.arange(known.n)
    return filt.predict(everyone, np.full(known.n, POST_PUBLICATION))[0]


def static_plain(year: int, known: Panel, noise: Noise, shock: bool = True) -> np.ndarray:
    """Hierarchical shrinkage with constant expected returns and no haircuts."""
    fit = fit_static(known, noise.cov, variant=Variant(haircut=False, shock=shock))
    return posterior(fit.hyper, known, noise.cov, year)


def discounted(half_life: float) -> Rule:
    """The same shrinkage on a history whose precision halves every ``half_life`` years.

    The discount takes the place of a model for what changes, so the rule has no yearly shocks.
    """

    def rule(year: int, known: Panel, noise: Noise) -> np.ndarray:
        age = np.arange(len(known.year), 0, -1) - 0.5
        faded = known.weighted(known.weight * 0.5 ** (age / (12.0 * half_life)))
        return static_plain(year, faded, noise, shock=False)

    return rule


class Models:
    """The static and the drifting model, estimated again each year from the last optimum."""

    def __init__(self, variant: Variant = STUDY) -> None:
        self.variant = variant
        self.fits: dict[int, NestedFit] = {}

    def fit(self, year: int, known: Panel, noise: Noise) -> NestedFit:
        if year not in self.fits:
            previous = self.fits.get(year - 1)
            self.fits[year] = fit_nested(
                known, noise.cov, self.variant, starts=(0.03,), previous=previous
            )
        return self.fits[year]

    def static(self, year: int, known: Panel, noise: Noise) -> np.ndarray:
        return posterior(self.fit(year, known, noise).static.hyper, known, noise.cov, year)

    def drift(self, year: int, known: Panel, noise: Noise) -> np.ndarray:
        return posterior(self.fit(year, known, noise).drifting.hyper, known, noise.cov, year)


def simple_rules(half_life: float) -> dict[str, Rule]:
    """The six rules of the preregistration, Section 4."""
    return {
        "zero": zero,
        "expanding mean": expanding_mean,
        "publication-adjusted mean": publication_adjusted,
        "static, no haircuts": static_plain,
        "discoveries": discoveries,
        "static, discounted": discounted(half_life),
    }


@dataclass(frozen=True)
class YearlyErrors:
    """Mean squared error over anomalies of each rule, one entry per forecast year."""

    years: np.ndarray
    count: np.ndarray
    error: dict[str, np.ndarray]


def yearly_errors(
    panel: Panel,
    rules: Mapping[str, Rule],
    first_year: int,
    last_year: int,
    noise_model: Callable[[Panel], Noise] = estimate_noise,
) -> YearlyErrors:
    """Forecast each calendar year on its first day and compare with the average that follows.

    The outcome of a forecast ends with the year, so no outcome reaches into the next period of
    the study. An anomaly counts in a year if at least one of its months is observed.
    """
    years = np.arange(first_year, last_year + 1)
    error = {name: np.empty(years.size) for name in rules}
    count = np.empty(years.size, dtype=int)
    for k, year in enumerate(years):
        known = panel.known_at(int(year))
        noise = noise_model(known)
        check_noise(noise.cov, known.n)
        known = known.weighted(noise.weight)
        rows = panel.year == year
        ahead = panel.y[np.ix_(rows, panel.eligible(int(year)))]
        seen = (~np.isnan(ahead)).any(axis=0)
        outcome = np.nanmean(ahead[:, seen], axis=0)
        count[k] = seen.sum()
        for name, rule in rules.items():
            forecast = rule(int(year), known, noise)
            if forecast.shape != (known.n,) or not np.all(np.isfinite(forecast)):
                raise ValueError(f"the rule {name!r} did not forecast every anomaly")
            error[name][k] = np.mean((outcome - forecast[seen]) ** 2)
    return YearlyErrors(years, count, error)


def holm(p_values: Mapping[str, float]) -> dict[str, float]:
    """Holm's adjusted p-values."""
    order = sorted(p_values, key=lambda name: p_values[name])
    out, worst = {}, 0.0
    for k, name in enumerate(order):
        worst = max(worst, min(1.0, (len(order) - k) * p_values[name]))
        out[name] = worst
    return {name: out[name] for name in p_values}
