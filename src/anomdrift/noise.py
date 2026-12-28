"""Noise covariance and month weights, estimated without a model of expected returns.

Deviations from the average of a calendar year do not depend on expected returns when those are
constant within the year, so they inform about noise whatever the drift is. Every method that is
compared receives the same estimates.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from anomdrift.panel import Panel

TAIL = 5.0


@dataclass(frozen=True)
class Noise:
    """Noise in month t is N(0, cov / weight_t). ``typical`` is the average of 1 / weight."""

    cov: np.ndarray
    weight: np.ndarray
    typical: float


def pooled_covariance(panel: Panel) -> tuple[np.ndarray, np.ndarray]:
    """Pairwise weighted within-year covariance and its degrees of freedom.

    Each pair uses the months of a year in which both series are present, with averages over
    those same months. A pair with m common months in a year contributes m - 1 degrees of
    freedom, and the estimate is unbiased for any pattern of missing months that does not depend
    on the noise (docs/theory.md, Section 1.1).
    """
    n = panel.n
    total, dof = np.zeros((n, n)), np.zeros((n, n))
    for rows in _years(panel):
        y, w = panel.y[rows], panel.weight[rows]
        seen = (~np.isnan(y)).astype(float)
        y = np.where(seen > 0, y, 0.0)
        weighted = y * w[:, None]
        count, mass = seen.T @ seen, (seen.T * w) @ seen
        first = weighted.T @ seen
        with np.errstate(invalid="ignore", divide="ignore"):
            within = weighted.T @ y - first * first.T / mass
        use = count >= 2
        total[use] += within[use]
        dof[use] += count[use] - 1
    with np.errstate(invalid="ignore"):
        cov = total / dof
    return cov, dof


def _years(panel: Panel) -> list[slice]:
    starts = np.flatnonzero(np.diff(panel.year, prepend=panel.year[0] - 1))
    return [slice(a, b) for a, b in pairwise([*starts, len(panel.year)])]


def _quadratics(panel: Panel, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Size of each month, e' C^-1 e over the series present, and the number of series.

    e is the deviation from the average of the series over its year. That average absorbs the
    share w_t / sum(w) of the month, which is divided out. A series with one month in the year
    says nothing about noise and is left out of that month.
    """
    quadratic, count = np.zeros(len(panel.year)), np.zeros(len(panel.year), dtype=int)
    for rows in _years(panel):
        y, w = panel.y[rows], panel.weight[rows]
        seen = ~np.isnan(y)
        mass = w @ seen
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = w @ np.where(seen, y, 0.0) / mass
            share = 1.0 - w[:, None] / mass
        usable = seen & (seen.sum(axis=0) >= 2)
        scaled = np.where(usable, (y - mean) / np.sqrt(np.where(usable, share, 1.0)), 0.0)
        patterns, member = np.unique(usable, axis=0, return_inverse=True)
        for k, pattern in enumerate(patterns):
            index = np.flatnonzero(pattern)
            if index.size == 0:
                continue
            months = np.flatnonzero(member.ravel() == k)
            e = scaled[np.ix_(months, index)]
            solved = np.linalg.solve(cov[np.ix_(index, index)], e.T).T
            quadratic[rows.start + months] = np.sum(e * solved, axis=1)
            count[rows.start + months] = index.size
    return quadratic, count


def shrunk_covariance(panel: Panel, floor: float = 0.02) -> np.ndarray:
    """Shrink pairwise correlations towards one value within and one value across clusters.

    The intensity is the Schaefer-Strimmer plug-in: the summed sampling variance of the
    correlations over their summed squared distance from the target. Pairs that never overlap
    take the target. Eigenvalues are floored so that the result is usable for conditioning.
    """
    cov, dof = pooled_covariance(panel)
    sd = np.sqrt(np.diag(cov))
    if not np.all(np.isfinite(sd)) or np.any(sd <= 0):
        raise ValueError("every anomaly needs at least two months in some year")
    corr = cov / np.outer(sd, sd)
    n = panel.n
    known = (dof >= 24) & ~np.eye(n, dtype=bool)
    same = panel.cluster[:, None] == panel.cluster[None, :]
    target = np.zeros((n, n))
    for group in (same, ~same):
        pick = group & known
        target[group] = np.average(corr[pick], weights=dof[pick]) if pick.any() else 0.0
    spread = np.sum((corr[known] - target[known]) ** 2)
    error = np.sum((1.0 - corr[known] ** 2) ** 2 / dof[known])
    weight = 1.0 if spread <= 0 else float(np.clip(error / spread, 0.0, 1.0))
    out = target.copy()
    out[known] = weight * target[known] + (1.0 - weight) * corr[known]
    np.fill_diagonal(out, 1.0)
    values, vectors = np.linalg.eigh(out)
    if values[0] < floor:
        out = (vectors * np.maximum(values, floor)) @ vectors.T
        scale = np.sqrt(np.diag(out))
        out /= np.outer(scale, scale)
    return out * np.outer(sd, sd)


def month_weight(quadratic, count):
    """Posterior mean of the precision of a month under Student noise with ``TAIL`` degrees.

    ``quadratic`` is e' C^-1 e for the ``count`` series present. With many series the prior
    hardly matters and the weight is close to count / quadratic.
    """
    return (TAIL + count) / (TAIL + quadratic)


def _level(panel: Panel, cov: np.ndarray) -> float:
    """Factor that makes the average noise variance equal to its unbiased estimate.

    Weights are shrunk towards one, more so when few series measure the size of a month, and
    this pulls the level of noise down by several percent in small cross-sections. The unweighted
    within-year variances have no such bias.
    """
    flat, dof = pooled_covariance(panel.weighted(np.ones(len(panel.year))))
    share = np.diag(dof) / np.diag(dof).sum()
    return float(share @ (np.diag(flat) / np.diag(cov)))


def estimate_noise(panel: Panel, rounds: int = 20, tolerance: float = 0.01) -> Noise:
    """Alternate between the covariance given the weights and the weights given the covariance.

    Only the ratio cov / weight_t matters, so weights are scaled to average one in each round.
    At the end the level is set by ``_level``.
    """
    weight = np.ones(len(panel.year))
    for _ in range(rounds):
        current = panel.weighted(weight)
        cov = shrunk_covariance(current)
        quadratic, count = _quadratics(current, cov)
        new = np.where(count > 0, month_weight(quadratic, count), 1.0)
        new /= new.mean()
        change = np.max(np.abs(np.log(new / weight)))
        weight = new
        if change < tolerance:
            typical = float(np.mean(1.0 / weight))
            return Noise(cov * _level(panel, cov * typical), weight, typical)
    raise RuntimeError(f"the noise estimate did not settle in {rounds} rounds")
