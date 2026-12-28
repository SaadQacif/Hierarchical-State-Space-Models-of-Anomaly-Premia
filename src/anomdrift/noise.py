"""Noise covariance and month weights, estimated without a model of expected returns.

Deviations from the average of a calendar year do not depend on expected returns when those are
constant within the year, so they inform about noise whatever the drift is. Every method that is
compared receives the same estimates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from anomdrift.panel import Panel, blocks

TAIL = 5.0


@dataclass(frozen=True)
class Noise:
    """Noise in month t is N(0, cov / weight_t). ``typical`` is the average of 1 / weight."""

    cov: np.ndarray
    weight: np.ndarray
    typical: float


def pooled_covariance(panel: Panel) -> tuple[np.ndarray, np.ndarray]:
    """Pairwise weighted within-year covariance and its degrees of freedom."""
    n = panel.n
    total, dof = np.zeros((n, n)), np.zeros((n, n))
    for block in blocks(panel, scatter=True):
        if block.months < 2 or block.present.size == 0:
            continue
        index = np.ix_(block.present, block.present)
        total[index] += (block.scatter.T * block.weight) @ block.scatter
        dof[index] += block.months - 1
    with np.errstate(invalid="ignore"):
        cov = total / dof
    return cov, dof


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


def month_weight(quadratic: float, count: int) -> float:
    """Posterior mean of the precision of a month under Student noise with ``TAIL`` degrees.

    ``quadratic`` is e' C^-1 e for the ``count`` series present. With many series the prior
    hardly matters and the weight is close to count / quadratic.
    """
    return (TAIL + count) / (TAIL + quadratic)


def estimate_noise(panel: Panel, rounds: int = 20, tolerance: float = 0.01) -> Noise:
    """Alternate between the covariance given the weights and the weights given the covariance.

    Only the ratio cov / weight_t matters, so weights are scaled to average one in each round.
    """
    weight = np.ones(len(panel.year))
    for _ in range(rounds):
        current = Panel(
            panel.y, panel.year, panel.sample_end, panel.published, panel.cluster, weight
        )
        cov = shrunk_covariance(current)
        new = np.ones_like(weight)
        t = 0
        for block in blocks(current, scatter=True):
            rows = slice(t, t + block.months)
            t += block.months
            if block.months < 2 or block.present.size == 0:
                continue
            own = cov[np.ix_(block.present, block.present)]
            quadratic = np.sum(block.scatter * np.linalg.solve(own, block.scatter.T).T, axis=1)
            # The fitted average absorbs the share w_t / sum(w) of a month's variance.
            quadratic /= 1.0 - block.weight / block.precision
            new[rows] = [month_weight(q, block.present.size) for q in quadratic]
        new /= new.mean()
        change = np.max(np.abs(np.log(new / weight)))
        weight = new
        if change < tolerance:
            break
    return Noise(cov, weight, float(np.mean(1.0 / weight)))
