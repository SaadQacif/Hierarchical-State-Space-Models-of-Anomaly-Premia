"""Noise covariance and month weights, estimated without a model of expected returns.

Deviations from the average of a calendar year do not depend on expected returns when those are
constant within the year, so they inform about noise whatever the drift is. Every method that is
compared receives the same estimates.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize_scalar
from scipy.special import gammaln

from anomdrift.panel import Panel

FOLDS = 5
SHARES = (0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5)
TAIL_RANGE = (2.1, 1e4)


@dataclass(frozen=True)
class Noise:
    """Noise in month t is N(0, cov / weight_t).

    ``typical`` times ``cov`` has the average variance of the past months, estimated without
    weights and therefore without bias. It describes a month whose size is not known yet.
    ``tail`` is the estimated degrees of freedom of the size of months and ``own`` the share of
    the variance that is taken to be specific to each anomaly.
    """

    cov: np.ndarray
    weight: np.ndarray
    typical: float
    tail: float
    own: float = 0.0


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


def _quadratics(panel: Panel, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Size of each month, e' C^-1 e over the series present, their number and log det C.

    e is the deviation from the average of the series over its year. That average absorbs the
    share w_t / sum(w) of the month, which is divided out. A series with one month in the year
    says nothing about noise and is left out of that month.
    """
    quadratic, count = np.zeros(len(panel.year)), np.zeros(len(panel.year), dtype=int)
    volume = np.zeros(len(panel.year))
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
            chol = np.linalg.cholesky(cov[np.ix_(index, index)])
            z = solve_triangular(chol, e.T, lower=True, check_finite=False)
            quadratic[rows.start + months] = np.sum(z**2, axis=0)
            volume[rows.start + months] = 2.0 * np.log(np.diag(chol)).sum()
            count[rows.start + months] = index.size
    return quadratic, count, volume


def shrunk_covariance(panel: Panel) -> np.ndarray:
    return shrink(*pooled_covariance(panel), panel.cluster)


def shrink(
    cov: np.ndarray, dof: np.ndarray, cluster: np.ndarray, floor: float = 0.02, own: float = 0.0
) -> np.ndarray:
    """Shrink pairwise correlations towards one value within and one value across clusters.

    The intensity is the Schaefer-Strimmer plug-in: the summed sampling variance of the
    correlations over their summed squared distance from the target. Pairs that never overlap
    take the target. Eigenvalues are floored so that the result is usable for conditioning. Last,
    a share ``own`` of every variance is made specific to its anomaly, which multiplies all
    correlations by 1 - own.
    """
    sd = np.sqrt(np.diag(cov))
    if not np.all(np.isfinite(sd)) or np.any(sd <= 0):
        raise ValueError("every anomaly needs at least two months in some year")
    corr = cov / np.outer(sd, sd)
    n = cluster.size
    known = (dof >= 24) & ~np.eye(n, dtype=bool)
    same = cluster[:, None] == cluster[None, :]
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
    out *= 1.0 - own
    np.fill_diagonal(out, 1.0)
    return out * np.outer(sd, sd)


def month_weight(quadratic, count, tail: float):
    """Posterior mean of the precision of a month under Student noise with ``tail`` degrees.

    ``quadratic`` is e' C^-1 e for the ``count`` series present. With many series the prior
    hardly matters and the weight is close to count / quadratic.
    """
    return (tail + count) / (tail + quadratic)


def _tail_index(quadratic: np.ndarray, count: np.ndarray) -> float:
    """Degrees of freedom that maximise the multivariate Student density of the months."""
    q, m = quadratic[count > 0], count[count > 0]

    def loss(log_tail: float) -> float:
        return -float(np.sum(_student(q, m, float(np.exp(log_tail)))))

    return float(np.exp(minimize_scalar(loss, bounds=np.log(TAIL_RANGE), method="bounded").x))


def _student(quadratic: np.ndarray, count: np.ndarray, tail: float) -> np.ndarray:
    """Log density of months under Student noise, without log det C and constants."""
    level = gammaln((tail + count) / 2) - gammaln(tail / 2) - 0.5 * count * np.log(tail)
    return level - 0.5 * (tail + count) * np.log1p(quadratic / tail)


def own_share(panel: Panel, tail: float) -> float:
    """Share of the variance specific to each anomaly, by cross-validation over years.

    Many anomalies are close variants of each other, so the sample correlation has directions
    with almost no variance, and their variance is underestimated most. The share is the one under
    which the years left out, in turn one of five sets of consecutive years, are most likely.
    """
    folds = np.array_split(np.unique(panel.year), FOLDS)
    parts = []
    for fold in folds:
        rows = np.isin(panel.year, fold)
        part = Panel(
            panel.y[rows],
            panel.year[rows],
            panel.sample_end,
            panel.published,
            panel.cluster,
            panel.weight[rows],
        )
        cov, dof = pooled_covariance(part)
        parts.append((part, np.where(dof > 0, cov * dof, 0.0), dof))
    score = np.zeros(len(SHARES))
    for part, total, dof in parts:
        rest = sum(d for _, _, d in parts) - dof
        # An anomaly that the other years hardly show cannot be judged in this one.
        keep = np.flatnonzero(np.diag(rest) >= 24)
        if keep.size == 0:
            continue
        at = np.ix_(keep, keep)
        with np.errstate(invalid="ignore"):
            cov = (sum(t for _, t, _ in parts) - total)[at] / rest[at]
        plain = shrink(cov, rest[at], panel.cluster[keep])
        for k, share in enumerate(SHARES):
            fitted = (1.0 - share) * plain + share * np.diag(np.diag(plain))
            quadratic, count, volume = _quadratics(part.columns(keep), fitted)
            score[k] += np.sum(_student(quadratic, count, tail) - 0.5 * volume)
    return SHARES[int(np.argmax(score))]


def estimate_noise(
    panel: Panel, rounds: int = 50, tolerance: float = 0.01, share: float | None = None
) -> Noise:
    """Maximum likelihood for Student noise with one precision per month, by alternation.

    Each round updates the covariance given the weights, the tail index given the size of the
    months, and the weights given both. Dividing the weights by their average is the expanded
    step of Liu, Rubin and Wu (1998), which has the same fixed point and gets there faster. The
    share of specific variance is chosen at the first fixed point and then held, unless ``share``
    gives it.
    """
    raw, dof = pooled_covariance(panel.weighted(np.ones(len(panel.year))))
    months = np.diag(dof) / np.diag(dof).sum()
    weight, own = np.ones(len(panel.year)), 0.1 if share is None else share
    settled = share is not None
    for _ in range(rounds):
        current = panel.weighted(weight)
        cov = shrink(*pooled_covariance(current), panel.cluster, own=own)
        quadratic, count, _ = _quadratics(current, cov)
        tail = _tail_index(quadratic, count)
        new = np.where(count > 0, month_weight(quadratic, count, tail), 1.0)
        new /= new.mean()
        change = np.max(np.abs(np.log(new / weight)))
        weight = new
        if change >= tolerance:
            continue
        if settled:
            return Noise(cov, weight, float(months @ (np.diag(raw) / np.diag(cov))), tail, own)
        chosen, settled = own_share(panel.weighted(weight), tail), True
        if chosen == own:
            return Noise(cov, weight, float(months @ (np.diag(raw) / np.diag(cov))), tail, own)
        own = chosen
    raise RuntimeError(f"the noise estimate did not settle in {rounds} rounds")
