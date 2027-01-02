"""Inference on the forecast-revision slope.

Let a_t and b_t >= 0 be the monthly cross and square terms (docs/theory.md, Section 4). The slope
is beta = E sum a_t / E sum b_t. Every statement about a value beta_0 is a statement about the
mean of a_t - beta_0 b_t, which stays well defined when the b_t are tiny or concentrated in a few
months. Tests are run on that mean. Confidence sets collect the values that are not rejected.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import t as student_t


def resampling_weights(
    months: int, kind: str, block: int, draws: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Weights W and centre c such that W @ x - c @ x are bootstrap deviations of the mean of x.

    ``moving`` draws blocks of fixed length (Kunsch, 1989), ``stationary`` draws blocks of
    geometric length on a circle (Politis and Romano, 1994) and ``wild`` multiplies deviations by
    a Gaussian series with triangular autocorrelation (Shao, 2010).
    """
    if not 1 <= block <= months:
        raise ValueError("the block length must lie between 1 and the number of months")
    if kind == "moving":
        whole, rest = divmod(months, block)
        ends = np.zeros((draws, months + 1))
        centre = np.zeros(months)
        for length, count in ((block, whole), (rest, 1)):
            if length == 0:
                continue
            last = months - length
            starts = rng.integers(0, last + 1, (draws, count))
            rows = np.repeat(np.arange(draws), count)
            np.add.at(ends, (rows, starts.ravel()), 1.0)
            np.add.at(ends, (rows, starts.ravel() + length), -1.0)
            cover = np.convolve(np.ones(last + 1), np.ones(length))
            centre += count * cover / (last + 1)
        return np.cumsum(ends, axis=1)[:, :-1] / months, centre / months
    if kind == "stationary":
        fresh = rng.random((draws, months)) < 1.0 / block
        fresh[:, 0] = True
        jump = rng.integers(0, months, (draws, months))
        index = np.empty((draws, months), dtype=int)
        for t in range(months):
            follow = (index[:, t - 1] + 1) % months if t else jump[:, 0]
            index[:, t] = np.where(fresh[:, t], jump[:, t], follow)
        weights = np.zeros((draws, months))
        np.add.at(weights, (np.repeat(np.arange(draws), months), index.ravel()), 1.0)
        return weights / months, np.full(months, 1.0 / months)
    if kind == "wild":
        lag = np.abs(np.subtract.outer(np.arange(months), np.arange(months)))
        root = np.linalg.cholesky(np.maximum(1.0 - lag / block, 0.0) + 1e-10 * np.eye(months))
        w = rng.standard_normal((draws, months)) @ root.T
        return (w - w.mean(axis=1, keepdims=True)) / months, np.zeros(months)
    raise ValueError(f"unknown resampling scheme {kind!r}")


@dataclass(frozen=True)
class ConfidenceSet:
    """A union of disjoint closed intervals in increasing order; ends may be infinite."""

    estimate: float
    intervals: tuple[tuple[float, float], ...]

    def __contains__(self, value: float) -> bool:
        return any(low <= value <= high for low, high in self.intervals)

    @property
    def bounded(self) -> bool:
        return all(np.isfinite(end) for pair in self.intervals for end in pair)


@dataclass(frozen=True)
class SlopeInference:
    """One-sided p-values for beta > 0 and beta > 1/2 and the set of values not rejected.

    ``above_zero`` and ``above_half`` are the p-values that decide H1 and H2. They come from the
    moments E a > 0 and E (a - b / 2) > 0 and not from the shape of the confidence set, which can
    be unbounded or in two pieces.
    """

    above_zero: float
    above_half: float
    confidence: ConfidenceSet


def _pair(cross: np.ndarray, square: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cross, square = np.asarray(cross, dtype=float), np.asarray(square, dtype=float)
    if cross.ndim != 1 or cross.shape != square.shape or cross.size == 0:
        raise ValueError("cross and square must be vectors of the same length")
    if not (np.all(np.isfinite(cross)) and np.all(np.isfinite(square))):
        raise ValueError("cross and square must be finite")
    if np.any(square < 0):
        raise ValueError("square terms cannot be negative")
    if np.any((square == 0) & (cross != 0)):
        raise ValueError("a month without a revision cannot have a cross term")
    return cross, square


def _ratio(a: float, b: float) -> float:
    return a / b if b > 0 else float("nan")


def group_test(x: np.ndarray, group: np.ndarray) -> float:
    """One-sided p-value of a t test on group averages, against a mean of zero or less."""
    means = _group_means(np.asarray(x, dtype=float), group)
    spread = means.std(ddof=1)
    if spread == 0.0:
        return 0.0 if means[0] > 0 else 1.0
    return float(student_t.sf(np.sqrt(means.size) * means.mean() / spread, means.size - 1))


def _group_means(x: np.ndarray, group: np.ndarray) -> np.ndarray:
    labels = np.unique(group)
    if labels.size < 2:
        raise ValueError("the test needs at least two groups")
    return np.array([x[group == label].mean() for label in labels])


def group_inference(
    cross: np.ndarray, square: np.ndarray, group: np.ndarray, level: float = 0.95
) -> SlopeInference:
    """Inference from a t test on group averages (Ibragimov and Mueller, 2010).

    With calendar years as groups, dependence inside a year is unrestricted and years may have
    different variances. The values that a two-sided test does not reject solve one quadratic
    inequality, so the confidence set is exact: an interval, two rays or the whole line.
    """
    cross, square = _pair(cross, square)
    a, b = _group_means(cross, group), _group_means(square, group)
    q = a.size
    bound = student_t.ppf(0.5 + level / 2.0, q - 1) ** 2
    s = np.cov(a, b)
    # beta is kept when lead * beta^2 - 2 * half * beta + rest <= 0.
    lead = q * b.mean() ** 2 - bound * s[1, 1]
    half = q * a.mean() * b.mean() - bound * s[0, 1]
    rest = q * a.mean() ** 2 - bound * s[0, 0]
    return SlopeInference(
        group_test(cross, group),
        group_test(cross - 0.5 * square, group),
        ConfidenceSet(_ratio(a.mean(), b.mean()), _solve_quadratic(lead, half, rest)),
    )


def _solve_quadratic(lead: float, half: float, rest: float) -> tuple[tuple[float, float], ...]:
    """The set where lead * x^2 - 2 * half * x + rest <= 0, which can be a single point."""
    inf = float("inf")
    scale = max(abs(lead), abs(half), abs(rest))
    if scale == 0.0:
        return ((-inf, inf),)
    lead, half, rest = lead / scale, half / scale, rest / scale
    if abs(lead) < 1e-14:
        if abs(half) < 1e-14:
            return ((-inf, inf),) if rest <= 0 else ()
        root = rest / (2.0 * half)
        return ((root, inf),) if half > 0 else ((-inf, root),)
    disc = half * half - lead * rest
    if abs(disc) <= 4.0 * np.finfo(float).eps * max(half * half, abs(lead * rest)):
        # The quadratic touches zero: one point if it opens upwards, every value if downwards.
        point = float(half / lead)
        return ((point, point),) if lead > 0 else ((-inf, inf),)
    if disc < 0:
        return ((-inf, inf),) if lead < 0 else ()
    # The larger root in size first, then the other from the product, to avoid cancellation.
    big = half + np.copysign(np.sqrt(disc), half)
    roots = sorted((float(big / lead), float(rest / big)))
    if lead > 0:
        return ((roots[0], roots[1]),)
    return ((-inf, roots[0]), (roots[1], inf))


def bootstrap_deviations(
    cross: np.ndarray, square: np.ndarray, resampling: tuple[np.ndarray, np.ndarray]
) -> np.ndarray:
    """Joint bootstrap deviations of the two means, one row per draw."""
    weights, centre = resampling
    return (weights - centre) @ np.column_stack([cross, square])


def bootstrap_test(
    cross: np.ndarray,
    square: np.ndarray,
    value: float,
    resampling: tuple[np.ndarray, np.ndarray],
) -> tuple[float, float]:
    """One-sided p-values against a slope of at most, and of at least, ``value``."""
    deviation = bootstrap_deviations(cross, square, resampling) @ np.array([1.0, -value])
    observed = np.mean(cross) - value * np.mean(square)
    total = 1 + deviation.size
    return (
        float((1 + np.sum(deviation >= observed)) / total),
        float((1 + np.sum(deviation <= observed)) / total),
    )


def bootstrap_inference(
    cross: np.ndarray,
    square: np.ndarray,
    resampling: tuple[np.ndarray, np.ndarray],
    level: float = 0.95,
) -> SlopeInference:
    """Inference from a bootstrap of the moment, with the exact inversion of its test.

    For draw k the comparison of the bootstrap deviation with the observed moment is the sign of
    (A_k - a) - beta (B_k - b), which is linear in beta and changes at one point. The p-values are
    therefore step functions with at most one step per draw. Sorting the steps gives every value
    of beta at once, with no search and no outer limit, up to the finitely many step points.
    """
    cross, square = _pair(cross, square)
    deviation = bootstrap_deviations(cross, square, resampling)
    a, b = cross.mean(), square.mean()
    height, slope = deviation[:, 0] - a, deviation[:, 1] - b
    draws = height.size
    # Draw k counts as "at least" where height - beta * slope >= 0, and as "at most" where <= 0.
    moving = slope != 0
    steps = height[moving] / slope[moving]
    order = np.argsort(steps)
    steps, falling = steps[order], (slope[moving] > 0)[order]
    level_draws = height[~moving]
    # On the far left every moving draw with positive slope is above, the others below.
    above = np.sum(falling) + np.cumsum(np.concatenate([[0], np.where(falling, -1, 1)]))
    below = moving.sum() - above
    above = above + np.sum(level_draws >= 0)
    below = below + np.sum(level_draws <= 0)
    tail = (1.0 - level) / 2.0
    kept = np.minimum(1 + above, 1 + below) / (1 + draws) > tail
    edges = np.concatenate([[-np.inf], steps, [np.inf]])
    pieces: list[tuple[float, float]] = []
    for j in np.flatnonzero(kept):
        low, high = float(edges[j]), float(edges[j + 1])
        if low == high:
            continue
        if pieces and pieces[-1][1] == low:
            pieces[-1] = (pieces[-1][0], high)
        else:
            pieces.append((low, high))
    return SlopeInference(
        bootstrap_test(cross, square, 0.0, resampling)[0],
        bootstrap_test(cross, square, 0.5, resampling)[0],
        ConfidenceSet(_ratio(a, b), tuple(pieces)),
    )
