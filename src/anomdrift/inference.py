"""Uncertainty of an average score difference between two forecasters."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq


@dataclass(frozen=True)
class Interval:
    mean: float
    low: float
    high: float


def block_deviations(
    series: np.ndarray, block: int, draws: int, rng: np.random.Generator
) -> np.ndarray:
    """Bootstrap deviations of the column means of ``series`` (months in rows), one row a draw.

    Blocks of consecutive months are drawn with replacement, the last one cut to fit. Moving
    blocks weight the ends of the sample less, so deviations are taken from the mean of the
    bootstrap world and not from the sample mean.
    """
    series = np.asarray(series, dtype=float)
    n = series.shape[0]
    if not 1 <= block <= n:
        raise ValueError("the block length must lie between 1 and the number of months")
    sums = np.vstack([np.zeros(series.shape[1]), np.cumsum(series, axis=0)])
    whole, rest = divmod(n, block)
    pieces = sums[block:] - sums[: n - block + 1]
    total = pieces[rng.integers(0, len(pieces), (draws, whole))].sum(axis=1)
    centre = whole * pieces.mean(axis=0)
    if rest:
        ends = sums[rest:] - sums[: n - rest + 1]
        total = total + ends[rng.integers(0, len(ends), draws)]
        centre = centre + ends.mean(axis=0)
    return (total - centre) / n


def moving_block_bootstrap(
    d: np.ndarray, block: int, draws: int, rng: np.random.Generator, level: float = 0.95
) -> Interval:
    """Basic (reflected) moving-block bootstrap interval for the mean of a monthly series."""
    d = np.asarray(d, dtype=float)
    deviation = block_deviations(d[:, None], block, draws, rng)[:, 0]
    tail = (1.0 - level) / 2.0
    low, high = np.quantile(deviation, [tail, 1.0 - tail])
    mean = float(d.mean())
    return Interval(mean, mean - float(high), mean - float(low))


def slope_interval(
    cross: np.ndarray,
    square: np.ndarray,
    block: int,
    draws: int,
    rng: np.random.Generator,
    level: float = 0.95,
    widest: float = 50.0,
) -> Interval:
    """Slope sum(cross) / sum(square) with the interval that inverts the block bootstrap.

    A value b belongs to the interval when the bootstrap interval for the mean of
    cross - b * square contains zero. Ends beyond ``widest`` are reported as infinite.
    """
    pair = np.column_stack([cross, square]).astype(float)
    mean = pair.mean(axis=0)
    if mean[1] <= 0:
        raise ValueError("the forecasts never differ, so the slope is not defined")
    deviation = block_deviations(pair, block, draws, rng)
    tail = (1.0 - level) / 2.0

    def edge(b: float, probability: float) -> float:
        quantile = np.quantile(deviation[:, 0] - b * deviation[:, 1], probability)
        return float(mean[0] - b * mean[1] - quantile)

    slope = float(mean[0] / mean[1])
    ends = []
    for side, probability in ((-1.0, 1.0 - tail), (1.0, tail)):
        far = slope + side * widest
        if edge(far, probability) * edge(slope, probability) > 0:
            ends.append(side * np.inf)
        else:
            low, high = sorted((slope, far))
            ends.append(float(brentq(edge, low, high, args=(probability,), xtol=1e-6)))
    return Interval(slope, *ends)
