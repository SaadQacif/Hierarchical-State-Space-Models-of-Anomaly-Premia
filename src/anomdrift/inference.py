"""Uncertainty of an average score difference between two forecasters."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Interval:
    mean: float
    low: float
    high: float


def moving_block_bootstrap(
    d: np.ndarray, block: int, draws: int, rng: np.random.Generator, level: float = 0.95
) -> Interval:
    """Basic (reflected) moving-block bootstrap interval for the mean of a monthly series."""
    d = np.asarray(d, dtype=float)
    n = d.size
    if not 1 <= block <= n:
        raise ValueError("the block length must lie between 1 and the number of months")
    sums = np.concatenate([[0.0], np.cumsum(d)])
    pieces, rest = divmod(n, block)
    starts = rng.integers(0, n - block + 1, (draws, pieces))
    total = (sums[starts + block] - sums[starts]).sum(axis=1)
    if rest:
        last = rng.integers(0, n - rest + 1, draws)
        total = total + sums[last + rest] - sums[last]
    # Moving blocks weight the ends less, so the bootstrap world has its own centre.
    centre = pieces * np.mean(sums[block:] - sums[: n - block + 1])
    if rest:
        centre += np.mean(sums[rest:] - sums[: n - rest + 1])
    deviation = (total - centre) / n
    tail = (1.0 - level) / 2.0
    low, high = np.quantile(deviation, [tail, 1.0 - tail])
    mean = float(d.mean())
    return Interval(mean, mean - float(high), mean - float(low))
