"""Exact quantities for one canonical mode of a balanced panel (docs/theory.md, Section 3).

A mode is a scalar series x_a = z_a + e_a over years a = 1..A with cov(z_a, z_b) =
signal * phi^|a-b| and e_a ~ N(0, 1/12): the yearly average of monthly noise of unit variance.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh

YEAR_NOISE = 1.0 / 12.0


def modes(v: np.ndarray, noise: np.ndarray) -> np.ndarray:
    """Signal variances of the independent modes: eigenvalues of V relative to C."""
    return np.maximum(eigh(v, noise, eigvals_only=True), 0.0)


def _distance(years: int) -> np.ndarray:
    a = np.arange(years)
    return np.abs(a[:, None] - a[None, :]).astype(float)


def drift_information(signal: np.ndarray, years: int) -> float:
    """Fisher information about gamma at gamma = 0, summed over modes with known variances."""
    d = _distance(years)
    total = 0.0
    for s in np.atleast_1d(signal):
        omega = s + YEAR_NOISE * np.eye(years)
        m = np.linalg.solve(omega, -s * d)
        total += 0.5 * np.sum(m * m.T)
    return total


def drift_information_limit(signal: np.ndarray, years: int) -> float:
    """Large-A value of the same information: (A^4 / 45) * sum (signal / noise)^2."""
    return years**4 / 45.0 * float(np.sum((np.atleast_1d(signal) / YEAR_NOISE) ** 2))


def expected_gain(signal: np.ndarray, gamma: float, years: int, loading: float = 1.0) -> float:
    """Expected joint log score of the true drifting forecaster minus the static one.

    Both know the variances. The value is for the first month after ``years`` of history and is
    summed over modes. The history has loading one and the forecast month has ``loading``.
    """
    d = _distance(years)
    ahead = np.exp(-gamma * np.arange(years, 0, -1))
    total = 0.0
    for s in np.atleast_1d(signal):
        if s == 0.0:
            continue
        omega = s * np.exp(-gamma * d) + YEAR_NOISE * np.eye(years)
        cross = s * ahead
        drifting = s - cross @ np.linalg.solve(omega, cross)
        weight = np.full(years, s / (years * s + YEAR_NOISE))
        claimed = s * YEAR_NOISE / (years * s + YEAR_NOISE)
        actual = s - 2.0 * weight @ cross + weight @ omega @ weight
        drifting, claimed, actual = (loading**2 * x for x in (drifting, claimed, actual))
        total += 0.5 * (
            np.log((claimed + 1.0) / (drifting + 1.0)) + (actual + 1.0) / (claimed + 1.0) - 1.0
        )
    return total


def steady_gain(q: float) -> float:
    """Steady-state Kalman gain of the local-level model with signal-to-noise ratio q."""
    return 0.5 * (np.sqrt(q * q + 4.0 * q) - q)


def ratio_from_decay(delta: float) -> float:
    """The q whose steady-state filter weights the past by exp(-delta * lag)."""
    gain = -np.expm1(-delta)
    return gain * gain / (1.0 - gain)
