"""Exact quantities for one canonical mode of a balanced panel (docs/theory.md, Section 3).

A mode is a scalar series x_a = z_a + e_a over years a = 1..A with cov(z_a, z_b) =
signal * phi^|a-b| and e_a ~ N(0, 1/12): the yearly average of monthly noise of unit variance.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh
from scipy.stats import norm

YEAR_NOISE = 1.0 / 12.0


def modes(v: np.ndarray, noise: np.ndarray) -> np.ndarray:
    """Signal variances of the independent modes: eigenvalues of V relative to C."""
    return np.maximum(eigh(v, noise, eigvals_only=True), 0.0)


def _distance(years: int) -> np.ndarray:
    a = np.arange(years)
    return np.abs(a[:, None] - a[None, :]).astype(float)


def drift_information(
    signal: np.ndarray, years: int, free_variance: bool = False, free_mean: bool = False
) -> float:
    """Fisher information about gamma at gamma = 0, summed over modes (Proposition 5).

    By default the mean and the signal variances are known. ``free_variance`` treats each signal
    variance as unknown and returns the efficient information. ``free_mean`` gives each mode an
    unknown mean, after which the signal variance no longer matters.
    """
    ratio = np.atleast_1d(np.asarray(signal, dtype=float)) / YEAR_NOISE
    a2 = float(years) ** 2
    level = 1.0 / (1.0 + years * ratio)
    core = (2.0 * a2 + 7.0) / 45.0 * np.ones_like(ratio)
    if not free_mean:
        core += (a2 - 4.0) / 90.0 * level
        if not free_variance:
            core += (a2 - 1.0) / 9.0 * level**2
    return float(0.5 * (a2 - 1.0) * np.sum(ratio**2 * core))


def drift_information_limit(signal: np.ndarray, years: int) -> float:
    """Leading term (A^4 / 45) * sum (signal / noise)^2, valid when A * signal / noise is large."""
    return years**4 / 45.0 * float(np.sum((np.atleast_1d(signal) / YEAR_NOISE) ** 2))


def common_variance_bound(v_common: float, mu_sd: float = 1.0) -> float:
    """Smallest standard deviation of an unbiased estimate of v_common when gamma = 0.

    It holds for any number of anomalies and years (Proposition 10).
    """
    return float(np.sqrt(2.0) * (mu_sd**2 + v_common))


def selection_bias(theta: float, months: int, hurdle: float = 1.96) -> float:
    """Excess of the sample mean over theta, given that its t statistic passed ``hurdle``.

    Returns have unit variance, so the sample mean is N(theta, 1 / months).
    """
    sd = 1.0 / np.sqrt(months)
    cut = hurdle - theta / sd
    return float(sd * np.exp(norm.logpdf(cut) - norm.logsf(cut)))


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
