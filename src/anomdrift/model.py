"""The model: hyperparameters, prior covariance and the Kalman filter.

For anomaly i in cluster k and month t of calendar year a, the scaled return is

    y_it = h_it * theta_ia + e_it,            e_t ~ N(0, C / w_t)
    theta_ia - mu = phi * (theta_i,a-1 - mu) + eta_ia,   eta_a ~ N(0, (1 - phi^2) V)
    V = v_g 11' + v_c BB' + v_a I

with loading h = 1 in sample, 1 - s between sample end and publication and 1 - p afterwards.
The state is (mu, u) with u = theta - mu. Setting phi = 1 gives static shrinkage and
s = p = 0 removes the publication haircut, so every comparison is between restrictions of one
likelihood.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace

import numpy as np
from scipy.linalg import cho_factor, solve_triangular

from anomdrift.panel import Block, Panel, blocks

LOG_2PI = float(np.log(2.0 * np.pi))


@dataclass(frozen=True)
class Hyper:
    """Variances are of monthly Sharpe ratios. ``gamma`` is the yearly rate of mean reversion.

    With ``walk`` expected returns follow a random walk with yearly variance 2 * gamma * V in
    place of the stationary process. The two agree to first order in gamma over one year, and
    the walk serves as an ablation.

    Each calendar year also has a shock that is common to its months and gone by the next year. Its
    covariance is ``shock`` * C / 12, where C is the noise covariance of a month. This is what
    positive autocorrelation of returns within a year adds to the variance of a yearly average.
    """

    v_common: float
    v_cluster: float
    v_own: float
    gamma: float = 0.0
    haircut_sample: float = 0.0
    haircut_published: float = 0.0
    mu_sd: float = 1.0
    walk: bool = False
    shock: float = 0.0

    def __post_init__(self) -> None:
        if not all(np.isfinite(getattr(self, f.name)) for f in fields(self)):
            raise ValueError("hyperparameters must be finite")
        variances = (self.v_common, self.v_cluster, self.v_own, self.shock)
        if min(*variances, self.gamma) < 0 or self.mu_sd <= 0:
            raise ValueError("variances and gamma cannot be negative and mu_sd must be positive")

    @property
    def phi(self) -> float:
        return float(np.exp(-self.gamma))

    @property
    def loading(self) -> np.ndarray:
        """Loading by stage: in sample, post sample, post publication."""
        return np.array([1.0, 1.0 - self.haircut_sample, 1.0 - self.haircut_published])

    def transition(self, years: int) -> tuple[float, float]:
        """Factor on the deviations and share of V that is added over ``years`` years."""
        if self.walk:
            return 1.0, 2.0 * self.gamma * years
        return float(np.exp(-self.gamma * years)), float(-np.expm1(-2.0 * self.gamma * years))

    def transition_slope(self, years: int) -> tuple[float, float]:
        """Derivatives of ``transition`` in gamma."""
        if self.walk:
            return 0.0, 2.0 * years
        step = float(np.exp(-self.gamma * years))
        return -years * step, 2.0 * years * step**2

    def shock_covariance(self, noise: np.ndarray) -> np.ndarray:
        """Covariance of the shock of a year, from the noise covariance of a month."""
        return self.shock / 12.0 * noise

    def static(self) -> Hyper:
        return replace(self, gamma=0.0)


def prior_covariance(hyper: Hyper, cluster: np.ndarray) -> np.ndarray:
    same = (cluster[:, None] == cluster[None, :]).astype(float)
    return hyper.v_common + hyper.v_cluster * same + hyper.v_own * np.eye(cluster.size)


def check_noise(noise: np.ndarray, n: int, condition: float = 1e6) -> None:
    """Refuse a noise covariance that the filter could not use accurately.

    Up to a condition number of about 1e6 the subtractive update below agrees with a square-root
    filter to ten digits or better (tests/test_numerics.py). The estimator stays far inside.
    """
    if noise.shape != (n, n):
        raise ValueError(f"the noise covariance must be {n} by {n}")
    if not np.all(np.isfinite(noise)):
        raise ValueError("the noise covariance must be finite")
    if not np.allclose(noise, noise.T, rtol=0.0, atol=1e-10 * np.abs(noise).max()):
        raise ValueError("the noise covariance must be symmetric")
    values = np.linalg.eigvalsh(noise)
    if values[0] <= 0 or values[-1] > condition * values[0]:
        raise ValueError("the noise covariance is not positive definite or is nearly singular")


@dataclass
class State:
    """Gaussian belief about (mu, u)."""

    mean: np.ndarray
    cov: np.ndarray


class Filter:
    """Exact Gaussian filtering for a fixed set of anomalies, hyperparameters and noise."""

    def __init__(self, hyper: Hyper, cluster: np.ndarray, noise: np.ndarray) -> None:
        if noise.shape != (cluster.size, cluster.size):
            raise ValueError("the noise covariance does not match the number of anomalies")
        self.hyper = hyper
        self.noise = noise
        self.v = prior_covariance(hyper, cluster)
        n = cluster.size
        cov = np.zeros((n + 1, n + 1))
        cov[0, 0] = hyper.mu_sd**2
        cov[1:, 1:] = self.v
        self.state = State(np.zeros(n + 1), cov)
        self.loading = hyper.loading

    def next_year(self, years: int = 1) -> None:
        """Move the state forward by whole years, in one step of any length."""
        if years < 0:
            raise ValueError("the filter cannot move back in time")
        if years == 0 or self.hyper.gamma == 0.0:
            return
        phi, fresh = self.hyper.transition(years)
        mean, cov = self.state.mean, self.state.cov
        mean[1:] *= phi
        cov[0, 1:] *= phi
        cov[1:, 0] *= phi
        cov[1:, 1:] *= phi**2
        cov[1:, 1:] += fresh * self.v

    def predict(self, present: np.ndarray, stage: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Mean and covariance of the expected returns h * theta of the listed anomalies."""
        h = self.loading[stage]
        mean = h * (self.state.mean[0] + self.state.mean[1 + present])
        cross = self._cross(present, h)
        return mean, h[:, None] * (cross[0] + cross[1 + present])

    def _cross(self, present: np.ndarray, h: np.ndarray) -> np.ndarray:
        cov = self.state.cov
        return (cov[:, [0]] + cov[:, 1 + present]) * h

    def update(self, block: Block) -> float:
        """Condition on a block and return the log density of its average."""
        if self.hyper.shock > 0.0:
            raise ValueError("months of one year share a shock: condition on the yearly average")
        own = self.noise[np.ix_(block.present, block.present)] / block.precision
        return self.condition(block.present, block.stage, block.mean, own)

    def condition(
        self, present: np.ndarray, stage: np.ndarray, value: np.ndarray, noise: np.ndarray
    ) -> float:
        """Condition on averages with noise covariance ``noise`` and return their log density."""
        if present.size == 0:
            return 0.0
        h = self.loading[stage]
        cross = self._cross(present, h)
        s = h[:, None] * (cross[0] + cross[1 + present]) + noise
        chol, _ = cho_factor(s, lower=True, overwrite_a=True, check_finite=False)
        gain = solve_triangular(chol, cross.T, lower=True, overwrite_b=True, check_finite=False)
        error = value - h * (self.state.mean[0] + self.state.mean[1 + present])
        z = solve_triangular(chol, error, lower=True, check_finite=False)
        self.state.mean = self.state.mean + gain.T @ z
        self.state.cov = self.state.cov - gain.T @ gain
        return float(-0.5 * (z @ z + present.size * LOG_2PI) - np.log(np.diag(chol)).sum())


def run(filt: Filter, data: list[Block], year: int | None = None) -> float:
    """Filter blocks in order. ``year`` is the year the state refers to, if it has one already."""
    total = 0.0
    for block in data:
        if year is not None and block.year != year:
            filt.next_year(block.year - year)
        year = block.year
        total += filt.update(block)
    return total


def log_likelihood(hyper: Hyper, panel: Panel, noise: np.ndarray) -> float:
    """Log density of every monthly return, for a given noise covariance and given weights.

    With both estimated from the same returns the value is a plug-in criterion and not a
    likelihood (docs/theory.md, Section 1.2).
    """
    check_noise(noise, panel.n)
    data = blocks(panel, scatter=True)
    total = run(Filter(hyper, panel.cluster, noise), data)
    return total + within_block_constant(data, noise)


def within_block_constant(data: list[Block], noise: np.ndarray) -> float:
    """The part of the log density that depends on the noise covariance only."""
    total = 0.0
    for block in data:
        p, n = block.present.size, block.months
        if p == 0:
            continue
        if block.scatter is None:
            raise ValueError("the block was built without the deviations from its average")
        chol = np.linalg.cholesky(noise[np.ix_(block.present, block.present)])
        z = solve_triangular(chol, block.scatter.T, lower=True)
        total -= 0.5 * (
            (n - 1) * (p * LOG_2PI + 2.0 * np.log(np.diag(chol)).sum())
            + p * (np.log(block.precision) - np.log(block.weight).sum())
            + np.sum(z * z * block.weight)
        )
    return float(total)
