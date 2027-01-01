"""Slow, independent versions of the main computations, used only to check the fast ones."""

from __future__ import annotations

import numpy as np
from scipy.linalg import qr, solve_triangular

from anomdrift.model import LOG_2PI, Hyper, prior_covariance
from anomdrift.panel import Panel


def dense_covariance(hyper: Hyper, panel: Panel, noise: np.ndarray) -> np.ndarray:
    """Covariance of the whole stacked panel, month by month, written out from the model."""
    months, n = panel.y.shape
    h = hyper.loading[panel.stage()].ravel()
    if hyper.walk:
        first = panel.year[(~np.isnan(panel.y)).any(axis=1)][0]
        since = np.minimum.outer(panel.year, panel.year) - first
        time = 1.0 + 2.0 * hyper.gamma * since
    else:
        time = np.exp(-hyper.gamma * np.abs(np.subtract.outer(panel.year, panel.year)))
    signal = np.kron(time, prior_covariance(hyper, panel.cluster))
    signal += hyper.mu_sd**2
    same_year = np.equal.outer(panel.year, panel.year).astype(float)
    shock = np.kron(same_year, hyper.shock_covariance(noise))
    return np.outer(h, h) * signal + shock + np.kron(np.diag(1.0 / panel.weight), noise)


def dense_log_likelihood(hyper: Hyper, panel: Panel, noise: np.ndarray) -> float:
    flat = panel.y.ravel()
    seen = ~np.isnan(flat)
    chol = np.linalg.cholesky(dense_covariance(hyper, panel, noise)[np.ix_(seen, seen)])
    z = solve_triangular(chol, flat[seen], lower=True)
    return float(-0.5 * (z @ z + z.size * LOG_2PI) - np.log(np.diag(chol)).sum())


class SquareRootFilter:
    """Monthly filter that carries a triangular root of the state covariance.

    Each step is one orthogonal triangularisation, so the covariance it stands for cannot lose
    symmetry or definiteness to rounding (Kailath, Sayed and Hassibi, 2000, Chapter 12).
    """

    def __init__(self, hyper: Hyper, cluster: np.ndarray, noise: np.ndarray) -> None:
        self.hyper, self.noise, self.n = hyper, noise, cluster.size
        values, vectors = np.linalg.eigh(prior_covariance(hyper, cluster))
        self.root_v = vectors * np.sqrt(np.maximum(values, 0.0))
        self.root = np.zeros((self.n + 1, self.n + 1))
        self.root[0, 0] = hyper.mu_sd
        self.root[1:, 1:] = self.root_v
        self.mean = np.zeros(self.n + 1)

    @property
    def cov(self) -> np.ndarray:
        return self.root @ self.root.T

    def next_year(self) -> None:
        phi = self.hyper.phi
        move = np.concatenate([[1.0], np.full(self.n, phi)])
        shock = np.zeros((self.n + 1, self.n))
        shock[1:] = np.sqrt(-np.expm1(-2.0 * self.hyper.gamma)) * self.root_v
        self.mean = move * self.mean
        self.root = _lower(np.hstack([move[:, None] * self.root, shock]))

    def update(self, y: np.ndarray, stage: np.ndarray, weight: float) -> float:
        index = np.flatnonzero(~np.isnan(y))
        m = index.size
        if m == 0:
            return 0.0
        h = np.zeros((m, self.n + 1))
        h[:, 0] = h[np.arange(m), 1 + index] = self.hyper.loading[stage[index]]
        root_noise = np.linalg.cholesky(self.noise[np.ix_(index, index)] / weight)
        top = np.hstack([root_noise, h @ self.root])
        bottom = np.hstack([np.zeros((self.n + 1, m)), self.root])
        array = _lower(np.vstack([top, bottom]))
        s, gain = array[:m, :m], array[m:, :m]
        z = solve_triangular(s, y[index] - h @ self.mean, lower=True)
        self.mean = self.mean + gain @ z
        self.root = array[m:, m:]
        return float(-0.5 * (z @ z + m * LOG_2PI) - np.log(np.abs(np.diag(s))).sum())


def _lower(matrix: np.ndarray) -> np.ndarray:
    """Lower-triangular L with L L' = matrix matrix' and a non-negative diagonal."""
    r = qr(matrix.T, mode="economic")[1]
    sign = np.where(np.diag(r) < 0, -1.0, 1.0)
    return (sign[:, None] * r).T


def square_root_run(
    hyper: Hyper, panel: Panel, noise: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    """Log likelihood, final state mean and final state covariance."""
    filt = SquareRootFilter(hyper, panel.cluster, noise)
    stage, total = panel.stage(), 0.0
    for t in range(len(panel.year)):
        if t and panel.year[t] != panel.year[t - 1]:
            filt.next_year()
        total += filt.update(panel.y[t], stage[t], float(panel.weight[t]))
    return total, filt.mean, filt.cov
