"""Empirical Bayes: hyperparameters that maximise the marginal likelihood of the past.

One market-wide path cannot identify its own variance, so v_common is tied to v_cluster: the
market-wide deviation is treated as one more draw from the distribution of cluster deviations.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from anomdrift.model import Filter, Hyper, run
from anomdrift.panel import Panel, blocks

VARIANCE_UNIT, GAMMA_UNIT = 0.005, 0.1
VARIANCE_MAX, GAMMA_MAX = 0.25, 3.0
# The log likelihood is of order 1e4, so a difference step near machine precision would drown the
# gradient in rounding error. Coordinates are scaled to order one. TOLERANCE is in log likelihood.
STEP, TOLERANCE = 1e-4, 1e-3


@dataclass(frozen=True)
class Fit:
    hyper: Hyper
    log_likelihood: float
    """Up to the constant that depends only on the noise covariance."""
    converged: bool
    evaluations: int


def _hyper(x: np.ndarray, haircut: bool, drift: bool) -> Hyper:
    v_cluster, v_own = x[:2] * VARIANCE_UNIT
    s, p = (x[2], x[3]) if haircut else (0.0, 0.0)
    return Hyper(v_cluster, v_cluster, v_own, x[-1] * GAMMA_UNIT if drift else 0.0, s, p)


def fit(
    panel: Panel,
    noise: np.ndarray,
    drift: bool,
    haircut: bool = True,
    starts: tuple[float, ...] = (0.03, 0.3),
) -> Fit:
    """Maximum marginal likelihood, by bounded quasi-Newton from fixed starting points;
    ``starts`` lists those of gamma.

    A drifting fit is never allowed to be worse than the static one: the static optimum is one
    of its starting points, and it is returned when no drift improves on it.
    """
    data = blocks(panel)

    def loss(x: np.ndarray, moving: bool) -> float:
        filt = Filter(_hyper(x, haircut, moving), panel.cluster, noise)
        return -run(filt, data)

    bounds = [(0.0, VARIANCE_MAX / VARIANCE_UNIT)] * 2 + [(-1.0, 1.0)] * (2 * haircut)
    first = np.array([1.0, 1.0] + [0.2, 0.4] * haircut)
    options = {"maxiter": 100, "eps": STEP}

    def solve(x0: np.ndarray, moving: bool, box: list[tuple[float, float]]):
        size = max(abs(loss(x0, moving)), 1.0)
        return minimize(
            loss,
            x0,
            args=(moving,),
            method="L-BFGS-B",
            bounds=box,
            options=options | {"ftol": TOLERANCE / size, "gtol": 1e-3},
        )

    static = solve(first, False, bounds)
    if not drift:
        return Fit(_hyper(static.x, haircut, False), -static.fun, bool(static.success), static.nfev)
    best_x, best_f, converged = np.append(static.x, 0.0), static.fun, bool(static.success)
    evaluations = static.nfev
    for gamma in starts:
        box = [*bounds, (0.0, GAMMA_MAX / GAMMA_UNIT)]
        moving = solve(np.append(static.x, gamma / GAMMA_UNIT), True, box)
        evaluations += moving.nfev
        if moving.fun < best_f:
            best_x, best_f, converged = moving.x, moving.fun, bool(moving.success)
    return Fit(_hyper(best_x, haircut, True), -best_f, converged, evaluations)
