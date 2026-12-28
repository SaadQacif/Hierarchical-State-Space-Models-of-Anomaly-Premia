"""Empirical Bayes: hyperparameters that maximise the marginal density of the past.

One market-wide path carries almost no information about its own variance (docs/theory.md,
Section 6), so v_common is tied to v_cluster: the market-wide deviation is treated as one more
draw from the distribution of cluster deviations.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import OptimizeResult, minimize

from anomdrift.model import Filter, Hyper, check_noise, run
from anomdrift.panel import Panel, blocks

VARIANCE_UNIT, GAMMA_UNIT = 0.005, 0.1
VARIANCE_MAX, GAMMA_MAX = 0.25, 3.0
# The criterion is of order 1e4, so a difference step near machine precision would drown the
# gradient in rounding error. Coordinates are scaled to order one. TOLERANCE is in log density.
STEP, TOLERANCE = 1e-4, 1e-3
# A search that starts at an optimum already found has nowhere to go, and its line search fails.
# Such a stop counts as converged if no feasible derivative exceeds SETTLED.
SETTLED = 0.05


@dataclass(frozen=True)
class Fit:
    """A maximum of the criterion, with what is needed to judge it.

    ``log_likelihood`` leaves out the constant that depends only on the noise covariance.
    ``slope`` is the largest derivative that a feasible move could still follow, per unit of the
    scaled coordinates. ``start_spread`` is the difference between the best and the worst optimum
    over the starting points. ``at_bound`` names the coordinates that sit on a bound.
    """

    hyper: Hyper
    log_likelihood: float
    converged: bool
    evaluations: int
    slope: float
    start_spread: float
    at_bound: tuple[str, ...]


@dataclass(frozen=True)
class NestedFit:
    static: Fit
    drifting: Fit

    @property
    def likelihood_ratio(self) -> float:
        # The models are nested; only rounding could make the difference negative.
        return max(0.0, 2.0 * (self.drifting.log_likelihood - self.static.log_likelihood))


class _Problem:
    """The criterion in scaled coordinates (v_cluster, v_own[, s, p][, gamma])."""

    def __init__(self, panel: Panel, noise: np.ndarray, haircut: bool) -> None:
        check_noise(noise, panel.n)
        self.cluster, self.noise, self.haircut = panel.cluster, noise, haircut
        self.data = blocks(panel)
        self.evaluations = 0
        self.names = ("v_cluster", "v_own", *(("haircut_sample", "haircut_published") * haircut))
        self.bounds = [(0.0, VARIANCE_MAX / VARIANCE_UNIT)] * 2 + [(-1.0, 1.0)] * (2 * haircut)
        self.first = np.array([1.0, 1.0] + [0.2, 0.4] * haircut)

    def hyper(self, x: np.ndarray, gamma: float) -> Hyper:
        s, p = (x[2], x[3]) if self.haircut else (0.0, 0.0)
        v_cluster, v_own = x[:2] * VARIANCE_UNIT
        return Hyper(v_cluster, v_cluster, v_own, gamma, s, p)

    def value(self, x: np.ndarray, gamma: float) -> float:
        self.evaluations += 1
        return run(Filter(self.hyper(x, gamma), self.cluster, self.noise), self.data)

    def solve(self, start: np.ndarray, gamma: float | None):
        """Maximise from ``start``; the last coordinate is gamma when ``gamma`` is None."""

        def loss(x: np.ndarray) -> float:
            if gamma is None:
                return -self.value(x[:-1], x[-1] * GAMMA_UNIT)
            return -self.value(x, gamma)

        bounds = self.bounds + ([(0.0, GAMMA_MAX / GAMMA_UNIT)] if gamma is None else [])
        size = max(abs(loss(start)), 1.0)
        options = {"maxiter": 100, "eps": STEP, "ftol": TOLERANCE / size, "gtol": 1e-3}
        return minimize(loss, start, method="L-BFGS-B", bounds=bounds, options=options), bounds

    def fit(self, solutions: list, drift: bool) -> Fit:
        best, bounds = min(solutions, key=lambda pair: pair[0].fun)
        low, high = np.array(bounds).T
        gradient = np.asarray(best.jac, dtype=float)
        blocked = ((best.x <= low) & (gradient > 0)) | ((best.x >= high) & (gradient < 0))
        names = self.names + (("gamma",) if drift else ())
        on_bound = (best.x <= low) | (best.x >= high)
        slope = float(np.max(np.abs(np.where(blocked, 0.0, gradient))))
        converged = bool(best.success) or (best.nit == 0 and slope < SETTLED)
        x, gamma = (best.x[:-1], best.x[-1] * GAMMA_UNIT) if drift else (best.x, 0.0)
        return Fit(
            self.hyper(x, gamma),
            float(-best.fun),
            converged,
            self.evaluations,
            slope,
            float(max(s.fun for s, _ in solutions) - best.fun),
            tuple(name for name, flag in zip(names, on_bound, strict=True) if flag),
        )


def fit_static(panel: Panel, noise: np.ndarray, haircut: bool = True) -> Fit:
    problem = _Problem(panel, noise, haircut)
    return problem.fit([problem.solve(problem.first, 0.0)], drift=False)


def fit_nested(
    panel: Panel,
    noise: np.ndarray,
    haircut: bool = True,
    starts: tuple[float, ...] = (0.03, 0.3),
) -> NestedFit:
    """Fit the static and the drifting model so that neither gains from a better search.

    The drifting search starts at the static optimum with several drift rates. If none of them
    ends above the static optimum, it starts there with a rate of zero, so it cannot end below.
    The static search is repeated from the remaining coordinates of the drifting optimum, because
    a static optimum that was missed would inflate the likelihood ratio.
    """
    problem = _Problem(panel, noise, haircut)

    def lowest(solutions: list) -> OptimizeResult:
        return min(solutions, key=lambda pair: pair[0].fun)[0]

    static = [problem.solve(problem.first, 0.0)]
    seed = static[0][0].x
    moving = [problem.solve(np.append(seed, g / GAMMA_UNIT), None) for g in starts]
    static.append(problem.solve(lowest(moving).x[:-1], 0.0))
    if lowest(moving).fun > lowest(static).fun:
        moving.append(problem.solve(np.append(lowest(static).x, 0.0), None))
    return NestedFit(problem.fit(static, drift=False), problem.fit(moving, drift=True))


def drift_profile(
    panel: Panel, noise: np.ndarray, rates: np.ndarray, haircut: bool = True
) -> np.ndarray:
    """Criterion maximised over the other coordinates at each drift rate.

    Neighbouring rates start from each other's solution, first upwards and then downwards, and
    the better value is kept.
    """
    problem = _Problem(panel, noise, haircut)
    order = np.argsort(rates)
    best = np.full(len(rates), -np.inf)
    for sweep in (order, order[::-1]):
        x = problem.first
        for i in sweep:
            solution = problem.solve(x, float(rates[i]))[0]
            x = solution.x
            best[i] = max(best[i], -solution.fun)
    return best
