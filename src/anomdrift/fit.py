"""Empirical Bayes: hyperparameters that maximise the marginal density of the past.

One market-wide path carries almost no information about its own variance (docs/theory.md,
Section 6), so v_common is tied to v_cluster: the market-wide deviation is treated as one more
draw from the distribution of cluster deviations.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import OptimizeResult, minimize

from anomdrift.criterion import StaticCriterion, compress, value_and_gradient
from anomdrift.model import Hyper, check_noise
from anomdrift.panel import Panel

# Coordinates are divided by numbers close to their standard errors on the real dates
# (docs/theory.md, Section 6), which makes the criterion nearly round for the optimiser.
VARIANCE_UNIT, GAMMA_UNIT, HAIRCUT_UNIT = 0.001, 0.01, 0.05
VARIANCE_MAX, GAMMA_MAX = 0.25, 3.0
SHOCK_UNIT, SHOCK_MAX = 0.1, 20.0
TOLERANCE = 1e-5  # in log density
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


@dataclass(frozen=True)
class Variant:
    """Which model is fitted. The default is the model of the study, the others are ablations.

    ``common`` says how the market-wide variance is set: ``tied`` to the category variance,
    ``zero``, ``free``, or ``alone``, which is free with no category term. ``shock`` adds the
    yearly shocks.
    """

    haircut: bool = True
    common: str = "tied"
    walk: bool = False
    shock: bool = True

    def __post_init__(self) -> None:
        if self.common not in ("tied", "zero", "free", "alone"):
            raise ValueError(f"unknown treatment of the market-wide variance {self.common!r}")

    @property
    def names(self) -> tuple[str, ...]:
        first = {"free": ("v_common", "v_cluster"), "alone": ("v_common",)}
        cuts = ("haircut_sample", "haircut_published") if self.haircut else ()
        shocks = ("shock",) if self.shock else ()
        return (*first.get(self.common, ("v_cluster",)), "v_own", *cuts, *shocks)

    def hyper(self, values: dict[str, float], gamma: float) -> Hyper:
        full = {"v_common": 0.0, "v_cluster": 0.0} | values
        if self.common == "tied":
            full["v_common"] = full["v_cluster"]
        return Hyper(**full, gamma=gamma, walk=self.walk)


STUDY = Variant()


class _Problem:
    """The criterion in scaled coordinates, variances first, then haircuts, then gamma."""

    def __init__(self, panel: Panel, noise: np.ndarray, variant: Variant) -> None:
        check_noise(noise, panel.n)
        # The order of the anomalies does not matter to the criterion. By first month, the ones
        # present in a year mostly adjoin, which saves copies.
        order = np.argsort(np.argmax(~np.isnan(panel.y), axis=0), kind="stable")
        sorted_panel = panel.columns(order)
        self.cluster, self.variant, self.names = sorted_panel.cluster, variant, variant.names
        self.years = compress(sorted_panel, noise[np.ix_(order, order)])
        self.static = StaticCriterion(self.years, self.cluster)
        self.evaluations = 0
        cut = np.array([name.startswith("haircut") for name in self.names])
        ratio = np.array([name == "shock" for name in self.names])
        self.unit = np.where(cut, HAIRCUT_UNIT, np.where(ratio, SHOCK_UNIT, VARIANCE_UNIT))
        low = np.where(cut, -1.0, 0.0)
        high = np.where(cut, 1.0, np.where(ratio, SHOCK_MAX, VARIANCE_MAX))
        self.bounds = list(zip(low / self.unit, high / self.unit, strict=True))
        start = {"haircut_sample": 0.2, "haircut_published": 0.4, "shock": 0.3}
        self.first = np.array([start.get(name, 0.005) for name in self.names]) / self.unit

    def hyper(self, x: np.ndarray, gamma: float) -> Hyper:
        return self.variant.hyper(dict(zip(self.names, x * self.unit, strict=True)), gamma)

    def point(self, hyper: Hyper) -> np.ndarray:
        return np.array([getattr(hyper, name) for name in self.names]) / self.unit

    def evaluate(self, x: np.ndarray, gamma: float) -> tuple[float, np.ndarray]:
        """Value and gradient, with the derivative in gamma last."""
        hyper = self.hyper(x, gamma)
        if gamma == 0.0:
            value, slope = self.static.value_and_gradient(hyper)
        else:
            value, slope = value_and_gradient(hyper, self.years, self.cluster)
        if self.variant.common == "tied":
            slope["v_cluster"] += slope["v_common"]
        head = np.array([slope[name] for name in self.names]) * self.unit
        return value, np.append(head, slope.get("gamma", np.nan) * GAMMA_UNIT)

    def solve(self, start: np.ndarray, gamma: float | None):
        """Maximise from ``start``; the last coordinate is gamma when ``gamma`` is None."""

        def loss(x: np.ndarray) -> tuple[float, np.ndarray]:
            self.evaluations += 1
            if gamma is not None:
                value, slope = self.evaluate(x, gamma)
                return -value, -slope[:-1]
            rate = x[-1] * GAMMA_UNIT
            value, slope = self.evaluate(x[:-1], rate)
            if rate == 0.0:  # the static form does not know the derivative in gamma
                part = value_and_gradient(self.hyper(x[:-1], 0.0), self.years, self.cluster)[1]
                if self.variant.common == "tied":
                    part["v_cluster"] += part["v_common"]
                head = np.array([part[name] for name in self.names]) * self.unit
                slope = np.append(head, part["gamma"] * GAMMA_UNIT)
            return -value, -slope

        bounds = self.bounds + ([(0.0, GAMMA_MAX / GAMMA_UNIT)] if gamma is None else [])
        size = max(abs(loss(start)[0]), 1.0)
        options = {"maxiter": 200, "ftol": TOLERANCE / size, "gtol": 1e-4}
        found = minimize(loss, start, jac=True, method="L-BFGS-B", bounds=bounds, options=options)
        return found, bounds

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


def fit_static(panel: Panel, noise: np.ndarray, variant: Variant = STUDY) -> Fit:
    problem = _Problem(panel, noise, variant)
    return problem.fit([problem.solve(problem.first, 0.0)], drift=False)


def fit_nested(
    panel: Panel,
    noise: np.ndarray,
    variant: Variant = STUDY,
    starts: tuple[float, ...] = (0.03, 0.3),
    previous: NestedFit | None = None,
) -> NestedFit:
    """Fit the static and the drifting model so that neither gains from a better search.

    The drifting search starts at the static optimum with several drift rates. If none of them
    ends above the static optimum, it starts there with a rate of zero, so it cannot end below.
    The static search is repeated from the remaining coordinates of the drifting optimum, because
    a static optimum that was missed would inflate the likelihood ratio. With ``previous``, a fit
    to slightly less data, both searches start from its optima and ``starts`` is not used.
    """
    problem = _Problem(panel, noise, variant)

    def lowest(solutions: list) -> OptimizeResult:
        return min(solutions, key=lambda pair: pair[0].fun)[0]

    if previous is None:
        static = [problem.solve(problem.first, 0.0)]
        seed = static[0][0].x
        moving = [problem.solve(np.append(seed, g / GAMMA_UNIT), None) for g in starts]
    else:
        static = [problem.solve(problem.point(previous.static.hyper), 0.0)]
        rate = max(previous.drifting.hyper.gamma, 0.5 * GAMMA_UNIT)
        seed = np.append(problem.point(previous.drifting.hyper), rate / GAMMA_UNIT)
        moving = [problem.solve(seed, None)]
    static.append(problem.solve(lowest(moving).x[:-1], 0.0))
    if lowest(moving).fun > lowest(static).fun:
        moving.append(problem.solve(np.append(lowest(static).x, 0.0), None))
    fixed, free = problem.fit(static, drift=False), problem.fit(moving, drift=True)
    if free.hyper.gamma == 0.0:
        # Both are then the same model, and must not differ by the tolerance of the search.
        free = replace(free, hyper=fixed.hyper, log_likelihood=fixed.log_likelihood)
    return NestedFit(fixed, free)


def drift_profile(
    panel: Panel, noise: np.ndarray, rates: np.ndarray, variant: Variant = STUDY
) -> np.ndarray:
    """Criterion maximised over the other coordinates at each drift rate.

    Neighbouring rates start from each other's solution, first upwards and then downwards, and
    the better value is kept.
    """
    problem = _Problem(panel, noise, variant)
    order = np.argsort(rates)
    best = np.full(len(rates), -np.inf)
    for sweep in (order, order[::-1]):
        x = problem.first
        for i in sweep:
            solution = problem.solve(x, float(rates[i]))[0]
            x = solution.x
            best[i] = max(best[i], -solution.fun)
    return best
