"""A certified upper bound for the worst case of Proposition 15 of docs/theory.md.

    python scripts/certified_bound.py --workers 4

free_game in adaptive_size.py solves the recursion approximately. This program bounds it from
above, with every source of numerical error on the safe side.

State. Each W_k is nondecreasing, so on a grid u_0 < ... < u_N it lies below the step function
that takes on (u_{i-1}, u_i] a bound for W_k(u_i). The last node is the rejection limit, above
which the value is one.

Expectation. With x = r Z = tan(a) the next ratio is R sin(a + atan(u)), R = sqrt(1 + u^2). It
exceeds a threshold on one interval of x, or outside of one, so the expectation of a step function
is a finite sum of normal probabilities. There is no quadrature.

Supremum over r. As a function of s = log r the expectation g of a function with values in an
interval of length d satisfies |g''| <= d E|Z^4 - 4 Z^2 + 1| / 2. Between two neighbours of a grid
with step h the supremum therefore exceeds the larger of the two values by at most h^2 / 8 times
that. Below and above the grid each probability is replaced by its supremum over r.

Rounding. Thresholds are moved outwards by a relative 1e-13 and every value is raised by 1e-9 per
step. Sums have a few thousand terms of total weight at most one and the normal distribution
function of scipy is accurate to about 1e-15, so rounding stays far below that allowance. This is
an error analysis and not interval arithmetic.

The bound holds on any grid and gets smaller on finer ones. The output is
results/certified_bound.json.
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import numpy as np  # noqa: E402
from adaptive_size import free_game  # noqa: E402
from scipy.special import ndtr  # noqa: E402
from scipy.stats import t as student  # noqa: E402
from size_report import rate  # noqa: E402

from anomdrift.inference import group_inference  # noqa: E402

YEARS, LEVEL = 11, 0.025
# Smallest critical value in steps of 0.01 whose certified worst case is at most the level.
ROBUST = 3.21
OUTWARD, ALLOWANCE = 1e-13, 1e-9
LOG_LOW, LOG_HIGH = np.log(2e-3), np.log(2e3)


def rejects_from(critical: float, years: int) -> float:
    return critical * np.sqrt(years / (years - 1 + critical**2))


def curvature() -> float:
    """E|Z^4 - 4 Z^2 + 1|, rounded up. The polynomial changes sign where Z^2 = 2 -+ sqrt(3)."""
    density = lambda z: np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)  # noqa: E731
    # The antiderivative of (z^4 - 4 z^2 + 1) times the density is (z - z^3) times the density.
    at = np.sqrt(2.0 + np.array([-1.0, 1.0]) * np.sqrt(3.0))
    low, high = (at - at**3) * density(at)
    return float(4.0 * (low - high) + 1e-9)


def _tangent(angle: np.ndarray) -> np.ndarray:
    """Tangent on (-pi/2, pi/2), infinite at the ends and beyond them."""
    inner = np.abs(angle) < 0.5 * np.pi - 1e-15
    return np.where(inner, np.tan(np.where(inner, angle, 0.0)), np.copysign(np.inf, angle))


def crossing(u: float, v: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where (u + x) / sqrt(1 + x^2) > v: between two ends, or outside them if ``outside``."""
    size, turn = np.hypot(1.0, u), np.arctan(u)
    ratio = v / size - OUTWARD * (1.0 + np.abs(v))
    angle = np.arcsin(np.clip(ratio, -1.0, 1.0))
    low, high = np.full(v.size, -np.inf), np.full(v.size, np.inf)
    inner = v > -1.0
    low[inner] = _tangent(angle[inner] - turn)
    above = v >= 1.0
    high[above] = _tangent(np.pi - angle[above] - turn)
    never = (ratio >= 1.0) | (above & (u <= 0.0))
    low[never], high[never] = np.inf, np.inf
    # A threshold of -1 or less is always exceeded for u >= 0. For u < 0 it fails on an interval.
    outside = (v <= -1.0) & (u < 0.0) & (ratio > -1.0)
    low[outside] = _tangent(-np.pi - angle[outside] - turn)
    high[outside] = _tangent(angle[outside] - turn)
    return low, high, outside


def node_bound(u: float, grid: np.ndarray, steps: np.ndarray, base: float, scales: np.ndarray):
    """Upper bound of sup over r of the expectation, for a step function with jumps ``steps``."""
    reach = np.hypot(1.0, u) if u > 0 else 1.0
    used = np.flatnonzero((grid <= reach * (1.0 + 1e-12)) & (steps > 0.0))
    if used.size == 0:
        return base
    v, jump = grid[used], steps[used]
    low, high, outside = crossing(u, v)

    def chance(r: float) -> np.ndarray:
        inside = ndtr(high / r) - ndtr(low / r)
        return np.where(outside, 1.0 - inside, inside)

    values = np.array([chance(r) @ jump for r in scales])
    step = np.log(scales[1] / scales[0])
    best = values.max() + step**2 / 8.0 * 0.5 * curvature() * jump.sum()
    # r below the grid, r = 0 included. Thresholds under u are granted, the others need x > low.
    near = np.where(outside, chance(scales[0]), ndtr(-np.maximum(low, 0.0) / scales[0]))
    near = np.where(v < u, 1.0, near)
    # r above the grid. An interval around zero loses mass as r grows, one beside zero holds half
    # of it at most, and never more than reaching from zero to its far end does.
    far = np.where(
        low < 0.0, ndtr(high / scales[-1]) - ndtr(low / scales[-1]), ndtr(high / scales[-1]) - 0.5
    )
    far = np.where(outside, 1.0, far)
    return base + max(best, float(near @ jump), float(far @ jump))


def _part(nodes, grid, steps, base, scales):
    return [node_bound(u, grid, steps, base, scales) for u in nodes]


def make_grid(limit: float, years: int, cells: int) -> np.ndarray:
    """Nodes from -sqrt(years) to the limit, denser where the value is not small."""
    edge = -np.sqrt(years)
    fine = np.linspace(edge, limit, 20_001)
    density = 0.15 + np.exp(1.1 * np.minimum(fine - limit, 0.0))
    mass = np.append(0.0, np.cumsum(0.5 * (density[1:] + density[:-1]) * np.diff(fine)))
    grid = np.interp(np.linspace(0.0, mass[-1], cells + 1), mass, fine)
    grid = np.unique(np.concatenate([grid, [-1.0, 1.0]]))
    grid[-1] = limit
    return grid


def certified(
    critical: float, years: int = YEARS, cells: int = 400, step: float = 0.05, pool=None
) -> float:
    """Upper bound for the probability that the t statistic exceeds ``critical``."""
    if years < 2 or critical <= 0.0:
        raise ValueError("the bound needs two years or more and a positive critical value")
    # A lower limit makes rejection easier, so rounding it down is safe.
    limit = rejects_from(critical, years) * (1.0 - OUTWARD)
    if limit <= 1.0:
        return 1.0
    grid = make_grid(limit, years, cells)
    count = int(np.ceil((LOG_HIGH - LOG_LOW) / step)) + 1
    scales = np.exp(np.linspace(LOG_LOW, LOG_HIGH, count))
    value = np.zeros(grid.size)  # bound for W_k at the nodes, with the value one above the last
    for _ in range(years - 1):
        steps = np.append(np.diff(value), 1.0 - value[-1])
        work = partial(_part, grid=grid, steps=steps, base=float(value[0]), scales=scales)
        # Chunks interleave cheap nodes on the left with expensive ones on the right.
        chunks = [grid[k::16] for k in range(16)]
        new = np.empty(grid.size)
        for k, found in enumerate((pool.map if pool else map)(work, chunks)):
            new[k::16] = found
        new = np.maximum(new, value) + ALLOWANCE
        value = np.minimum(np.maximum.accumulate(new), 1.0)
    at = {side: value[np.searchsorted(grid, side)] for side in (-1.0, 1.0)}
    return float(0.5 * (at[-1.0] + at[1.0]))


def attained(critical: float, years: int = YEARS, draws: int = 4_000_000) -> list[float]:
    """Simulated rate of the best strategy of free_game with its 95 percent interval.

    Any strategy gives a lower bound for the supremum, so this closes the bracket from below up to
    simulation error.
    """
    _, grid, policy = free_game(critical, years)
    rng, hits = np.random.default_rng(20270103), 0
    for _ in range(draws // 1_000_000):
        total = rng.standard_normal(1_000_000)
        square = total**2
        for choice in policy[::-1]:
            root = np.sqrt(square)
            x = np.interp(total / root, grid, choice) * root * rng.standard_normal(total.size)
            total, square = total + x, square + x**2
        hits += int(np.sum(total / np.sqrt(square) > rejects_from(critical, years)))
    return rate(hits, draws)


def kept(a: np.ndarray, b: np.ndarray, critical: float) -> list[list[float]]:
    """Slopes at which the t statistic of a - slope * b lies within the critical value."""
    level = 1.0 - 2.0 * float(student.sf(critical, a.size - 1))
    found = group_inference(a, b, np.arange(a.size), level)
    return [list(pair) for pair in found.confidence.intervals]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--cells", type=int, default=6400)
    parser.add_argument("--step", type=float, default=0.03)
    args = parser.parse_args()
    parts = json.loads(Path("results/revision_parts.json").read_text())["holdout"]["months"]
    january = json.loads(Path("results/january_terms.json").read_text())
    terms = {
        "registered": [np.array(parts[k]).reshape(YEARS, 12).mean(axis=1) for k in "ab"],
        "january": [np.array(january[k]) for k in "ab"],
    }
    values = {"nominal": float(student.isf(LEVEL, YEARS - 1)), "robust": ROBUST}
    for name, (a, _) in terms.items():
        values[name] = float(a.mean() / a.std(ddof=1) * np.sqrt(YEARS))
    out: dict = {"cells": args.cells, "step": args.step, "allowance": ALLOWANCE, "bounds": {}}
    with ProcessPoolExecutor(args.workers) as pool:
        for name, c in values.items():
            found = {"statistic": c, "attained": attained(c)}
            found["coarse"] = certified(c, cells=args.cells // 4, step=args.step, pool=pool)
            found["bound"] = certified(c, cells=args.cells, step=args.step, pool=pool)
            out["bounds"][name] = found
            print(name, found, flush=True)
    if out["bounds"]["robust"]["bound"] > LEVEL:
        raise SystemExit("the robust critical value does not have its level")
    out["sets"] = {k: kept(a, b, ROBUST) for k, (a, b) in terms.items()}
    Path("results/certified_bound.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["sets"]))


if __name__ == "__main__":
    main()
