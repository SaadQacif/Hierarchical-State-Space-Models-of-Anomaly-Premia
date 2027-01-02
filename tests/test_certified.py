"""The certified bound of scripts/certified_bound.py for the recursion of Proposition 15."""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm, t

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from adaptive_size import free_game  # noqa: E402
from certified_bound import certified, crossing, curvature, node_bound, rejects_from  # noqa: E402


def test_crossings_are_the_set_where_the_ratio_exceeds_the_threshold():
    x = np.tan(np.random.default_rng(0).uniform(-np.pi / 2, np.pi / 2, 4000))
    v = np.append(np.linspace(-3.2, 2.6, 59), [-1.0, 0.0, 1.0])
    for u in (-3.0, -1.2, -1.0, -0.4, 0.0, 0.3, 1.0, 1.7, 2.4):
        low, high, outside = crossing(u, v)
        true = ((u + x) / np.sqrt(1.0 + x * x))[:, None] > v
        inside = (x[:, None] > low) & (x[:, None] < high)
        assert np.array_equal(np.where(outside, ~inside, inside), true)


def test_the_constant_of_the_curvature():
    ends = np.array([-9.0, -np.sqrt(2 + np.sqrt(3)), -np.sqrt(2 - np.sqrt(3))])
    ends = np.append(ends, -ends[::-1])
    pieces = [
        quad(lambda z: abs(z**4 - 4 * z**2 + 1) * norm.pdf(z), a, b)[0]
        for a, b in zip(ends[:-1], ends[1:], strict=True)
    ]
    assert 0.0 <= curvature() - sum(pieces) < 1e-8


def test_a_node_is_bounded_for_every_scale():
    """Against direct integration of a step function, at scales inside and outside the grid."""
    rng = np.random.default_rng(1)
    z = norm.ppf((np.arange(200_000) + 0.5) / 200_000)
    grid = np.sort(rng.uniform(-3.0, 2.4, 40))
    scales = np.exp(np.linspace(np.log(2e-3), np.log(2e3), 200))
    for u in (-2.5, -0.7, 0.0, 0.8, 2.1):
        steps = rng.exponential(size=40) / 60.0
        bound = node_bound(u, grid, steps, 0.05, scales)
        found = []
        for r in np.append(0.0, np.geomspace(1e-5, 1e5, 120)):
            at = (u + r * z) / np.sqrt(1.0 + (r * z) ** 2)
            found.append(
                0.05 + np.mean(np.append(0.0, np.cumsum(steps))[np.searchsorted(grid, at)])
            )
        assert max(found) < bound + 1e-5
        assert bound < max(found) + 0.02


def test_two_years_agree_with_the_one_dimensional_maximum():
    critical = 3.0
    limit = rejects_from(critical, 2)
    best = {}
    for u in (-1.0, 1.0):
        r, z = np.geomspace(0.02, 50.0, 400), norm.ppf((np.arange(100_000) + 0.5) / 100_000)
        best[u] = max(np.mean((u + s * z) / np.sqrt(1.0 + (s * z) ** 2) > limit) for s in r)
    bound = certified(critical, 2, cells=400, step=0.02)
    assert 0.0 <= bound - 0.5 * (best[1.0] + best[-1.0]) < 5e-4


@pytest.mark.parametrize("critical", [2.228, 3.552])
def test_finer_grids_lower_the_bound_and_never_cross_the_solution(critical):
    bounds = [
        certified(critical, cells=n, step=h) for n, h in ((100, 0.2), (200, 0.1), (400, 0.05))
    ]
    assert bounds == sorted(bounds, reverse=True)
    approximate, grid, policy = free_game(critical)
    rng = np.random.default_rng(2)
    total = rng.standard_normal(400_000)
    square = total**2
    for choice in policy[::-1]:
        x = np.interp(total / np.sqrt(square), grid, choice) * np.sqrt(square)
        x = x * rng.standard_normal(total.size)
        total, square = total + x, square + x**2
    attained = np.mean(total / np.sqrt(square) > rejects_from(critical, 11))
    assert attained < bounds[-1] and approximate < bounds[-1]
    assert bounds[-1] < 1.25 * approximate


def test_the_bound_is_above_the_nominal_level_and_refuses_bad_input():
    for years in (3, 6):
        assert certified(t.ppf(0.975, years - 1), years, cells=100, step=0.2) > 0.025
    for arguments in ((3.0, 1), (0.0, 11), (-2.0, 11)):
        with pytest.raises(ValueError, match="two years"):
            certified(*arguments)
