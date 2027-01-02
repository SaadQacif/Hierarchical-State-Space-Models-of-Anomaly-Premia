"""Propositions 5 and 12 to 15 of docs/theory.md, on forecasts that react to their errors."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import binom, t

from anomdrift.theory import YEAR_NOISE, drift_information

spec = importlib.util.spec_from_file_location(
    "sign_test", Path(__file__).parents[1] / "scripts/sign_test.py"
)
sign_test = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sign_test)
sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from adaptive_size import free_game, rejects_from, t_statistic, worst_case  # noqa: E402


def reacting_terms(rng, runs, n, rule):
    """Terms with a symmetric law whose scale is set by the terms before them."""
    x, scale = np.zeros((runs, n)), np.ones(runs)
    for s in range(n):
        x[:, s] = scale * rng.standard_normal(runs)
        scale = rule(x[:, : s + 1])
    return x


RULES = {
    "fixed": lambda x: np.ones(len(x)),
    "smaller when ahead": lambda x: np.where(x.sum(1) > 1.5 * np.sqrt((x**2).sum(1)), 0.1, 1.0),
    "larger when behind": lambda x: np.where(x.sum(1) < 0, 3.0, 1.0),
    "follows the last term": lambda x: np.exp(-np.clip(x[:, -1], -3, 3)),
}


@pytest.mark.parametrize("rule", RULES)
def test_sign_test_is_exact_for_forecasts_that_react(rule):
    x = reacting_terms(np.random.default_rng(1), 60_000, 11, RULES[rule])
    for need in (8, 9, 10):
        rate = np.mean((x > 0).sum(axis=1) >= need)
        exact = binom.sf(need - 1, 11, 0.5)
        assert rate == pytest.approx(exact, abs=4 * np.sqrt(exact / 60_000))
    assert sign_test.sign_p(np.array([1.0] * 9 + [-1.0] * 2)) == pytest.approx(67 / 2048)


@pytest.mark.parametrize("rule", RULES)
def test_the_t_test_tolerates_scales_that_react(rule):
    x = reacting_terms(np.random.default_rng(2), 60_000, 11, RULES[rule])
    stat = np.sqrt(11) * x.mean(axis=1) / x.std(axis=1, ddof=1)
    assert np.mean(stat > t.ppf(0.975, 10)) < 0.029


@pytest.mark.parametrize("years", [2, 5, 11])
def test_the_statistic_is_a_function_of_the_ratio(years):
    x = np.random.default_rng(4).standard_cauchy((20_000, years))
    ratio = x.sum(axis=1) / np.sqrt((x**2).sum(axis=1))
    for c in (0.5, 2.0, 3.5):
        assert np.array_equal(t_statistic(x) > c, ratio > rejects_from(c, years))


@pytest.mark.parametrize("critical", [2.228, 3.552])
def test_the_worst_case_is_attained_and_not_exceeded(critical):
    bound, grid, policy = free_game(critical)
    rng = np.random.default_rng(5)
    total = rng.standard_normal(400_000)
    square = total**2
    for choice in policy[::-1]:
        scale = np.interp(total / np.sqrt(square), grid, choice) * np.sqrt(square)
        x = scale * rng.standard_normal(total.size)
        total, square = total + x, square + x**2
    attained = np.mean(total / np.sqrt(square) > rejects_from(critical))
    error = np.sqrt(bound / total.size)
    assert 0.95 * bound - 4 * error < attained < bound + 4 * error
    for rule in RULES.values():
        rate = np.mean(t_statistic(reacting_terms(rng, 60_000, 11, rule)) > critical)
        assert rate < bound


def test_two_years_leave_nothing_to_choose_but_one_scale():
    """With two terms the worst case is a one-dimensional maximum that can be written out."""
    critical = 3.0
    limit = rejects_from(critical, 2)
    z = np.random.default_rng(6).standard_normal(400_000)
    ahead, behind = (
        max(
            np.mean((u + r * z) / np.sqrt(1.0 + (r * z) ** 2) > limit)
            for r in np.geomspace(0.02, 50.0, 60)
        )
        for u in (1.0, -1.0)
    )
    assert free_game(critical, 2)[0] == pytest.approx(0.5 * (ahead + behind), abs=0.003)


def test_scales_that_cannot_move_give_the_nominal_size():
    assert worst_case(t.ppf(0.975, 4), 1.0, 5, points=101) == pytest.approx(0.025, abs=0.0015)


def test_means_that_add_up_to_zero_can_inflate_the_size():
    """Equal scales protect the test. One noisy year among quiet ones does not."""
    rng = np.random.default_rng(7)
    z, critical = rng.standard_normal((200_000, 11)), t.ppf(0.975, 10)
    for mean in (np.linspace(-1.0, 1.0, 11), np.append(np.full(10, 0.3), -3.0)):
        assert np.mean(t_statistic(z + mean) > critical) < 0.026
    quiet = np.append(np.ones((200_000, 10)), -10.0 + 11.0 * z[:, :1], axis=1)
    assert np.mean(t_statistic(quiet) > critical) == pytest.approx(0.210, abs=0.004)


def test_sign_intervals_cover():
    """Revisions depend on past errors, and the ratio of sums is biased, yet the set covers."""
    rng, covered = np.random.default_rng(3), 0
    for _ in range(2000):
        d, a, b = 1.0, [], []
        for _ in range(60):
            e = 0.5 * d + rng.standard_t(3)
            a.append(d * e)
            b.append(d * d)
            d = np.exp(-np.clip(e, -2, 2))
        low, high = sign_test.sign_set(np.array(a), np.array(b))
        covered += low <= 0.5 <= high
    assert 0.945 < covered / 2000 < 0.985


@pytest.mark.parametrize("years,ratio", [(3, 1.0), (11, 0.4), (40, 2.0)])
def test_information_with_unknown_means_is_the_efficient_one(years, ratio):
    """Information matrix of (gamma, variance, mean) for one mode, written out."""
    distance = np.abs(np.subtract.outer(np.arange(years), np.arange(years))).astype(float)
    one = np.ones((years, years))
    signal = ratio * YEAR_NOISE
    inverse = np.linalg.inv(signal * one + YEAR_NOISE * np.eye(years))
    slopes = [-signal * distance, one]
    info = np.zeros((3, 3))
    for i, left in enumerate(slopes):
        for j, right in enumerate(slopes):
            info[i, j] = 0.5 * np.trace(inverse @ left @ inverse @ right)
    info[2, 2] = inverse.sum()
    efficient = 1.0 / np.linalg.inv(info)[0, 0]
    assert efficient == pytest.approx(drift_information(signal, years, free_variance=True))
    centre = np.eye(years) - one / years
    basis = np.linalg.eigh(centre)[1][:, 1:]
    inner = np.linalg.inv(basis.T @ (signal * one + YEAR_NOISE * np.eye(years)) @ basis)
    slope = basis.T @ slopes[0] @ basis
    contrasts = 0.5 * np.trace(inner @ slope @ inner @ slope)
    assert contrasts == pytest.approx(drift_information(signal, years, free_mean=True))
    assert contrasts < efficient
    if years == 3:
        assert (round(efficient, 6), round(contrasts, 6)) == (2.277778, 2.222222)


def weight_of_the_last_years(history, years, signal, rate):
    """Variance, given the history, of drifting minus static forecast after ``years`` more."""
    phi, variance, weights = np.exp(-rate), signal, np.zeros(years)
    for a in range(history + years):
        gain = variance / (variance + 1.0)
        variance = phi**2 * (1.0 - gain) * variance + (1.0 - phi**2) * signal
        if a >= history:
            weights *= phi * (1.0 - gain)
            weights[a - history] = phi * gain
    static = signal / (1.0 + (history + years) * signal)
    return np.sum((weights - static) ** 2), gain


@pytest.mark.parametrize("years", [1, 5, 11])
def test_a_long_history_does_not_settle_the_revision(years):
    """Proposition 16 (i), at a half-life of 25 years."""
    rate = np.log(2.0) / 25.0
    found = [weight_of_the_last_years(h, years, 0.5, rate) for h in (50, 500, 20_000)]
    gain, phi = found[-1][1], np.exp(-rate)
    limit = (phi * gain) ** 2 * np.sum((phi * (1.0 - gain)) ** (2.0 * np.arange(years)))
    assert found[-1][0] == pytest.approx(limit, rel=5e-3)
    assert found[-1][0] > 0.9 * found[1][0] > 0.0
    # With the rate going to zero as the history grows, it does settle.
    slow = [weight_of_the_last_years(h, years, 0.5, 1.0 / h)[0] for h in (50, 500, 20_000)]
    assert slow[2] < 0.05 * slow[0]


def test_a_wide_cross_section_settles_the_scale():
    """Proposition 16 (ii): the bound holds, and both sides fall with the number of modes."""
    rng, spread = np.random.default_rng(8), []
    for modes in (1, 10, 100, 1000):
        q, r = rng.uniform(0.5, 1.5, modes), rng.uniform(0.5, 1.5, modes)
        m = rng.standard_normal(modes)
        square = (m + np.sqrt(r) * rng.standard_normal((4000, modes))) ** 2 @ q
        mean = np.sum(q * (m**2 + r))
        bound = 4.0 * np.max(q * r) / mean
        assert np.var(square) / mean**2 < 1.1 * bound
        assert np.mean(square) == pytest.approx(mean, rel=0.1)
        spread.append(np.std(np.log(square)))
    assert spread == sorted(spread, reverse=True) and spread[-1] < 0.06 < 0.8 < spread[0]
