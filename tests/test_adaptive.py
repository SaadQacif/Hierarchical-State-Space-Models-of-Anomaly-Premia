"""Propositions 5, 12 and 13 of docs/theory.md, on forecasts that react to their errors."""

import importlib.util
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
