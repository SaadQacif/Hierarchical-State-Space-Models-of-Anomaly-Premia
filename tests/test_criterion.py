"""The compressed criterion, its gradient and its closed form at zero drift."""

from dataclasses import replace

import numpy as np
import pytest

from anomdrift.criterion import (
    PARAMETERS,
    StaticCriterion,
    compress,
    value,
    value_and_gradient,
)
from anomdrift.fit import fit_nested
from anomdrift.model import Filter, Hyper, run
from anomdrift.panel import Panel, blocks
from anomdrift.reference import dense_log_likelihood

HYPERS = [
    Hyper(0.02, 0.03, 0.05, 0.2, 0.3, 0.6),
    Hyper(0.01, 0.02, 0.03, 0.0, 0.1, -0.2),
    Hyper(0.0, 0.01, 0.0, 2.5, 1.0, 0.6),
]
SHOCKED = [
    Hyper(0.02, 0.03, 0.05, 0.2, 0.3, 0.6, shock=0.7),
    Hyper(0.01, 0.0, 0.03, 0.0, 0.1, -0.2, shock=2.5),
    Hyper(0.01, 0.02, 0.03, 0.05, 0.1, 0.2, shock=1.5),
]


def ragged(seed: int, n: int = 7, years: int = 8, share: float = 0.2) -> tuple[Panel, np.ndarray]:
    """Months missing at random, late starts, a year without data for one series, weights."""
    rng = np.random.default_rng(seed)
    y = rng.normal(size=(12 * years, n))
    y[rng.random(y.shape) < share] = np.nan
    y[:30, 2] = np.nan
    y[36:48, 4] = np.nan
    y[60:72] = np.nan
    end = rng.integers(1999, 2005, n)
    panel = Panel(
        y,
        np.repeat(np.arange(2000, 2000 + years), 12),
        end,
        end + rng.integers(0, 3, n),
        rng.integers(0, 3, n),
        rng.gamma(3.0, 1.0 / 3.0, 12 * years),
    )
    a = rng.normal(size=(n, n))
    return panel, np.eye(n) + 0.3 * a @ a.T / n


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_compression_is_exact_for_any_pattern_of_missing_months(seed):
    """The compressed value differs from the dense density by a constant in the parameters."""
    panel, noise = ragged(seed)
    years = compress(panel, noise)
    assert len(years) == 7
    gap = [
        value(h, years, panel.cluster) - dense_log_likelihood(h, panel, noise)
        for h in HYPERS + SHOCKED
    ]
    np.testing.assert_allclose(gap, gap[0], atol=1e-8)


def test_compression_agrees_with_monthly_blocks_without_gaps():
    panel, noise = ragged(3, share=0.0)
    full = Panel(
        np.nan_to_num(panel.y),
        panel.year,
        panel.sample_end,
        panel.published,
        panel.cluster,
        panel.weight,
    )
    for hyper in HYPERS:
        slow = run(Filter(hyper, full.cluster, noise), blocks(full))
        assert value(hyper, compress(full, noise), full.cluster) == pytest.approx(slow, abs=1e-9)


@pytest.mark.parametrize("hyper", HYPERS + SHOCKED)
def test_gradient_matches_differences(hyper):
    panel, noise = ragged(4)
    years = compress(panel, noise)
    level, slope = value_and_gradient(hyper, years, panel.cluster)
    assert level == pytest.approx(value(hyper, years, panel.cluster), abs=1e-9)
    for name in PARAMETERS:
        at, step = getattr(hyper, name), 1e-5

        def f(x, name=name):
            return value(replace(hyper, **{name: x}), years, panel.cluster)

        # One-sided and of second order, so that it also works on a bound.
        numeric = (4 * f(at + step) - f(at + 2 * step) - 3 * f(at)) / (2 * step)
        assert slope[name] == pytest.approx(numeric, rel=1e-4, abs=1e-4), name


def test_static_closed_form_agrees_with_the_filter():
    panel, noise = ragged(5)
    years = compress(panel, noise)
    static = StaticCriterion(years, panel.cluster)
    for hyper in HYPERS + SHOCKED:
        hyper = hyper.static()
        level, slope = static.value_and_gradient(hyper)
        filtered, other = value_and_gradient(hyper, years, panel.cluster)
        assert level == pytest.approx(filtered, abs=1e-8)
        for name in slope:
            assert slope[name] == pytest.approx(other[name], rel=1e-6, abs=1e-6), name
    with pytest.raises(ValueError):
        static.value_and_gradient(HYPERS[0])


def test_a_warm_start_finds_the_same_optimum():
    panel, noise = ragged(6, n=9, years=14, share=0.05)
    known = panel.year < 2013
    before = Panel(
        panel.y[known],
        panel.year[known],
        panel.sample_end,
        panel.published,
        panel.cluster,
        panel.weight[known],
    )
    cold = fit_nested(panel, noise)
    warm = fit_nested(panel, noise, previous=fit_nested(before, noise))
    for a, b in ((cold.static, warm.static), (cold.drifting, warm.drifting)):
        assert a.log_likelihood == pytest.approx(b.log_likelihood, abs=5e-3)


def test_the_order_of_anomalies_does_not_matter():
    panel, noise = ragged(7)
    order = np.random.default_rng(0).permutation(panel.n)
    a = fit_nested(panel, noise)
    b = fit_nested(panel.columns(order), noise[np.ix_(order, order)])
    assert a.likelihood_ratio == pytest.approx(b.likelihood_ratio, abs=1e-3)
