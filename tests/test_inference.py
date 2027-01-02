import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.stats import t as student_t
from scipy.stats import ttest_1samp

from anomdrift.inference import (
    _solve_quadratic,
    bootstrap_inference,
    bootstrap_test,
    group_inference,
    group_test,
    resampling_weights,
)

YEARS = np.repeat(np.arange(2015, 2026), 12)
MOVING = resampling_weights(132, "moving", 12, 399, np.random.default_rng(1))


def concentrated(seed):
    """Revisions that almost all sit in one to three months, the audit's difficult case."""
    rng = np.random.default_rng(seed)
    square = np.full(132, 1e-3)
    spikes = rng.integers(1, 4)
    square[rng.integers(0, 132, spikes)] += 5 * rng.exponential(1, spikes)
    return 0.8 * square + np.sqrt(square) * rng.normal(size=132), square


def rejected_directly(cross, square, value, level=0.95):
    return min(bootstrap_test(cross, square, value, MOVING)) <= (1 - level) / 2


@pytest.mark.parametrize("seed", [7, 10, 15, 27])
def test_audit_counterexamples_no_longer_return_the_whole_line(seed):
    """For such panels a root search from two far points kept values that the test rejects."""
    cross, square = concentrated(seed)
    found = bootstrap_inference(cross, square, MOVING).confidence
    grid = np.linspace(-60, 60, 2401) + 1e-4
    direct = np.array([rejected_directly(cross, square, g) for g in grid])
    np.testing.assert_array_equal([g not in found for g in grid], direct)


def test_disconnected_sets_occur_and_are_reported():
    shapes = [
        len(bootstrap_inference(*concentrated(s), MOVING).confidence.intervals) for s in range(80)
    ]
    assert max(shapes) >= 2


@settings(max_examples=60, deadline=None)
@given(
    seed=st.integers(0, 10**6),
    sparse=st.floats(0.0, 1.0),
    value=st.floats(-1e3, 1e3),
    kind=st.sampled_from(["moving", "stationary", "wild"]),
)
def test_inversion_agrees_with_the_direct_bootstrap_test(seed, sparse, value, kind):
    rng = np.random.default_rng(seed)
    square = rng.exponential(size=48) * (rng.random(48) >= sparse)
    cross = np.sqrt(square) * rng.standard_t(3, 48) + 0.5 * square
    scheme = resampling_weights(48, kind, 6, 199, rng)
    found = bootstrap_inference(cross, square, scheme).confidence
    direct = min(bootstrap_test(cross, square, value, scheme)) <= 0.025
    assert (value in found) == (not direct)


@settings(max_examples=100, deadline=None)
@given(seed=st.integers(0, 10**6), sparse=st.floats(0.0, 0.98), value=st.floats(-1e3, 1e3))
def test_group_set_agrees_with_the_direct_t_test(seed, sparse, value):
    rng = np.random.default_rng(seed)
    square = rng.exponential(size=132) * (rng.random(132) >= sparse) + 1e-9
    cross = np.sqrt(square) * rng.normal(size=132) + 0.5 * square
    found = group_inference(cross, square, YEARS).confidence
    means = (cross - value * square).reshape(11, 12).mean(axis=1)
    p = ttest_1samp(means, 0.0).pvalue
    if abs(p - 0.05) > 1e-6:
        assert (value in found) == (p > 0.05)


def test_decisions_come_from_the_moment_tests():
    cross, square = concentrated(3)
    got = group_inference(cross, square, YEARS)
    means = cross.reshape(11, 12).mean(axis=1)
    half = (cross - square / 2).reshape(11, 12).mean(axis=1)
    assert got.above_zero == pytest.approx(ttest_1samp(means, 0, alternative="greater").pvalue)
    assert got.above_half == pytest.approx(ttest_1samp(half, 0, alternative="greater").pvalue)
    boot = bootstrap_inference(cross, square, MOVING)
    assert boot.above_zero == bootstrap_test(cross, square, 0.0, MOVING)[0]


def test_identical_forecasts_carry_no_evidence():
    zero = np.zeros(132)
    for got in (group_inference(zero, zero, YEARS), bootstrap_inference(zero, zero, MOVING)):
        assert got.above_zero == got.above_half == 1.0
        assert got.confidence.intervals == ((-np.inf, np.inf),)
        assert np.isnan(got.confidence.estimate)


def test_one_active_month_leaves_the_slope_unbounded():
    square, cross = np.zeros(132), np.zeros(132)
    square[40], cross[40] = 1.0, 3.0
    got = group_inference(cross, square, YEARS).confidence
    assert not got.bounded
    assert got.estimate == pytest.approx(3.0)
    assert group_inference(cross, square, YEARS).above_zero > 0.025


@pytest.mark.parametrize(
    ("coefficients", "expected"),
    [
        ((1.0, 0.0, -4.0), ((-2.0, 2.0),)),
        ((-1.0, 0.0, 4.0), ((-np.inf, -2.0), (2.0, np.inf))),
        ((-1.0, 0.0, -4.0), ((-np.inf, np.inf),)),
        ((0.0, 1.0, 4.0), ((2.0, np.inf),)),
        ((0.0, -1.0, 4.0), ((-np.inf, -2.0),)),
        ((0.0, 0.0, 0.0), ((-np.inf, np.inf),)),
    ],
)
def test_quadratic_covers_every_case(coefficients, expected):
    np.testing.assert_allclose(_solve_quadratic(*coefficients), expected)


@pytest.mark.parametrize("kind", ["moving", "stationary", "wild"])
def test_resampling_is_centred_and_scaled(kind):
    """On white noise each scheme has mean zero and the variance of a sample mean."""
    rng = np.random.default_rng(0)
    weights, centre = resampling_weights(132, kind, 6, 4000, rng)
    x = rng.normal(size=(200, 132))
    x -= x.mean(axis=1, keepdims=True)
    deviation = x @ (weights - centre).T
    assert abs(deviation.mean()) < 4 * deviation.std() / np.sqrt(4000)
    assert deviation.var() * 132 == pytest.approx(1.0, abs=0.1)


def test_moving_centre_is_the_exact_bootstrap_mean():
    weights, centre = resampling_weights(20, "moving", 6, 200_000, np.random.default_rng(2))
    np.testing.assert_allclose(weights.mean(axis=0), centre, atol=4e-4)
    assert centre.sum() == pytest.approx(1.0)


def test_group_test_size_under_persistent_volatility():
    rng = np.random.default_rng(4)
    log = np.zeros((4000, 132))
    for t in range(1, 132):
        log[:, t] = 0.95 * log[:, t - 1] + 0.14 * rng.normal(size=4000)
    x = np.exp(log) * rng.normal(size=(4000, 132))
    size = np.mean([group_test(row, YEARS) < 0.025 for row in x[:2000]])
    assert 0.012 < size < 0.042


@pytest.mark.parametrize(
    ("cross", "square"),
    [
        (np.ones(3), np.ones(4)),
        (np.array([np.nan, 1.0]), np.ones(2)),
        (np.ones(2), np.array([1.0, -1.0])),
        (np.ones(2), np.array([1.0, 0.0])),
    ],
)
def test_rejects_inputs_that_cannot_come_from_forecasts(cross, square):
    with pytest.raises(ValueError):
        group_inference(cross, square, np.arange(cross.size))


def test_the_set_is_bounded_exactly_when_the_revisions_are_significant():
    """Proposition 9: the leading coefficient decides between an interval and an unbounded set."""
    rng = np.random.default_rng(8)
    group = np.repeat(np.arange(11), 12)
    seen = set()
    for _ in range(300):
        square = rng.gamma(0.05, 1.0, 132) * (rng.random(132) < 0.1)
        cross = np.where(square > 0, square + np.sqrt(square) * rng.normal(size=132), 0.0)
        if not square.any():
            continue
        b = square.reshape(11, 12).mean(axis=1)
        t = b.mean() / (b.std(ddof=1) / np.sqrt(11))
        found = group_inference(cross, square, group).confidence
        assert found.bounded == (t > student_t.ppf(0.975, 10))
        assert found.estimate in found
        seen.add(found.bounded)
    assert seen == {True, False}


@pytest.mark.parametrize("scale", [1e-12, 1.0, 1e9])
def test_a_set_of_one_point_is_kept(scale):
    """x^2 - 2 x + 1 <= 0 holds at one and nowhere else, and its negative holds everywhere."""
    everywhere = ((-np.inf, np.inf),)
    for point in (1.0, -3.0, 0.1, 1.0 / 3.0):
        lead, half, rest = scale, scale * point, scale * point * point
        ((low, high),) = _solve_quadratic(lead, half, rest)
        assert low == high == pytest.approx(point, rel=1e-12)
        assert _solve_quadratic(-lead, -half, -rest) == everywhere
    assert _solve_quadratic(scale, 0.0, 0.0) == ((0.0, 0.0),)
    assert _solve_quadratic(scale, scale, 1.001 * scale) == ()
    (low, high), *more = _solve_quadratic(scale, scale, 0.999 * scale)
    assert not more and low < 1.0 < high


def test_terms_without_any_spread_give_the_slope_alone():
    """If a = 0.4 b in every year, no other slope fits, and the set is that point."""
    b = np.array([1.0, 2.0, 4.0, 3.0, 5.0])
    found = group_inference(0.4 * b, b, np.arange(5))
    for low, high in found.confidence.intervals:
        assert low == pytest.approx(0.4, abs=1e-6) and high == pytest.approx(0.4, abs=1e-6)
    assert len(found.confidence.intervals) == 1
