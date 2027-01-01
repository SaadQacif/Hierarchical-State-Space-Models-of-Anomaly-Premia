"""The simpler rules, each against a closed form or an independent implementation."""

import numpy as np
import pytest
from scipy.stats import false_discovery_control, norm

from anomdrift.baselines import (
    Models,
    discounted,
    discoveries,
    expanding_mean,
    holm,
    posterior,
    publication_adjusted,
    simple_rules,
    static_plain,
    yearly_errors,
)
from anomdrift.fit import Variant, fit_static
from anomdrift.model import Hyper, prior_covariance
from anomdrift.noise import Noise, estimate_noise
from anomdrift.panel import Panel
from anomdrift.processes import Process, generate
from anomdrift.reference import dense_covariance
from anomdrift.simulate import Design


def design(n: int = 16) -> Design:
    rng = np.random.default_rng(1)
    start = 1963 + rng.integers(0, 8, n)
    end = start + rng.integers(12, 18, n)
    return Design(start, end, end + 2, np.repeat(np.arange(n // 4), 4), 1963, 1992)


@pytest.fixture(scope="module")
def panel() -> Panel:
    return generate(Process("", 15.0, True, sd_own=0.15), design(), np.random.default_rng(2))


@pytest.fixture(scope="module")
def known(panel) -> tuple[Panel, Noise]:
    part = panel.known_at(1990)
    noise = estimate_noise(part)
    return part.weighted(noise.weight), noise


def test_means_by_hand(known):
    part, noise = known
    j = 3
    seen = ~np.isnan(part.y[:, j])
    own = np.average(part.y[seen, j], weights=part.weight[seen])
    assert expanding_mean(1990, part, noise)[j] == pytest.approx(own)


def test_publication_cut_is_a_weighted_regression_through_the_origin(known):
    part, noise = known
    before, after, mass = [], [], []
    for j in range(part.n):
        inside = part.year <= part.sample_end[j]
        outside = part.year > part.published[j]
        seen = ~np.isnan(part.y[:, j])
        w = part.weight
        before.append(np.average(part.y[inside & seen, j], weights=w[inside & seen]))
        after.append(np.average(part.y[outside & seen, j], weights=w[outside & seen]))
        mass.append(w[outside & seen].sum())
    root = np.sqrt(mass)
    kept = np.linalg.lstsq((root * before)[:, None], root * after, rcond=None)[0][0]
    np.testing.assert_allclose(publication_adjusted(1990, part, noise), kept * np.array(before))


def test_discoveries_agree_with_scipy(known):
    part, noise = known
    mean = expanding_mean(1990, part, noise)
    mass = part.weight @ ~np.isnan(part.y)
    p = 2 * norm.sf(np.abs(mean) / np.sqrt(np.diag(noise.cov) / mass))
    passed = false_discovery_control(p) <= 0.05
    assert 0 < passed.sum() < part.n
    np.testing.assert_allclose(discoveries(1990, part, noise), np.where(passed, mean, 0.0))


def test_static_shrinkage_is_the_closed_form(known):
    """Posterior mean from the summed precision, without a filter."""
    part, noise = known
    hyper = fit_static(part, noise.cov, variant=Variant(haircut=False, shock=False)).hyper
    assert hyper.haircut_published == 0.0
    precision, score = np.zeros((part.n, part.n)), np.zeros(part.n)
    for t in range(len(part.year)):
        s = np.flatnonzero(~np.isnan(part.y[t]))
        inverse = np.linalg.inv(noise.cov[np.ix_(s, s)]) * part.weight[t]
        precision[np.ix_(s, s)] += inverse
        score[s] += inverse @ part.y[t, s]
    omega = prior_covariance(hyper, part.cluster) + 1.0
    exact = np.linalg.solve(np.linalg.inv(omega) + precision, score)
    found = static_plain(1990, part, noise, shock=False)
    np.testing.assert_allclose(found, exact, atol=1e-9)


def test_forecast_of_a_drifting_model_is_the_conditional_mean():
    """Gaussian conditioning on the stacked panel, with the coming year appended."""
    d = Design(
        *(np.array(x) for x in ([1963] * 3, [1965, 1966, 1967], [1966, 1967, 1967], [0, 0, 1])),
        1963,
        1969,
    )
    noise = np.eye(3) + 0.3
    part = generate(Process(""), d, np.random.default_rng(3))
    hyper = Hyper(0.02, 0.01, 0.03, 0.2, 0.1, 0.5)
    cov = dense_covariance(hyper, part, noise)
    past = np.repeat(part.year < 1969, 3)
    first = np.arange(np.flatnonzero(~past)[0], np.flatnonzero(~past)[0] + 3)
    exact = cov[np.ix_(first, past)] @ np.linalg.solve(
        cov[np.ix_(past, past)], part.y.ravel()[past]
    )
    known = Panel(
        part.y[part.year < 1969],
        part.year[part.year < 1969],
        part.sample_end,
        part.published,
        part.cluster,
    )
    np.testing.assert_allclose(posterior(hyper, known, noise, 1969), exact, atol=1e-10)


def test_discounting_fades_to_static_and_to_the_recent_past():
    d = design()
    strong = generate(Process("", 6.0, True, sd_own=0.6), d, np.random.default_rng(4))
    part = strong.known_at(1990)
    noise = estimate_noise(part)
    part = part.weighted(noise.weight)
    slow = discounted(1e6)(1990, part, noise)
    static = static_plain(1990, part, noise, shock=False)
    np.testing.assert_allclose(slow, static, atol=1e-4)
    recent = np.nanmean(part.y[part.year >= 1988], axis=0)
    fast = discounted(1.0)(1990, part, noise)
    assert np.mean((fast - recent) ** 2) < 0.5 * np.mean((static - recent) ** 2)


def test_yearly_errors_do_not_use_the_future(panel):
    rules = simple_rules(5.0) | {"drift": Models().drift}
    full = yearly_errors(panel, rules, 1986, 1988)
    y = panel.y.copy()
    y[panel.year > 1988] = 7.0
    changed = Panel(y, panel.year, panel.sample_end, panel.published, panel.cluster)
    again = yearly_errors(changed, simple_rules(5.0) | {"drift": Models().drift}, 1986, 1988)
    for name in rules:
        np.testing.assert_array_equal(full.error[name], again.error[name])
    y[panel.year == 1988] = 7.0
    moved = yearly_errors(changed, {"expanding mean": expanding_mean}, 1986, 1988)
    np.testing.assert_array_equal(
        moved.error["expanding mean"][:2], full.error["expanding mean"][:2]
    )


def test_a_rule_must_forecast_everyone(panel):
    with pytest.raises(ValueError, match="did not forecast"):
        yearly_errors(
            panel, {"bad": lambda year, known, noise: np.full(known.n, np.nan)}, 1986, 1986
        )


def test_holm_by_hand():
    out = holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005})
    assert out == pytest.approx({"a": 0.03, "b": 0.06, "c": 0.06, "d": 0.02})
