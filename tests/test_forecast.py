from dataclasses import replace

import numpy as np
import pytest
from scipy.stats import multivariate_normal, norm

from anomdrift.forecast import log_scores, real_time_scores
from anomdrift.model import Filter, Hyper, run
from anomdrift.noise import Noise
from anomdrift.panel import Panel, blocks
from anomdrift.reference import dense_covariance
from anomdrift.simulate import Design, block_noise, draw

DESIGN = Design(
    start=np.array([1963, 1963, 1970, 1975, 1963, 1980]),
    sample_end=np.array([1980, 1985, 1984, 1990, 1988, 1991]),
    published=np.array([1983, 1987, 1990, 1992, 1991, 1993]),
    cluster=np.array([0, 0, 1, 1, 2, 3]),
    first_year=1963,
    last_year=1996,
)
HYPER = Hyper(0.002, 0.003, 0.005, 0.1, 0.2, 0.5)


def simulated(seed=0):
    noise = block_noise(DESIGN.cluster, 0.4, 0.05)
    return draw(DESIGN, HYPER, 0.15, noise, np.random.default_rng(seed))[0]


RULES = {"drift": lambda *_: HYPER, "static": lambda *_: HYPER.static()}


def test_log_scores_match_scipy():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(3, 3))
    cov, mean, y = a @ a.T + np.eye(3), rng.normal(size=3), rng.normal(size=3)
    joint, marginal, inside, distance = log_scores(y, mean, cov)
    assert joint == pytest.approx(multivariate_normal(mean, cov).logpdf(y) / 3)
    assert marginal == pytest.approx(norm(mean, np.sqrt(np.diag(cov))).logpdf(y).mean())
    z = (y - mean) / np.sqrt(np.diag(cov))
    assert inside == np.mean(np.abs(z) <= norm.ppf(0.95))
    assert distance == pytest.approx((y - mean) @ np.linalg.solve(cov, y - mean) / 3)


def test_scores_with_yearly_shocks_are_conditional_densities():
    """Each month given every earlier month, from the covariance of the stacked panel."""
    panel = simulated(1)
    hyper = replace(HYPER, shock=0.8)
    cov = block_noise(DESIGN.cluster, 0.4, 0.05)

    def plain(known):
        return Noise(cov, np.ones(len(known.year)), 1.0, 1e15)

    scores = real_time_scores(
        panel, {"shock": lambda *_: hyper}, 1994, 1995, reference="shock", noise_model=plain
    )["shock"]
    joint = dense_covariance(hyper, panel, cov)
    y = panel.y.ravel()
    seen, month = ~np.isnan(y), np.repeat(np.arange(len(panel.year)), panel.n)
    for k in (0, 1, 7, 12, 23):
        t = np.flatnonzero(panel.year == 1994)[0] + k
        now, past = seen & (month == t), seen & (month < t)
        gain = np.linalg.solve(joint[np.ix_(past, past)], joint[np.ix_(past, now)]).T
        mean = gain @ y[past]
        spread = joint[np.ix_(now, now)] - gain @ joint[np.ix_(past, now)]
        exact = multivariate_normal(mean, spread).logpdf(y[now]) / now.sum()
        assert scores[k].joint == pytest.approx(exact, abs=1e-9)


def test_only_published_anomalies_are_scored():
    scores = real_time_scores(simulated(), RULES, 1988, 1995)["drift"]
    by_year = {s.year: s.count for s in scores}
    assert by_year == {y: int((DESIGN.published < y).sum()) for y in range(1988, 1996)}
    assert len(scores) == 8 * 12


def test_forecasts_do_not_use_the_future():
    """Rewriting every return from a date onward leaves all earlier scores bit-identical."""
    panel = simulated()
    cut = np.flatnonzero(panel.year == 1992)[5]
    y = panel.y.copy()
    y[cut:] = np.where(np.isnan(y[cut:]), np.nan, 100.0)
    altered = Panel(y, panel.year, panel.sample_end, panel.published, panel.cluster)
    before = real_time_scores(panel, RULES, 1990, 1993)
    after = real_time_scores(altered, RULES, 1990, 1993)
    for name in RULES:
        assert before[name][: 2 * 12 + 5] == after[name][: 2 * 12 + 5]
        assert before[name][2 * 12 + 5] != after[name][2 * 12 + 5]


def test_unpublished_anomalies_do_not_leak():
    """Rewriting the history of an anomaly before its publication changes nothing until then."""
    panel = simulated()
    y = panel.y.copy()
    y[panel.year < 1993, 5] *= -30.0
    altered = Panel(y, panel.year, panel.sample_end, panel.published, panel.cluster)
    before = real_time_scores(panel, RULES, 1990, 1994)["drift"]
    after = real_time_scores(altered, RULES, 1990, 1994)["drift"]
    assert [s for s in before if s.year <= 1993] == [s for s in after if s.year <= 1993]
    assert before[-1] != after[-1]


def test_scaling_a_return_shifts_every_log_score_equally():
    """Score differences are the same for raw and for volatility-scaled returns."""
    rng = np.random.default_rng(2)
    y, scale = rng.normal(size=3), np.array([0.02, 0.05, 0.03])
    one, two = (np.zeros(3), np.eye(3)), (np.full(3, 0.1), 1.2 * np.eye(3))
    d = np.diag(scale)
    raw = [log_scores(scale * y, scale * m, d @ c @ d) for m, c in (one, two)]
    scaled = [log_scores(y, m, c) for m, c in (one, two)]
    np.testing.assert_allclose(np.subtract(*raw), np.subtract(*scaled), atol=1e-12)


def test_slope_terms_are_the_change_in_weighted_error():
    """cross - square / 2 is half the drop in weighted squared error, so slope > 1/2 is a gain."""
    from anomdrift.noise import estimate_noise

    panel = simulated(1)
    score = real_time_scores(panel, RULES, 1990, 1990)["drift"][0]
    known = panel.known_at(1990)
    found = estimate_noise(known)
    known, noise = known.weighted(found.weight), found.cov
    y = panel.y[np.flatnonzero(panel.year == 1990)[0], DESIGN.published < 1990]
    losses = []
    for name in ("static", "drift"):
        filt = Filter(RULES[name](), known.cluster, noise)
        run(filt, blocks(known))
        filt.next_year()
        mean, _ = filt.predict(np.arange(y.size), np.full(y.size, 2))
        losses.append((y - mean) @ np.linalg.solve(noise, y - mean) / y.size)
    assert score.cross - score.square / 2 == pytest.approx((losses[0] - losses[1]) / 2)
    reference = real_time_scores(panel, RULES, 1990, 1990)["static"][0]
    assert reference.cross == reference.square == 0.0
