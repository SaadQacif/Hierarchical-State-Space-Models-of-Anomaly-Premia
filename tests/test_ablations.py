"""The ablation variants: likelihood, gradient, nesting and the average over break dates."""

from dataclasses import replace

import numpy as np
import pytest
from test_criterion import HYPERS, ragged

from anomdrift.ablations import ABLATIONS, after_breaks, compare, diagonal_noise
from anomdrift.criterion import PARAMETERS, compress, value, value_and_gradient
from anomdrift.fit import Variant, fit_nested, fit_static
from anomdrift.metadata import signal_doc
from anomdrift.model import prior_covariance
from anomdrift.panel import POST_PUBLICATION, Panel
from anomdrift.processes import PROCESSES, generate
from anomdrift.reference import dense_log_likelihood
from anomdrift.simulate import Design

WALKS = [replace(h, walk=True) for h in HYPERS]


@pytest.fixture(scope="module")
def small() -> Panel:
    table = signal_doc()
    design = Design.from_metadata(table[table["published"] < 1996], first_year=1968, last_year=1999)
    return generate(PROCESSES["drift7"], design, np.random.default_rng(3))


def test_random_walk_matches_the_dense_density():
    panel, noise = ragged(5)
    years = compress(panel, noise)
    gap = [value(h, years, panel.cluster) - dense_log_likelihood(h, panel, noise) for h in WALKS]
    np.testing.assert_allclose(gap, gap[0], atol=1e-8)


@pytest.mark.parametrize("hyper", WALKS)
def test_random_walk_gradient(hyper):
    panel, noise = ragged(6)
    years = compress(panel, noise)
    level, slope = value_and_gradient(hyper, years, panel.cluster)
    assert level == pytest.approx(value(hyper, years, panel.cluster), abs=1e-9)
    for name in PARAMETERS:
        at, step = getattr(hyper, name), 1e-5
        points = [replace(hyper, **{name: at + k * step}) for k in range(3)]
        a, b, c = (value(h, years, panel.cluster) for h in points)
        assert slope[name] == pytest.approx((-3 * a + 4 * b - c) / (2 * step), rel=1e-3, abs=1e-2)


def test_walk_and_stationary_process_share_the_first_order():
    for years in (1, 3):
        h = replace(HYPERS[0], gamma=0.0)
        np.testing.assert_allclose(
            h.transition_slope(years)[1], replace(h, walk=True).transition_slope(years)[1]
        )


def test_a_free_variance_cannot_fit_worse(small):
    """The likelihood is flat in the market-wide variance, hence the margin of 0.01."""
    noise = diagonal_noise(small)
    panel = small.weighted(noise.weight)
    level = {
        common: fit_static(panel, noise.cov, Variant(common=common)).log_likelihood
        for common in ("tied", "zero", "free", "alone")
    }
    assert level["free"] >= max(level["tied"], level["zero"], level["alone"]) - 1e-2


@pytest.mark.parametrize("name", ["random walk", "no category term", "no haircuts"])
def test_drift_nests_static_in_every_variant(small, name):
    variant = ABLATIONS[name].variant
    noise = diagonal_noise(small)
    found = fit_nested(small.weighted(noise.weight), noise.cov, variant)
    assert found.drifting.log_likelihood >= found.static.log_likelihood - 1e-9
    hyper = found.drifting.hyper
    assert hyper.walk == variant.walk
    if name == "no category term":
        assert hyper.v_cluster == 0.0
    if name == "no haircuts":
        assert hyper.haircut_sample == hyper.haircut_published == 0.0


def test_average_over_breaks_against_dense_regressions():
    """The same average from the joint covariance of data and future expected returns."""
    panel, noise = ragged(7, n=5, years=7)
    hyper = replace(HYPERS[0], gamma=0.0)
    years = [block.year for block in compress(panel, noise)]
    v = prior_covariance(hyper, panel.cluster)
    seen = ~np.isnan(panel.y.ravel())
    y = panel.y.ravel()[seen]
    h = hyper.loading[panel.stage()].ravel()
    level, forecast = [], []
    dates = [None, *range(3, len(years) - 2)]
    for date in dates:
        late = np.zeros(len(panel.year)) if date is None else (panel.year >= years[date]) * 1.0
        same = np.equal.outer(late, late) * 1.0
        signal = np.outer(h, h) * (np.kron(same, v) + hyper.mu_sd**2)
        flat = np.kron(np.diag(1.0 / panel.weight), noise) + signal
        now = late.max()
        cross = (np.kron((late == now) * 1.0, v) + hyper.mu_sd**2) * h
        s = flat[np.ix_(seen, seen)]
        level.append(
            -0.5 * (y @ np.linalg.solve(s, y) + np.linalg.slogdet(s)[1])
            + np.log(0.5 if date is None else 0.5 / (len(dates) - 1))
        )
        mean = cross[:, seen] @ np.linalg.solve(s, y)
        forecast.append(hyper.loading[POST_PUBLICATION] * mean)
    share = np.exp(np.array(level) - max(level))
    want = share / share.sum() @ np.array(forecast)
    np.testing.assert_allclose(after_breaks(hyper, panel, noise), want, atol=1e-8)


def test_comparison_reports_every_figure(small):
    found = compare(small, ABLATIONS["as in the study"], 1996, 1999)
    assert set(found["yearly_error"]) == {"static", "drift", "static after a break"}
    assert len(found["gamma"]) == 4
    assert compare(small, ABLATIONS["uncorrelated noise"], 1996, 1999)["gamma"] != found["gamma"]
