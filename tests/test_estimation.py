import numpy as np
import pytest
from scipy.stats import chi2

from anomdrift.fit import fit
from anomdrift.inference import moving_block_bootstrap, slope_interval
from anomdrift.metadata import cluster_codes
from anomdrift.model import Filter, Hyper, run
from anomdrift.noise import estimate_noise, pooled_covariance, shrunk_covariance
from anomdrift.panel import Panel, blocks
from anomdrift.simulate import Design, block_noise, draw


def design(n=40, years=40, clusters=8):
    return Design(
        np.full(n, 1980),
        np.full(n, 1980 + years // 2),
        np.full(n, 1984 + years // 2),
        np.arange(n) % clusters,
        1980,
        1980 + years - 1,
    )


def test_pooled_covariance_ignores_yearly_expected_returns():
    d = design(5, 6, 2)
    panel, _ = draw(d, Hyper(0, 0, 0), 0.0, np.eye(5), np.random.default_rng(0))
    jump = np.random.default_rng(1).normal(0, 5, (6, 5)).repeat(12, axis=0)
    moved = Panel(panel.y + jump, panel.year, panel.sample_end, panel.published, panel.cluster)
    np.testing.assert_allclose(pooled_covariance(panel)[0], pooled_covariance(moved)[0], atol=1e-9)
    assert pooled_covariance(panel)[1][0, 0] == 6 * 11


def test_noise_covariance_recovers_a_block_structure():
    d = design()
    truth = block_noise(d.cluster, 0.5, 0.1)
    panel, _ = draw(d, Hyper(0.002, 0.002, 0.005, 0.1), 0.1, truth, np.random.default_rng(3))
    got = shrunk_covariance(panel)
    raw, _ = pooled_covariance(panel)
    assert np.abs(got - truth).mean() < 0.5 * np.abs(raw - truth).mean()
    assert np.linalg.eigvalsh(got)[0] > 0


def test_noise_covariance_fills_pairs_that_never_overlap():
    d = design(4, 10, 1)
    panel, _ = draw(
        d, Hyper(0, 0, 0), 0.0, block_noise(d.cluster, 0.3, 0.0), np.random.default_rng(4)
    )
    y = panel.y.copy()
    y[:60, 0], y[60:, 1] = np.nan, np.nan
    broken = Panel(y, panel.year, panel.sample_end, panel.published, panel.cluster)
    got = shrunk_covariance(broken)
    assert np.all(np.isfinite(got)) and np.linalg.eigvalsh(got)[0] > 0


def test_month_weights_recover_a_common_scale():
    """Under Student noise the estimated log weights track the true ones."""
    d = design(60, 40, 10)
    truth = block_noise(d.cluster, 0.5, 0.05)
    rng = np.random.default_rng(8)
    panel, _ = draw(d, Hyper(0.002, 0.002, 0.005, 0.1), 0.1, truth, rng)
    scale = rng.chisquare(5, len(panel.year)) / 3.0
    calm = panel.y
    rough = Panel(
        0.1 + (calm - 0.1) / np.sqrt(scale)[:, None],
        panel.year,
        panel.sample_end,
        panel.published,
        panel.cluster,
    )
    got = estimate_noise(rough)
    error = np.log(got.weight) - np.log(scale)
    assert np.corrcoef(np.log(got.weight), np.log(scale))[0, 1] > 0.95
    assert np.std(error) < 0.3
    level = np.exp(np.mean(error))
    np.testing.assert_allclose(np.diag(got.cov).mean() / level, 1.0, atol=0.08)


def test_weights_are_near_one_for_gaussian_noise():
    d = design(60, 40, 10)
    panel, _ = draw(d, Hyper(0.002, 0.002, 0.005), 0.1, np.eye(60), np.random.default_rng(9))
    got = estimate_noise(panel)
    assert np.std(np.log(got.weight)) < 0.25
    assert got.typical * np.diag(got.cov).mean() == pytest.approx(1.0, abs=0.05)


def test_fit_recovers_drift_and_nests_static():
    """The truth must stay inside the 99.9% likelihood region, and a strong signal is recovered."""
    d = design(60, 50, 10)
    truth = Hyper(0.01, 0.01, 0.03, 0.1, 0.0, 0.5)
    noise = np.eye(d.n)
    panel, _ = draw(d, truth, 0.15, noise, np.random.default_rng(5))
    moving, static = fit(panel, noise, drift=True), fit(panel, noise, drift=False)
    assert moving.converged and static.converged
    at_truth = run(Filter(truth, panel.cluster, noise), blocks(panel))
    assert 0.0 <= 2 * (moving.log_likelihood - at_truth) < chi2(5).ppf(0.999)
    assert moving.log_likelihood > static.log_likelihood + 10.0
    assert 0.06 < moving.hyper.gamma < 0.16
    assert moving.hyper.v_own == pytest.approx(0.03, rel=0.35)
    assert static.hyper.gamma == 0.0


def test_block_bootstrap_covers_an_autocorrelated_mean():
    rng = np.random.default_rng(6)
    hits, reps = 0, 400
    for _ in range(reps):
        e = rng.normal(size=260)
        x = e[1:] + 0.5 * e[:-1]
        ci = moving_block_bootstrap(x, 12, 400, rng)
        hits += ci.low <= 0.0 <= ci.high
    assert 0.88 <= hits / reps <= 0.98


def test_block_bootstrap_of_a_constant_is_a_point():
    ci = moving_block_bootstrap(np.full(50, 2.0), 7, 100, np.random.default_rng(0))
    assert (ci.low, ci.mean, ci.high) == pytest.approx((2.0, 2.0, 2.0))
    with pytest.raises(ValueError):
        moving_block_bootstrap(np.ones(5), 6, 10, np.random.default_rng(0))


def test_uncategorised_anomalies_stand_alone():
    assert cluster_codes(["value", "other", "value", "other"]) == [0, 1, 0, 2]


def test_slope_interval_covers_and_agrees_with_the_mean_test():
    rng = np.random.default_rng(7)
    hits, reps = 0, 300
    for _ in range(reps):
        square = rng.chisquare(4, 132) / 4
        cross = 0.7 * square + rng.normal(size=132)
        ci = slope_interval(cross, square, 6, 400, np.random.default_rng(1))
        plain = moving_block_bootstrap(cross, 6, 400, np.random.default_rng(1))
        assert (ci.low > 0) == (plain.low > 0)
        hits += ci.low <= 0.7 <= ci.high
    assert 0.88 <= hits / reps <= 0.98


def test_slope_interval_rejects_identical_forecasts():
    with pytest.raises(ValueError):
        slope_interval(np.zeros(24), np.zeros(24), 6, 10, np.random.default_rng(0))
