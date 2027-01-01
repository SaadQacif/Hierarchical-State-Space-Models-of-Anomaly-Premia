import numpy as np
import pytest
from scipy.stats import chi2

from anomdrift.criterion import compress, value
from anomdrift.fit import drift_profile, fit_nested, fit_static
from anomdrift.metadata import cluster_codes
from anomdrift.model import Filter, Hyper, run
from anomdrift.noise import estimate_noise, own_share, pooled_covariance, shrunk_covariance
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
    nested = fit_nested(panel, noise)
    moving, static = nested.drifting, nested.static
    assert moving.converged and static.converged
    at_truth = run(Filter(truth, panel.cluster, noise), blocks(panel))
    assert 0.0 <= 2 * (moving.log_likelihood - at_truth) < chi2(5).ppf(0.999)
    assert moving.log_likelihood > static.log_likelihood + 10.0
    assert 0.06 < moving.hyper.gamma < 0.16
    assert moving.hyper.v_own == pytest.approx(0.03, rel=0.35)
    assert static.hyper.gamma == 0.0


def test_uncategorised_anomalies_stand_alone():
    assert cluster_codes(["value", "other", "value", "other"]) == [0, 1, 0, 2]


@pytest.mark.parametrize("seed", range(4))
def test_drifting_optimum_is_never_below_the_static_one(seed):
    d = design(12, 30, 4)
    hyper = Hyper(0.002, 0.002, 0.005, 0.0 if seed % 2 else 0.1, 0.2, 0.5)
    noise = block_noise(d.cluster, 0.4, 0.05)
    panel, _ = draw(d, hyper, 0.15, noise, np.random.default_rng(20 + seed))
    nested = fit_nested(panel, noise)
    assert nested.drifting.log_likelihood >= nested.static.log_likelihood - 1e-9
    assert nested.drifting.converged and nested.static.converged
    assert nested.static.log_likelihood >= fit_static(panel, noise).log_likelihood - 1e-9
    again = value(nested.drifting.hyper, compress(panel, noise), panel.cluster)
    assert again == pytest.approx(nested.drifting.log_likelihood, abs=1e-9)
    if nested.drifting.hyper.gamma == 0.0:
        assert "gamma" in nested.drifting.at_bound


def test_profile_brackets_the_fits():
    d = design(12, 30, 4)
    noise = np.eye(12)
    hyper = Hyper(0.01, 0.01, 0.03, 0.1, 0.0, 0.5)
    panel, _ = draw(d, hyper, 0.15, noise, np.random.default_rng(30))
    nested = fit_nested(panel, noise)
    rates = np.array([0.0, 0.02, nested.drifting.hyper.gamma, 0.5, 2.0])
    profile = drift_profile(panel, noise, rates)
    assert profile[0] == pytest.approx(nested.static.log_likelihood, abs=0.01)
    assert profile[2] == pytest.approx(nested.drifting.log_likelihood, abs=0.01)
    assert np.all(profile <= nested.drifting.log_likelihood + 0.01)


def test_covariance_survives_a_mask_that_changes_every_month():
    """Rows never repeat their pattern, yet each series keeps years of usable months."""
    d = design(8, 40, 2)
    truth = block_noise(d.cluster, 0.5, 0.1)
    panel, _ = draw(d, Hyper(0, 0, 0), 0.1, truth, np.random.default_rng(10))
    y = panel.y.copy()
    y[np.arange(480), np.arange(480) % 8] = np.nan
    broken = Panel(y, panel.year, panel.sample_end, panel.published, panel.cluster)
    cov, dof = pooled_covariance(broken)
    assert dof.min() > 300
    np.testing.assert_allclose(cov, truth, atol=0.2)
    got = estimate_noise(broken)
    assert np.linalg.eigvalsh(got.cov)[0] > 0
    np.testing.assert_allclose(got.cov * got.typical, truth, atol=0.2)


def test_pooled_covariance_is_unbiased_with_missing_months_and_weights():
    rng = np.random.default_rng(11)
    truth = block_noise(np.array([0, 0, 1]), 0.6, 0.2)
    weight = rng.gamma(3.0, 1 / 3, 24)
    mask = rng.random((24, 3)) < 0.3
    root, total = np.linalg.cholesky(truth), np.zeros((3, 3))
    year, far = np.repeat([2000, 2001], 12), np.full(3, 2100)
    level = rng.normal(size=(2, 3)).repeat(12, axis=0)
    reps = 4000
    for _ in range(reps):
        y = level + (rng.normal(size=(24, 3)) @ root.T) / np.sqrt(weight)[:, None]
        y[mask] = np.nan
        total += pooled_covariance(Panel(y, year, far, far, np.zeros(3, int), weight))[0]
    np.testing.assert_allclose(total / reps, truth, atol=0.025)


@pytest.mark.parametrize(("tail", "scale"), [(None, 1.0), (5.0, 0.6)])
def test_noise_level_and_tail_in_a_small_cross_section(tail, scale):
    """With weights that average one, C is the Student scale matrix: 3/5 of the covariance."""
    d = design(10, 25, 2)
    truth = block_noise(d.cluster, 0.5, 0.1)
    level, average, tails = [], [], []
    for seed in range(60):
        rng = np.random.default_rng(seed)
        panel, _ = draw(d, Hyper(0, 0, 0), 0.0, truth, rng, tail)
        got = estimate_noise(panel)
        level.append(np.diag(got.cov).mean())
        average.append(got.typical * np.diag(got.cov).mean())
        tails.append(got.tail)
    assert np.mean(level) == pytest.approx(scale, rel=0.03)
    assert np.mean(average) == pytest.approx(1.0, abs=4 * np.std(average) / np.sqrt(60))
    assert np.median(tails) > 40 if tail is None else 4.0 < np.median(tails) < 6.5


def test_the_specific_share_grows_when_correlations_move():
    """Loadings that change every year make past correlations a worse guide to the next year."""
    n, years = 40, 20
    far = np.full(n, 2100)
    shares = []
    for change in (0.0, 0.6):
        rng = np.random.default_rng(11)
        fixed = rng.normal(size=(n, 3))
        rows = []
        for _ in range(years):
            load = fixed + change * rng.normal(size=fixed.shape)
            load /= np.linalg.norm(load, axis=1, keepdims=True)
            cov = 0.95 * load @ load.T + 0.05 * np.eye(n)
            rows.append(rng.multivariate_normal(np.zeros(n), cov, 12))
        year = np.repeat(np.arange(1980, 1980 + years), 12)
        shares.append(own_share(Panel(np.vstack(rows), year, far, far, np.arange(n) // 5), 1e4))
    assert shares[0] <= 0.05 and shares[1] >= 0.2
