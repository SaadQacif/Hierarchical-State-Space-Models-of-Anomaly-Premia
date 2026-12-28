import numpy as np
import pytest
from scipy.stats import multivariate_normal

from anomdrift.model import Filter, Hyper, log_likelihood, prior_covariance, run
from anomdrift.panel import Panel, blocks


def small_panel(seed=0, years=5, n=4, gaps=True):
    rng = np.random.default_rng(seed)
    y = rng.normal(0.1, 1.0, (12 * years, n))
    if gaps:
        y[:17, 1] = np.nan
        y[30:34, 2] = np.nan
        y[36:48, 3] = np.nan
    start = 2000
    return Panel(
        y,
        np.repeat(np.arange(start, start + years), 12),
        np.array([2001, 2002, 2000, 2003])[:n],
        np.array([2002, 2003, 2002, 2003])[:n],
        np.array([0, 0, 1, 2])[:n],
    )


def random_noise(n, seed=1):
    a = np.random.default_rng(seed).normal(size=(n, n))
    c = a @ a.T + n * np.eye(n)
    d = np.sqrt(np.diag(c))
    return c / np.outer(d, d)


HYPER = Hyper(0.02, 0.03, 0.05, gamma=0.3, haircut_sample=0.2, haircut_published=0.6)


def dense_moments(hyper, panel, noise):
    """Mean and covariance of the stacked panel written out from the model, no filtering."""
    months, n = panel.y.shape
    v = prior_covariance(hyper, panel.cluster)
    h = hyper.loading[panel.stage()]
    cov = np.zeros((months * n, months * n))
    for t in range(months):
        for r in range(months):
            decay = np.exp(-hyper.gamma * abs(panel.year[t] - panel.year[r]))
            part = np.outer(h[t], h[r]) * (hyper.mu_sd**2 + decay * v)
            if t == r:
                part = part + noise / panel.weight[t]
            cov[t * n : (t + 1) * n, r * n : (r + 1) * n] = part
    return cov


@pytest.mark.parametrize("gamma", [0.0, 0.3, 5.0])
def test_likelihood_equals_the_dense_gaussian_density(gamma):
    panel, noise = small_panel(), random_noise(4)
    hyper = Hyper(0.02, 0.03, 0.05, gamma, 0.2, 0.6)
    flat = panel.y.ravel()
    seen = ~np.isnan(flat)
    cov = dense_moments(hyper, panel, noise)[np.ix_(seen, seen)]
    expected = multivariate_normal(np.zeros(seen.sum()), cov).logpdf(flat[seen])
    assert log_likelihood(hyper, panel, noise) == pytest.approx(expected, abs=1e-8)


def test_weighted_months_match_the_dense_density():
    panel, noise = small_panel(8), random_noise(4)
    panel = panel.weighted(np.random.default_rng(9).gamma(2.0, 0.5, 60))
    flat = panel.y.ravel()
    seen = ~np.isnan(flat)
    cov = dense_moments(HYPER, panel, noise)[np.ix_(seen, seen)]
    expected = multivariate_normal(np.zeros(seen.sum()), cov).logpdf(flat[seen])
    assert log_likelihood(HYPER, panel, noise) == pytest.approx(expected, abs=1e-8)


def test_prediction_equals_dense_conditioning():
    panel, noise = small_panel(3), random_noise(4)
    cov = dense_moments(HYPER, panel, noise)
    months, n = panel.y.shape
    past = np.zeros(months * n, bool)
    past[: 48 * n] = True
    seen = past & ~np.isnan(panel.y.ravel())
    target = np.arange(48 * n, 49 * n)
    weights = np.linalg.solve(cov[np.ix_(seen, seen)], cov[np.ix_(seen, target)])
    mean = weights.T @ panel.y.ravel()[seen]
    var = cov[np.ix_(target, target)] - cov[np.ix_(target, seen)] @ weights - noise

    filt = Filter(HYPER, panel.cluster, noise)
    history = Panel(panel.y[:48], panel.year[:48], panel.sample_end, panel.published, panel.cluster)
    run(filt, blocks(history))
    filt.next_year()
    got_mean, got_cov = filt.predict(np.arange(n), panel.stage()[48])
    np.testing.assert_allclose(got_mean, mean, atol=1e-10)
    np.testing.assert_allclose(got_cov, var, atol=1e-10)


def test_month_by_month_updates_match_the_compressed_year():
    panel, noise = small_panel(4, gaps=False), random_noise(4)
    whole = Filter(HYPER, panel.cluster, noise)
    run(whole, blocks(panel))
    monthly = Filter(HYPER, panel.cluster, noise)
    year = None
    for t in range(len(panel.year)):
        row = Panel(panel.y[[t]], panel.year[[t]], panel.sample_end, panel.published, panel.cluster)
        run(monthly, blocks(row), year)
        year = int(panel.year[t])
    np.testing.assert_allclose(whole.state.mean, monthly.state.mean, atol=1e-11)
    np.testing.assert_allclose(whole.state.cov, monthly.state.cov, atol=1e-11)


def test_static_limit_is_the_closed_form_shrinkage_posterior():
    """With gamma = 0, no haircut and a full panel the posterior mean is the textbook formula."""
    panel, noise = small_panel(5, gaps=False), random_noise(4)
    hyper = Hyper(0.02, 0.03, 0.05)
    months = len(panel.year)
    omega = hyper.mu_sd**2 + prior_covariance(hyper, panel.cluster)
    expected = omega @ np.linalg.solve(omega + noise / months, panel.y.mean(axis=0))
    filt = Filter(hyper, panel.cluster, noise)
    run(filt, blocks(panel))
    mean, _ = filt.predict(np.arange(4), np.zeros(4, int))
    np.testing.assert_allclose(mean, expected, atol=1e-11)


def test_small_drift_converges_to_the_static_model():
    panel, noise = small_panel(6), random_noise(4)
    static = log_likelihood(HYPER.static(), panel, noise)
    gaps = [
        abs(log_likelihood(Hyper(0.02, 0.03, 0.05, g, 0.2, 0.6), panel, noise) - static)
        for g in (1e-3, 1e-5)
    ]
    assert gaps[1] < gaps[0] / 50


def test_an_unobserved_anomaly_keeps_the_stationary_prior():
    panel = small_panel(7)
    y = panel.y.copy()
    y[:, 3] = np.nan
    lonely = Panel(y, panel.year, panel.sample_end, panel.published, np.array([0, 0, 1, 2]))
    filt = Filter(Hyper(0.0, 0.03, 0.05, 0.4), lonely.cluster, np.eye(4))
    run(filt, blocks(lonely))
    assert filt.state.mean[4] == pytest.approx(0.0, abs=1e-14)
    assert filt.state.cov[4, 4] == pytest.approx(0.08, abs=1e-14)


def test_rejects_impossible_inputs():
    with pytest.raises(ValueError):
        Hyper(-0.1, 0.0, 0.0)
    p = small_panel()
    with pytest.raises(ValueError):
        Panel(p.y, p.year, p.published, p.sample_end, p.cluster)
    with pytest.raises(ValueError):
        Panel(p.y, p.year[::-1], p.sample_end, p.published, p.cluster)
