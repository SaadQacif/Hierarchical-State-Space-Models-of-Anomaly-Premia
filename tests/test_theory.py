import numpy as np
import pytest
from scipy.optimize import approx_fprime

from anomdrift.model import Filter, Hyper, log_likelihood, prior_covariance
from anomdrift.panel import Block, Panel
from anomdrift.simulate import block_noise
from anomdrift.theory import (
    YEAR_NOISE,
    drift_information,
    drift_information_limit,
    expected_gain,
    modes,
    ratio_from_decay,
    steady_gain,
)


def test_modes_split_a_balanced_panel_into_scalar_models():
    """The panel likelihood equals a sum of scalar likelihoods plus a Jacobian."""
    cluster = np.array([0, 0, 1, 1, 2])
    noise = block_noise(cluster, 0.5, 0.1)
    hyper = Hyper(0.0, 0.02, 0.03, 0.2, mu_sd=1e-9)
    v = prior_covariance(hyper, cluster)
    from scipy.linalg import eigh

    values, vectors = eigh(v, noise)
    np.testing.assert_allclose(values, modes(v, noise))
    y = np.random.default_rng(0).normal(size=(72, 5))
    year = np.repeat(np.arange(2000, 2006), 12)
    far = np.full(5, 2100)
    whole = log_likelihood(hyper, Panel(y, year, far, far, cluster), noise)
    x = y @ vectors
    one = np.full(1, 2100)
    parts = sum(
        log_likelihood(
            Hyper(0.0, 0.0, values[j], 0.2, mu_sd=1e-9),
            Panel(x[:, [j]], year, one, one, np.zeros(1, int)),
            np.eye(1),
        )
        for j in range(5)
    )
    jacobian = 72 * np.linalg.slogdet(vectors)[1]
    assert whole == pytest.approx(parts + jacobian, abs=1e-7)


def test_information_is_the_variance_of_the_score():
    s, years = 0.02, 30
    d = np.abs(np.subtract.outer(np.arange(years), np.arange(years)))
    omega0 = s + YEAR_NOISE * np.eye(years)
    x = np.random.default_rng(1).multivariate_normal(np.zeros(years), omega0, 4000)

    def loglik(gamma, row):
        omega = s * np.exp(-gamma[0] * d) + YEAR_NOISE * np.eye(years)
        return -0.5 * (np.linalg.slogdet(omega)[1] + row @ np.linalg.solve(omega, row))

    scores = [approx_fprime([0.0], loglik, 1e-7, row)[0] for row in x]
    assert np.mean(scores) == pytest.approx(0.0, abs=4 * np.std(scores) / np.sqrt(4000))
    assert np.var(scores) == pytest.approx(drift_information(s, years), rel=0.12)


def test_information_approaches_its_fourth_power_law():
    ratio = [drift_information(0.05, a) / drift_information_limit(0.05, a) for a in (50, 200, 800)]
    assert abs(ratio[2] - 1) < 0.03
    assert abs(ratio[2] - 1) < abs(ratio[1] - 1) < abs(ratio[0] - 1)


@pytest.mark.parametrize("loading", [1.0, 0.42])
def test_expected_gain_matches_simulation(loading):
    s, gamma, years = 0.02, 0.1, 40
    rng = np.random.default_rng(2)
    reps = 200_000
    phi = np.exp(-gamma)
    z = np.empty((reps, years + 1))
    z[:, 0] = rng.normal(0, np.sqrt(s), reps)
    for a in range(1, years + 1):
        z[:, a] = phi * z[:, a - 1] + rng.normal(0, np.sqrt(s * (1 - phi**2)), reps)
    x = z[:, :-1] + rng.normal(0, np.sqrt(YEAR_NOISE), (reps, years))
    y = loading * z[:, -1] + rng.normal(size=reps)
    out = {}
    for name, g in (("drift", gamma), ("static", 0.0)):
        d = np.abs(np.subtract.outer(np.arange(years), np.arange(years)))
        omega = s * np.exp(-g * d) + YEAR_NOISE * np.eye(years)
        cross = loading * s * np.exp(-g * np.arange(years, 0, -1))
        w = np.linalg.solve(omega, cross)
        var = loading**2 * s - w @ cross + 1.0
        out[name] = -0.5 * (np.log(var) + (y - x @ w) ** 2 / var)
    diff = out["drift"] - out["static"]
    se = diff.std() / np.sqrt(reps)
    assert diff.mean() == pytest.approx(expected_gain(s, gamma, years, loading), abs=4 * se)


def test_expected_gain_vanishes_without_drift_and_is_never_negative():
    assert expected_gain(np.array([0.0, 0.01, 0.1]), 0.0, 40) == pytest.approx(0.0, abs=1e-14)
    assert all(expected_gain(0.02, g, 40) > 0 for g in (0.001, 0.01, 0.1, 1.0))


def test_steady_state_weights_are_exponential():
    """Iterating the local-level filter gives weights exp(-delta * lag) at the mapped q."""
    delta = 0.008
    q = ratio_from_decay(delta)
    assert steady_gain(q) == pytest.approx(-np.expm1(-delta))
    p = 1.0
    for _ in range(20_000):
        prior = p + q
        p = prior / (prior + 1.0)
    assert p == pytest.approx(steady_gain(q), rel=1e-10)
    assert 6.0e-5 < q < 6.5e-5


def test_filter_reproduces_the_scalar_static_weight():
    filt = Filter(Hyper(0.0, 0.0, 0.02, mu_sd=1e-9), np.zeros(1, int), np.eye(1))
    filt.update(Block(2000, np.ones(12), np.array([0]), np.array([0]), np.array([1.0]), None))
    assert filt.state.mean[1] == pytest.approx(0.02 / (0.02 + YEAR_NOISE))
