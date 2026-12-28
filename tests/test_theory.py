import numpy as np
import pytest
from scipy.optimize import approx_fprime

from anomdrift.model import Filter, Hyper, log_likelihood, prior_covariance
from anomdrift.panel import Block, Panel
from anomdrift.simulate import block_noise
from anomdrift.theory import (
    YEAR_NOISE,
    common_variance_bound,
    drift_information,
    drift_information_limit,
    expected_gain,
    modes,
    ratio_from_decay,
    selection_bias,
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


@pytest.mark.parametrize("years", [2, 3, 11, 40])
@pytest.mark.parametrize("s", [1e-4, 0.02, 0.5])
def test_drift_information_matches_its_matrix_definition(years, s):
    """Known parameters, then unknown variance by the Schur complement, then unknown mean."""
    a = np.arange(years)
    ones, d = np.ones((years, years)), np.abs(np.subtract.outer(a, a)).astype(float)
    inverse = np.linalg.inv(s * ones + YEAR_NOISE * np.eye(years))
    x, y = inverse @ (-s * d), inverse @ ones
    gg, gl, ll = (0.5 * np.trace(p @ q) for p, q in ((x, x), (x, y), (y, y)))
    assert drift_information(s, years) == pytest.approx(gg)
    assert drift_information(s, years, free_variance=True) == pytest.approx(
        gg - gl**2 / ll, rel=1e-6, abs=1e-12
    )
    centre = np.eye(years) - ones / years
    x = centre @ (-s * d) / YEAR_NOISE
    assert drift_information(s, years, free_mean=True) == pytest.approx(
        0.5 * np.trace(x @ centre @ x @ centre)
    )


def test_unknown_level_and_variance_cost_only_lower_order_information():
    s = np.array([0.002, 0.01, 0.05])
    for years in (50, 500):
        full = drift_information(s, years)
        assert drift_information(s, years, free_mean=True) <= full
        gap = 1 - drift_information(s, years, free_mean=True) / full
        assert gap < 6 / (years * s.max() / YEAR_NOISE)


def test_the_common_variance_cannot_be_learned_without_drift():
    """More anomalies and years do not lift the information about v_common above its bound."""
    from anomdrift.reference import dense_covariance

    def information(n, years):
        far = np.full(n, 2300)
        p = Panel(
            np.zeros((12 * years, n)),
            np.repeat(np.arange(2000, 2000 + years), 12),
            far,
            far,
            np.arange(n),
        )
        base, step = Hyper(0.0025, 0.0, 0.005), 1e-5
        omega = dense_covariance(base, p, np.eye(n))
        up = dense_covariance(Hyper(0.0025 + step, 0.0, 0.005), p, np.eye(n))
        x = np.linalg.solve(omega, (up - omega) / step)
        return 0.5 * np.sum(x * x.T)

    bound = common_variance_bound(0.0025) ** -2
    values = [information(n, a) for n, a in ((2, 1), (10, 3), (30, 3), (10, 8))]
    assert all(v <= bound * (1 + 1e-6) for v in values)
    assert values[-1] > 0.97 * bound


def test_the_slope_is_biased_when_revisions_answer_past_errors():
    """Two months, no information in the revisions, and a mean slope of 0.303."""
    e = np.random.default_rng(3).normal(size=(400_000, 2))
    d = np.column_stack([np.ones(len(e)), np.exp(-e[:, 0])])
    assert abs(np.mean(np.sum(d * e, axis=1))) < 4 * np.std(np.sum(d * e, axis=1)) / 632
    slope = np.sum(d * e, axis=1) / np.sum(d * d, axis=1)
    x, w = np.polynomial.hermite_e.hermegauss(80)
    exact = 0.5 * np.sum(w * x * np.tanh(x)) / np.sqrt(2 * np.pi)
    assert exact == pytest.approx(0.30285, abs=1e-4)
    assert slope.mean() == pytest.approx(exact, abs=4 * slope.std() / 632)


def test_selection_does_not_act_as_a_common_haircut():
    """The share of a published sample mean that is selection falls with the true mean."""
    share = [selection_bias(m, 240) / (m + selection_bias(m, 240)) for m in (0.1, 0.15, 0.3)]
    assert share == pytest.approx([0.410, 0.200, 0.002], abs=0.001)
    x = 0.15 + np.random.default_rng(4).normal(size=10**6) / np.sqrt(240)
    passed = x[x * np.sqrt(240) > 1.96]
    assert passed.mean() - 0.15 == pytest.approx(selection_bias(0.15, 240), abs=2e-4)


def test_yearly_averages_are_independent_of_the_deviations():
    """With true weights and no gaps the noise estimate shares nothing with yearly averages."""
    w = np.random.default_rng(5).gamma(2.0, 0.5, 12)
    average = w / w.sum()
    deviation = np.eye(12) - average
    np.testing.assert_allclose(deviation @ np.diag(1 / w) @ average, 0.0, atol=1e-14)


def test_the_constant_of_the_fourth_power_law_depends_on_the_accumulated_signal():
    """With A * r held at c the constant is (1 + 1/(4(1+c)) + 5/(2(1+c)^2)) / 45."""
    years = 20_000
    for c in (0.0, 1.0, 10.0):
        r = max(c, 1e-6) / years
        value = drift_information(r * YEAR_NOISE, years) / (years**4 * r**2)
        limit = (1 + 0.25 / (1 + c) + 2.5 / (1 + c) ** 2) / 45
        assert value == pytest.approx(limit, rel=1e-3)
