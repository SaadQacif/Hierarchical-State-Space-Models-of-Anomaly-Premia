"""Validation of inputs and agreement with the independent reference implementations."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from anomdrift.model import Filter, Hyper, check_noise, log_likelihood, run
from anomdrift.panel import Panel, blocks
from anomdrift.reference import dense_log_likelihood, square_root_run


def random_panel(rng, n, years):
    y = rng.normal(0.1, 1.0, (12 * years, n))
    y[rng.random(y.shape) < 0.1] = np.nan
    end = rng.integers(2000, 2000 + years, n)
    return Panel(
        y,
        np.repeat(np.arange(2000, 2000 + years), 12),
        end,
        end + rng.integers(0, 3, n),
        rng.integers(0, 3, n),
        rng.gamma(3.0, 1 / 3, 12 * years),
    )


def noise_with(rng, n, smallest):
    q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    out = (q * np.geomspace(1.0, smallest, n)) @ q.T
    return (out + out.T) / 2


@settings(max_examples=25, deadline=None)
@given(
    seed=st.integers(0, 10**6),
    gamma=st.sampled_from([0.0, 1e-8, 0.02, 0.5, 3.0]),
    v=st.sampled_from([0.0, 1e-4, 0.25]),
    haircut=st.floats(-1.0, 1.0),
)
def test_three_implementations_agree(seed, gamma, v, haircut):
    rng = np.random.default_rng(seed)
    panel, noise = random_panel(rng, 4, 4), noise_with(rng, 4, 0.02)
    hyper = Hyper(v, v / 2, v, gamma, haircut / 2, haircut)
    fast = log_likelihood(hyper, panel, noise)
    assert fast == pytest.approx(dense_log_likelihood(hyper, panel, noise), abs=1e-7)
    assert fast == pytest.approx(square_root_run(hyper, panel, noise)[0], abs=1e-8)


@pytest.mark.parametrize("gamma", [0.0, 0.05, 3.0])
@pytest.mark.parametrize("smallest", [2e-2, 1e-4, 2e-6])
def test_fast_update_matches_the_square_root_filter_up_to_the_allowed_condition(gamma, smallest):
    rng = np.random.default_rng(5)
    panel, noise = random_panel(rng, 10, 30), noise_with(rng, 10, smallest)
    hyper = Hyper(0.25, 0.25, 0.25, gamma, 0.3, 0.6)
    check_noise(noise, 10)
    filt = Filter(hyper, panel.cluster, noise)
    run(filt, blocks(panel))
    _, mean, cov = square_root_run(hyper, panel, noise)
    assert np.abs(filt.state.cov - cov).max() < 1e-10 * np.abs(cov).max()
    assert np.abs(filt.state.mean - mean).max() < 1e-6
    assert np.linalg.eigvalsh(filt.state.cov)[0] > 0


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("field", ["v_common", "v_own", "gamma", "haircut_published", "mu_sd"])
def test_hyperparameters_must_be_finite(field, bad):
    values = {"v_common": 0.1, "v_cluster": 0.1, "v_own": 0.1} | {field: bad}
    with pytest.raises(ValueError):
        Hyper(**values)


@pytest.mark.parametrize("bad", [np.nan, np.inf, 0.0, -1.0])
def test_weights_must_be_positive_and_finite(bad):
    panel = random_panel(np.random.default_rng(0), 3, 2)
    weight = panel.weight.copy()
    weight[5] = bad
    with pytest.raises(ValueError):
        panel.weighted(weight)


def test_noise_is_validated():
    good = noise_with(np.random.default_rng(1), 4, 0.1)
    check_noise(good, 4)
    lopsided = good.copy()
    lopsided[0, 1] += 0.1
    singular = np.ones((4, 4))
    missing = good.copy()
    missing[2, 2] = np.nan
    for bad in (good[:3, :3], lopsided, singular, missing, -good):
        with pytest.raises(ValueError):
            check_noise(bad, 4)
    with pytest.raises(ValueError):
        Filter(Hyper(0.1, 0.1, 0.1), np.zeros(3, int), good)


def test_calendar_is_validated():
    p = random_panel(np.random.default_rng(2), 3, 3)
    meta = (p.sample_end, p.published, p.cluster)
    Panel(p.y[5:-3], p.year[5:-3], *meta)
    keep = np.arange(36) != 15
    with pytest.raises(ValueError, match="twelve"):
        Panel(p.y[keep], p.year[keep], *meta)
    with pytest.raises(ValueError, match="twelve"):
        Panel(np.vstack([p.y[:1], p.y]), np.append(2000, p.year), *meta)
    with pytest.raises(ValueError, match="integers"):
        Panel(p.y, p.year.astype(float), *meta)


def test_time_cannot_run_backwards():
    panel = random_panel(np.random.default_rng(3), 3, 3)
    filt = Filter(Hyper(0.1, 0.1, 0.1, 0.2), panel.cluster, np.eye(3))
    with pytest.raises(ValueError, match="back"):
        run(filt, blocks(panel)[::-1])


def test_sixty_months_of_history_are_required():
    y = np.random.default_rng(4).normal(size=(120, 3))
    y[:61, 1], y[:60, 2] = np.nan, np.nan
    year = np.repeat(np.arange(2000, 2010), 12)
    panel = Panel(y, year, np.full(3, 2006), np.full(3, 2008), np.arange(3))
    assert panel.eligible(2009).tolist() == [True, False, False]
    late = Panel(
        np.vstack([y, y[-12:]]),
        np.append(year, [2010] * 12),
        panel.sample_end,
        panel.published,
        panel.cluster,
    )
    assert late.eligible(2010).tolist() == [True, False, True]
    assert late.known_at(2010).n == 2
    assert not panel.eligible(2008).any()
