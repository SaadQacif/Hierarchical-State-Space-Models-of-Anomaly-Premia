"""The data-generating processes and the null distribution of the drift test."""

from dataclasses import replace

import numpy as np
import pytest

from anomdrift.drift_test import _fill, drift_test, likelihood_ratio, null_model
from anomdrift.panel import Panel
from anomdrift.processes import PROCESSES, Process, _break, _path, _switch, generate
from anomdrift.simulate import Design, block_noise


def design(n: int = 24, last: int = 2010) -> Design:
    rng = np.random.default_rng(1)
    start = 1963 + rng.integers(0, 12, n)
    end = start + rng.integers(15, 25, n)
    return Design(start, end, end + 3, np.repeat(np.arange(n // 4), 4), 1963, last)


@pytest.mark.parametrize("name", PROCESSES)
def test_every_process_respects_the_design(name):
    d = design()
    panel = generate(PROCESSES[name], d, np.random.default_rng(2))
    listed = panel.year[:, None] >= d.start
    assert np.isnan(panel.y[~listed]).all()
    gaps = np.isnan(panel.y[listed]).mean()
    assert (gaps > 0.005) == bool(PROCESSES[name].missing)
    again = generate(PROCESSES[name], d, np.random.default_rng(2))
    np.testing.assert_array_equal(panel.y, again.y)


def test_noise_and_expected_returns_have_the_stated_moments():
    d = design(200, 2300)
    y = generate(Process("", haircuts=(0.0, 0.0)), d, np.random.default_rng(3)).y[-3000:]
    corr = np.corrcoef(y.T)
    same = d.cluster[:, None] == d.cluster
    np.fill_diagonal(corr, np.nan)
    assert np.var(y, axis=0).mean() == pytest.approx(1.0, abs=0.02)
    assert np.nanmean(corr[same]) == pytest.approx(0.5, abs=0.02)
    assert np.nanmean(corr[~same]) == pytest.approx(0.05, abs=0.02)


def test_paths_breaks_and_switches():
    rng = np.random.default_rng(4)
    path = _path(0.1, np.full(4000, np.log(2) / 5), 30, rng)
    assert path.std(axis=1) == pytest.approx(0.1, abs=0.006)
    assert np.mean(path[5] * path[10]) / 0.01 == pytest.approx(0.5, abs=0.05)
    broken = _break(np.zeros((40, 5000)), 0.1, 0.4, rng)
    assert np.mean(broken[-1] != 0) == pytest.approx(0.4, abs=0.03)
    assert np.all(np.sum(np.diff(broken, axis=0) != 0, axis=0) <= 1)
    state = _switch(100_000, 0.9, rng)
    assert state.mean() == pytest.approx(0.5, abs=0.02)
    assert np.mean(np.diff(state) != 0) == pytest.approx(0.1, abs=0.01)


def test_selected_anomalies_pass_the_hurdle():
    d = design()
    panel = generate(PROCESSES["selection"], d, np.random.default_rng(5))
    inside = (panel.year[:, None] >= d.start) & (panel.year[:, None] <= d.sample_end)
    y = np.where(inside, panel.y, np.nan)
    count = inside.sum(axis=0)
    assert np.all(np.nanmean(y, axis=0) * np.sqrt(count) > 1.96)


def test_missing_anomalies_are_drawn_given_the_month():
    """Completed months keep the covariance, and what was seen stays as it was."""
    cov = block_noise(np.array([0, 0, 1, 1]), 0.6, 0.2)
    rng = np.random.default_rng(6)
    full = rng.standard_normal((60_000, 4)) @ np.linalg.cholesky(cov).T
    shape = full.copy()
    shape[:30_000, 1:3] = np.nan
    shape[50_000:, :] = np.nan
    out = _fill(shape, cov, rng)
    seen = ~np.isnan(shape)
    np.testing.assert_array_equal(out[seen], full[seen])
    np.testing.assert_allclose(np.cov(out[:30_000].T), cov, atol=0.03)
    np.testing.assert_allclose(np.cov(out[50_000:].T), cov, atol=0.05)


def test_null_panels_keep_dates_level_and_noise():
    panel = generate(PROCESSES["common_shocks"], design(), np.random.default_rng(7))
    _, static, noise = likelihood_ratio(panel)
    model = null_model(panel.weighted(noise.weight), noise, static)
    draws = [model.draw(np.random.default_rng(k)) for k in range(20)]
    for draw in draws:
        np.testing.assert_array_equal(np.isnan(draw.y), np.isnan(panel.y))
    ratio = np.mean([np.nanvar(d.y, axis=0) for d in draws], axis=0) / np.nanvar(panel.y, axis=0)
    assert ratio.mean() == pytest.approx(1.0, abs=0.1)


def test_null_panels_carry_the_yearly_shocks():
    panel = generate(PROCESSES["constant"], design(), np.random.default_rng(7))
    _, static, noise = likelihood_ratio(panel)
    hyper = replace(static.hyper, shock=3.0)
    model = null_model(panel.weighted(noise.weight), noise, replace(static, hyper=hyper))
    gone = replace(model, static=replace(static, hyper=replace(hyper, shock=0.0)))

    def spread(source):
        out = []
        for k in range(20):
            y = source.draw(np.random.default_rng(k)).y.reshape(-1, 12, panel.n)
            with np.errstate(invalid="ignore"):
                out.append(np.nanvar(y.mean(axis=1), axis=0))
        return np.nanmean(out, axis=0)

    added = spread(model) - spread(gone)
    expected = np.diag(hyper.shock_covariance(noise.cov))
    assert added.mean() == pytest.approx(expected.mean(), rel=0.1)


def test_a_repeated_month_is_never_placed_twice_in_a_year():
    panel = generate(PROCESSES["constant"], design(), np.random.default_rng(8))
    from anomdrift.drift_test import _distinct

    rows = _distinct(panel.year, 700, np.random.default_rng(0)).reshape(-1, 12)
    assert all(np.unique(year).size == 12 for year in rows)


def test_drift_test_finds_strong_drift_and_little_else():
    d = design()
    strong = Process("", 5.0, True, sd_common=0.15, sd_own=0.25)
    lr, p, null = drift_test(
        generate(strong, d, np.random.default_rng(9)), 19, np.random.default_rng(0)
    )
    assert p == 0.05 and lr > null.max()
    assert isinstance(null, np.ndarray) and np.all(null >= 0)


def test_columns_keep_everything_aligned():
    panel = generate(PROCESSES["constant"], design(), np.random.default_rng(10))
    pick = np.array([5, 2])
    part = panel.columns(pick)
    assert isinstance(part, Panel)
    np.testing.assert_array_equal(part.y, panel.y[:, pick])
    np.testing.assert_array_equal(part.published, panel.published[pick])
