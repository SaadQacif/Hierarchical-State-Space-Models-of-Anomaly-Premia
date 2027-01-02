import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from calibrated_size import (  # noqa: E402
    BLOCK,
    HIDING,
    REACH,
    gradual_loading,
    nearby_months,
    seed,
    worst_years,
)
from size_report import holds, population, rate  # noqa: E402

from anomdrift.model import Hyper  # noqa: E402
from anomdrift.panel import Panel  # noqa: E402


def test_months_come_in_blocks_from_the_years_around():
    year = np.repeat(np.arange(1963, 2026), 12)
    known = year[year <= 2009]
    rows = nearby_months(year, known, np.random.default_rng(0))
    for y in np.unique(year):
        mine = rows[year == y]
        centre = y if y <= 2009 else y - 16
        assert np.all(np.abs(known[mine] - centre) <= REACH)
        assert np.unique(mine).size == 12
        assert np.all(np.diff(mine.reshape(-1, BLOCK), axis=1) == 1)


def test_rates_have_exact_intervals():
    assert np.isclose(rate(0, 40)[2], 1.0 - 0.025 ** (1 / 40))
    assert np.isclose(rate(20, 20)[1], 0.025 ** (1 / 20))


def test_hidden_years_are_whole_and_the_worst():
    rng = np.random.default_rng(1)
    row = np.repeat(np.arange(40), 12)
    noise = rng.standard_normal((480, 300))
    hidden = worst_years(noise, row, rng).reshape(40, 12, 300)
    assert np.all(hidden.all(axis=1) == hidden.any(axis=1))
    gone = hidden.any(axis=1)
    mean = noise.reshape(40, 12, 300).mean(axis=1)
    hiding = gone.any(axis=0)
    assert abs(hiding.mean() - HIDING) < 0.1
    for j in np.flatnonzero(hiding):
        assert gone[:, j].sum() == 2
        assert mean[gone[:, j], j].max() < mean[~gone[:, j], j].min()


def test_a_gradual_decline_runs_from_one_to_the_last_loading():
    year = np.repeat(np.arange(1990, 2021), 12)
    ends, published = np.array([1995, 2000]), np.array([2000, 2001])
    panel = Panel(np.zeros((year.size, 2)), year, ends, published, np.zeros(2, dtype=int))
    hyper = Hyper(0.0, 0.0, 0.01, haircut_sample=0.1, haircut_published=0.4)
    loading = gradual_loading(panel, hyper)[::12]
    years = np.unique(year)
    assert np.allclose(loading[years <= 1995, 0], 1.0)
    assert np.allclose(loading[years >= 2010, 0], 0.6)
    assert np.allclose(np.diff(loading[(years >= 1995) & (years <= 2010), 0]), -0.4 / 15)


def test_worlds_with_moving_conditions_share_their_numbers():
    assert seed("moving conditions", 3) == seed("moving conditions, hidden years", 3)
    assert seed("moving conditions", 3) != seed("random months", 3) != seed("random months", 4)


def test_the_population_slope_and_its_error():
    rng = np.random.default_rng(2)
    b = rng.gamma(4.0, 1.0, (400, 500))
    a = 0.3 * b + rng.standard_normal(b.shape)
    found = [
        population([{"a": x, "b": y} for x, y in zip(*p, strict=True)])
        for p in zip(a, b, strict=True)
    ]
    slope, error = np.array(found).T
    assert abs(slope.mean() - 0.3) < 4 * slope.std() / 20
    assert np.isclose(slope.std(), error.mean(), rtol=0.1)


def test_a_panel_without_revisions_excludes_no_slope():
    assert holds({"differ": False}, 5.0)
    assert holds({"set": [[-1.0, 0.2], [0.9, 3.0]]}, 1.0)
    assert not holds({"set": [[-1.0, 0.2], [0.9, 3.0]]}, 0.5)
