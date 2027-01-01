import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from calibrated_size import BLOCK, REACH, nearby_months  # noqa: E402
from size_report import rate  # noqa: E402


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
