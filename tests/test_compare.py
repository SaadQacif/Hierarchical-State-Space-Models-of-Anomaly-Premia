import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from compare_holdout import differences  # noqa: E402


def test_numbers_may_round_and_verdicts_may_not_change():
    here = {"H1": True, "slope": 0.5, "set": [[0.1, 0.9]], "name": "drift"}
    close = {"H1": True, "slope": 0.5 * (1 + 1e-9), "set": [[0.1, 0.9]], "name": "drift"}
    assert 0.0 < max(d for _, d in differences(here, close)) < 1e-8
    for change in ({"H1": False}, {"name": "static"}, {"set": []}, {"slope": 0.6}):
        assert max(d for _, d in differences(here, here | change)) > 1e-2
    assert differences(here, {"H1": True}) == [(": other fields", math.inf)]
