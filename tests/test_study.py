"""The evaluation of one period, on synthetic panels."""

import json

import numpy as np
import pytest

from anomdrift.baselines import HALF_LIVES
from anomdrift.processes import Process, generate
from anomdrift.simulate import Design
from anomdrift.study import PERIODS, choose_half_life, evaluate, summary


def design(n: int = 20) -> Design:
    rng = np.random.default_rng(1)
    start = 1963 + rng.integers(0, 8, n)
    end = start + rng.integers(12, 16, n)
    return Design(start, end, end + 2, np.repeat(np.arange(n // 4), 4), 1963, 2000)


@pytest.fixture(scope="module")
def strong():
    process = Process("", 5.0, True, sd_common=0.2, sd_own=0.4, haircuts=(0.0, 0.0))
    return generate(process, design(), np.random.default_rng(2))


def test_strong_drift_is_supported_against_every_rule(strong):
    found = summary(evaluate(strong, 1985, 2000, 5.0))
    assert found["H1"] is True and found["H2"] is True
    low, high = found["primary"]["set"][0]
    assert low < 1.0 < high
    assert found["H3"]["zero"] and found["H3"]["static, no haircuts"]
    assert found["yearly_error"]["drift"] == min(found["yearly_error"].values())
    assert found["drift_calibration"]["inside_90"] == pytest.approx(0.9, abs=0.02)
    json.dumps(found, default=float)


def test_later_hypotheses_are_not_reached_without_the_first():
    calm = generate(Process(""), design(), np.random.default_rng(3))
    found = summary(evaluate(calm, 1990, 2000, 10.0))
    assert found["H1"] is False
    assert found["H2"] == found["H3"] == "not reached"
    assert set(found["H3_p_values"]) == {
        "zero",
        "expanding mean",
        "publication-adjusted mean",
        "static, no haircuts",
        "discoveries",
        "static, discounted",
    }


def test_half_life_follows_the_drift(strong):
    best, average = choose_half_life(strong, 1988, 2000)
    assert set(average) == set(HALF_LIVES)
    assert best <= 7.0


def test_periods_follow_each_other_without_overlap():
    edges = [PERIODS[k] for k in ("development", "validation", "holdout")]
    assert all(a[1] + 1 == b[0] for a, b in zip(edges, edges[1:], strict=False))
