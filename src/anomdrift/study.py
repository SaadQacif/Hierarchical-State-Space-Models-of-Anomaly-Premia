"""One evaluation period of the study, from a panel to the figures that are reported.

The same function serves the development, validation and holdout periods and synthetic panels.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from anomdrift.baselines import (
    HALF_LIVES,
    Models,
    YearlyErrors,
    discounted,
    holm,
    simple_rules,
    yearly_errors,
)
from anomdrift.forecast import Score, real_time_scores
from anomdrift.inference import (
    SlopeInference,
    bootstrap_inference,
    group_inference,
    group_test,
    resampling_weights,
)
from anomdrift.panel import Panel

PERIODS = {"development": (1990, 2009), "validation": (2010, 2014), "holdout": (2015, 2025)}
TAIL, BLOCK, DRAWS, SEED = 0.025, 6, 9999, 20150101


@dataclass(frozen=True)
class Evaluation:
    models: Models
    scores: dict[str, list[Score]]
    errors: YearlyErrors


def choose_half_life(panel: Panel, first_year: int, last_year: int) -> tuple[float, dict]:
    """The half-life of the discounted rule with the lowest average yearly error."""
    rules = {str(h): discounted(h) for h in HALF_LIVES}
    errors = yearly_errors(panel, rules, first_year, last_year)
    average = {h: float(errors.error[str(h)].mean()) for h in HALF_LIVES}
    return min(average, key=average.__getitem__), average


def evaluate(panel: Panel, first_year: int, last_year: int, half_life: float) -> Evaluation:
    """Monthly scores of the two models and yearly errors of all rules."""
    models = Models()
    rules = {
        "static": lambda *a: models.fit(*a).static.hyper,
        "drift": lambda *a: models.fit(*a).drifting.hyper,
    }
    scores = real_time_scores(panel, rules, first_year, last_year)
    every = {"drift": models.drift, "static": models.static, **simple_rules(half_life)}
    return Evaluation(models, scores, yearly_errors(panel, every, first_year, last_year))


def _show(found: SlopeInference) -> dict:
    return {
        "slope": found.confidence.estimate,
        "p_above_zero": found.above_zero,
        "p_above_half": found.above_half,
        "set": [list(pair) for pair in found.confidence.intervals],
    }


def summary(result: Evaluation) -> dict:
    """H1, H2 and H3 in their fixed order, with the secondary figures beside them."""
    drift, static = result.scores["drift"], result.scores["static"]
    count = np.array([s.count for s in drift], dtype=float)
    cross = count * np.array([s.cross for s in drift])
    square = count * np.array([s.square for s in drift])
    weight = np.array([s.weight for s in drift])
    year = np.array([s.year for s in drift])

    def difference(field: str) -> np.ndarray:
        return np.array([getattr(a, field) for a in drift]) - np.array(
            [getattr(b, field) for b in static]
        )

    gammas = {y: f.drifting.hyper.gamma for y, f in result.models.fits.items()}
    moves = bool(square.sum() > 1e-8)  # the forecasts coincide if every estimated rate is zero
    out: dict = {"months": len(drift), "gamma": gammas, "forecasts_differ": moves}
    if moves:
        resampling = resampling_weights(
            len(drift), "moving", BLOCK, DRAWS, np.random.default_rng(SEED)
        )
        primary = group_inference(cross, square, year)
        out["primary"] = _show(primary)
        out["bootstrap"] = _show(bootstrap_inference(cross, square, resampling))
        out["weighted"] = _show(group_inference(cross * weight, square * weight, year))
        first, second = primary.above_zero < TAIL, primary.above_half < TAIL
    else:
        first = second = False
    errors = result.errors
    raw = {
        name: group_test(errors.error[name] - errors.error["drift"], errors.years)
        for name in errors.error
        if name not in ("drift", "static")
    }
    adjusted = holm(raw)
    out["yearly_error"] = {name: float(e.mean()) for name, e in errors.error.items()}
    out["H3_p_values"] = {name: {"raw": raw[name], "holm": adjusted[name]} for name in raw}
    out["H1"] = bool(first)
    out["H2"] = bool(second) if first else "not reached"
    reached = first and second
    out["H3"] = {n: bool(p < TAIL) for n, p in adjusted.items()} if reached else "not reached"
    for field in ("joint", "marginal", "squared_error"):
        gap = difference(field)
        out[f"{field}_difference"] = {
            "mean": float(gap.mean()),
            "p_above_zero": group_test(gap, year),
        }
    for name, values in result.scores.items():
        out[f"{name}_calibration"] = {
            "inside_90": float(np.average([s.inside for s in values], weights=count)),
            "distance": float(np.average([s.distance for s in values], weights=count)),
        }
    return out
