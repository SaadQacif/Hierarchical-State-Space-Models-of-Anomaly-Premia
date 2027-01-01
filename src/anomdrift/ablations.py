"""Versions of the comparison that change one element of the model at a time.

They are descriptive. Each reports the drifting against the static model within the same version,
so that a reader can see which element the main result depends on.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from anomdrift.baselines import Models, yearly_errors
from anomdrift.criterion import compress
from anomdrift.fit import Variant
from anomdrift.forecast import real_time_scores
from anomdrift.inference import group_inference
from anomdrift.model import Filter, Hyper
from anomdrift.noise import Noise, estimate_noise
from anomdrift.panel import POST_PUBLICATION, Panel

SHORTEST = 3  # years with data on each side of a break
NO_BREAK = 0.5  # prior probability


def diagonal_noise(known: Panel) -> Noise:
    """The estimated noise with every correlation set to zero."""
    noise = estimate_noise(known)
    return replace(noise, cov=np.diag(np.diag(noise.cov)))


def sample_noise(known: Panel) -> Noise:
    """The estimated noise with no share of variance set aside for single anomalies."""
    return estimate_noise(known, share=0.0)


@dataclass(frozen=True)
class Ablation:
    variant: Variant = Variant()
    noise_model: Callable[[Panel], Noise] = estimate_noise


ABLATIONS = {
    "as in the study": Ablation(),
    "no category term": Ablation(Variant(common="alone")),
    "no market-wide variance": Ablation(Variant(common="zero")),
    "free market-wide variance": Ablation(Variant(common="free")),
    "no haircuts": Ablation(Variant(haircut=False)),
    "no yearly shocks": Ablation(Variant(shock=False)),
    "random walk": Ablation(Variant(walk=True)),
    "no specific share": Ablation(noise_model=sample_noise),
    "neither shocks nor share": Ablation(Variant(shock=False), sample_noise),
    "uncorrelated noise": Ablation(noise_model=diagonal_noise),
}


def after_breaks(hyper: Hyper, known: Panel, noise: np.ndarray) -> np.ndarray:
    """Forecasts of the static model averaged over the date of one break common to all anomalies.

    At a break every deviation from the overall mean is drawn again from the prior. The prior
    gives probability one half to no break and shares the rest evenly over the years that leave
    at least three years with data on each side. The dates are weighted by their posterior
    probability given the hyperparameters.
    """
    past = compress(known, noise)
    everyone = np.arange(known.n)
    stage = np.full(known.n, POST_PUBLICATION)
    dates = range(SHORTEST, len(past) - SHORTEST + 1)
    log_prior: dict[int | None, float] = {None: float(np.log(NO_BREAK))}
    log_prior |= {k: float(np.log((1.0 - NO_BREAK) / len(dates))) for k in dates}
    weight, forecast = [], []
    for date, prior in log_prior.items():
        filt = Filter(hyper.static(), known.cluster, noise)
        level = prior
        for k, block in enumerate(past):
            if k == date:
                filt.state.mean[1:] = 0.0
                filt.state.cov[0, 1:] = filt.state.cov[1:, 0] = 0.0
                filt.state.cov[1:, 1:] = filt.v
            level += filt.condition(block.present, block.stage, block.mean, block.total(hyper))
        weight.append(level)
        forecast.append(filt.predict(everyone, stage)[0])
    share = np.exp(np.array(weight) - max(weight))
    return share / share.sum() @ np.array(forecast)


def compare(panel: Panel, ablation: Ablation, first_year: int, last_year: int) -> dict:
    """Slope of the primary test and yearly errors of both models within one version."""
    models = Models(ablation.variant)
    scores = real_time_scores(
        panel,
        {
            "static": lambda *a: models.fit(*a).static.hyper,
            "drift": lambda *a: models.fit(*a).drifting.hyper,
        },
        first_year,
        last_year,
        noise_model=ablation.noise_model,
    )
    rules = {"static": models.static, "drift": models.drift}
    if ablation == Ablation():
        rules["static after a break"] = lambda year, known, noise: after_breaks(
            models.fit(year, known, noise).static.hyper, known, noise.cov
        )
    errors = yearly_errors(panel, rules, first_year, last_year, ablation.noise_model).error
    drift = scores["drift"]
    count = np.array([s.count for s in drift], dtype=float)
    cross = count * np.array([s.cross for s in drift])
    square = count * np.array([s.square for s in drift])
    out: dict = {
        "gamma": {y: f.drifting.hyper.gamma for y, f in models.fits.items()},
        "yearly_error": {name: float(e.mean()) for name, e in errors.items()},
        "distance": float(np.average([s.distance for s in drift], weights=count)),
        "inside_90": float(np.average([s.inside for s in drift], weights=count)),
        "slope": None,
    }
    if square.sum() > 1e-8:
        found = group_inference(cross, square, np.array([s.year for s in drift]))
        out["slope"] = found.confidence.estimate
        out["set"] = [list(pair) for pair in found.confidence.intervals]
        out["p_above_zero"] = found.above_zero
    return out
