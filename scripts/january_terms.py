"""Yearly terms of the slope with the revision of 1 January held until December.

    python scripts/january_terms.py

The registered terms let both forecasts learn within a year. Propositions 13 and 15 of
docs/theory.md ask for terms whose sign and size are not chosen during the year. This is the same
statistic with the forecasts of 1 January, from the stored hyperparameters. It was added after the
holdout run as a check and decides no hypothesis. The output is results/january_terms.json.
"""

import json
from pathlib import Path

import numpy as np
from scipy.stats import binom

from anomdrift.criterion import compress
from anomdrift.data import build, fetch, read_returns
from anomdrift.inference import group_inference
from anomdrift.metadata import signal_doc
from anomdrift.model import Filter, Hyper
from anomdrift.noise import estimate_noise
from anomdrift.panel import Panel
from anomdrift.study import PERIODS


def terms(panel: Panel, year: int, stored: dict) -> tuple[np.ndarray, np.ndarray]:
    """Cross and square terms of the months of ``year``, times the number of anomalies."""
    known = panel.known_at(year)
    noise = estimate_noise(known)
    known = known.weighted(noise.weight)
    history = compress(known, noise.cov)
    centre = {}
    for name in ("static", "drifting"):
        hyper = Hyper(**stored[name])
        filt = Filter(hyper, known.cluster, noise.cov)
        for k, past in enumerate(history):
            filt.condition(past.present, past.stage, past.mean, past.total(hyper))
            filt.next_year((history[k + 1].year if k + 1 < len(history) else year) - past.year)
        centre[name] = filt.predict(np.arange(known.n), np.full(known.n, 2))[0]
    move = centre["drifting"] - centre["static"]
    cross, square = [], []
    for y in panel.y[np.ix_(panel.year == year, panel.eligible(year))]:
        seen = np.flatnonzero(~np.isnan(y))
        weighted = np.linalg.solve(noise.cov[np.ix_(seen, seen)], move[seen])
        cross.append(float(weighted @ (y[seen] - centre["static"][seen])))
        square.append(float(weighted @ move[seen]))
    return np.array(cross), np.array(square)


def main() -> None:
    first, last = PERIODS["holdout"]
    panel = build(read_returns(fetch(), last), signal_doc(), last).panel
    stored = json.loads(Path("results/holdout.json").read_text())["hyperparameters"]
    years = range(first, last + 1)
    found = [terms(panel, year, stored[str(year)]) for year in years]
    cross, square = (np.concatenate(x) for x in zip(*found, strict=True))
    result = group_inference(cross, square, np.repeat(list(years), [len(a) for a, _ in found]))
    positive = sum(float(a.mean()) > 0.0 for a, _ in found)
    out = {
        "year": list(years),
        "a": [float(a.mean()) for a, _ in found],
        "b": [float(b.mean()) for _, b in found],
        "slope": result.confidence.estimate,
        "p_above_zero": result.above_zero,
        "set": [list(pair) for pair in result.confidence.intervals],
        "positive": positive,
        "sign_p": float(binom.sf(positive - 1, len(found), 0.5)),
    }
    Path("results/january_terms.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
