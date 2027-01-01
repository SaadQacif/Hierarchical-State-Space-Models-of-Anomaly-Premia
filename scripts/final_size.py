"""Size and coverage of the yearly t test for the frozen model with its parameters held fixed.

    python scripts/final_size.py --workers 4

The filter, the yearly shocks, the noise covariance with its specific share, the weights of months
and the evaluation are those of the study. The parameters are the static and the drifting fit to
the returns up to December 2009 and are the same in every panel, as is the covariance. The drifting
forecaster therefore revises in every panel, also where expected returns are constant, and the test
always has something to judge. In calibrated_size.py everything is estimated again, and in many
panels without drift the two forecasts then coincide. The worlds are its two worlds without drift
and a third in which expected returns drift at the fitted rate and the true slope is one.

Panels 0 to 199 of each world measure the rate of support and the coverage. Their population slope
comes from separate panels, numbered from 200 on: 400 in each world without drift, where the slope
has to be estimated, and 200 in each with drift.

The simulation was added after the holdout run and changes nothing in it. No return after 2009 is
used. Rows go to results/raw/size_fixed, and a stopped run continues where it was.
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from calibrated_size import world_panel
from calibrated_study import FIRST, LAST, SEED, source

from anomdrift.forecast import real_time_scores
from anomdrift.inference import group_inference
from anomdrift.noise import Noise, _quadratics, _tail_index, month_weight
from anomdrift.panel import Panel

FOLDER = Path("results/raw/size_fixed")
EVALUATED = 200
PANELS = {
    "model noise": EVALUATED + 400,
    "random months": EVALUATED + 400,
    "moving conditions": EVALUATED + 400,
    "model noise, drift": EVALUATED + 200,
    "random months, drift": EVALUATED + 200,
}
WORLDS = tuple(PANELS)


def replicate(world: str, rep: int) -> dict:
    model, truths = source()
    static, drifting = truths["constant"], truths["estimated"]
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 200 + WORLDS.index(world), rep]))
    panel = world_panel(model, drifting if world.endswith("drift") else static, rng, world)

    def known_noise(known: Panel) -> Noise:
        """The covariance behind the panel, with the tail and the weights estimated.

        The typical size of a month enters the densities and not the slope, and is left at one.
        """
        at = panel.eligible(int(known.year[-1]) + 1)
        cov = model.noise[np.ix_(at, at)]
        quadratic, count, _ = _quadratics(known, cov)
        tail = _tail_index(quadratic, count)
        weight = np.where(count > 0, month_weight(quadratic, count, tail), 1.0)
        return Noise(cov, weight, 1.0, tail)

    rules = {"static": lambda *_: static, "drift": lambda *_: drifting}
    drift = real_time_scores(panel, rules, FIRST, LAST, noise_model=known_noise)["drift"]
    count = np.array([s.count for s in drift], dtype=float)
    cross = count * np.array([s.cross for s in drift])
    square = count * np.array([s.square for s in drift])
    found = group_inference(cross, square, np.array([s.year for s in drift]))
    return {
        "world": world,
        "rep": rep,
        "a": float(cross.sum()),
        "b": float(square.sum()),
        "slope": found.confidence.estimate,
        "p_above_zero": found.above_zero,
        "p_above_half": found.above_half,
        "set": [list(pair) for pair in found.confidence.intervals],
        "positive_months": int(np.sum(cross > 0.0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    FOLDER.mkdir(parents=True, exist_ok=True)
    path = FOLDER / "rows.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    done = {(row["world"], row["rep"]) for row in rows}
    jobs = [(w, rep) for rep in range(max(PANELS.values())) for w in WORLDS if rep < PANELS[w]]
    with ProcessPoolExecutor(args.workers) as pool, path.open("a") as out:
        for future in as_completed([pool.submit(replicate, *j) for j in jobs if j not in done]):
            out.write(json.dumps(future.result()) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
