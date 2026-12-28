"""Recovery and power study on synthetic panels with the dimensions of the real one.

    python scripts/simulation_study.py --cell drift20 --first 0 --count 25

Each replication draws a panel, estimates hyperparameters on what a forecaster holds in January
2015 and scores 2015 to 2025 month by month. Rows go to results/raw, one file per call.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from anomdrift.fit import fit
from anomdrift.forecast import real_time_scores
from anomdrift.metadata import signal_doc
from anomdrift.model import Hyper
from anomdrift.noise import estimate_noise
from anomdrift.simulate import Design, block_noise, draw

MU, SD_CLUSTER, SD_OWN = 0.15, 0.05, 0.07
HAIRCUT_SAMPLE, HAIRCUT_PUBLISHED = 0.26, 0.58
WITHIN, ACROSS = 0.5, 0.05
FIRST, LAST = 2015, 2025
CELLS = {  # half-life in years, tail degrees of freedom, whether the month sets the scale, stream
    "static": (np.inf, None, True, 0),
    "drift50": (50.0, None, True, 1),
    "drift20": (20.0, None, True, 2),
    "drift7": (7.0, None, True, 3),
    "static_t5": (np.inf, 5.0, True, 4),
    "drift20_t5": (20.0, 5.0, True, 5),
    "static_own5": (np.inf, 5.0, False, 6),
    "drift20_own5": (20.0, 5.0, False, 7),
}


def truth(cell: str) -> Hyper:
    gamma = np.log(2.0) / CELLS[cell][0]
    v = SD_CLUSTER**2
    return Hyper(v, v, SD_OWN**2, gamma, HAIRCUT_SAMPLE, HAIRCUT_PUBLISHED)


def replicate(cell: str, rep: int, design: Design) -> dict:
    _, tail, common, stream = CELLS[cell]
    rng = np.random.default_rng(np.random.SeedSequence([20261228, stream, rep]))
    hyper = truth(cell)
    noise = block_noise(design.cluster, WITHIN, ACROSS)
    panel, _ = draw(design, hyper, MU, noise, rng, tail, common)
    known = panel.known_at(FIRST)
    noise_now = estimate_noise(known)
    known, estimate = known.weighted(noise_now.weight), noise_now.cov
    static = fit(known, estimate, drift=False)
    moving = fit(known, estimate, drift=True, starts=(0.1,))
    rules = {
        "drift": lambda *_: moving.hyper,
        "static": lambda *_: static.hyper,
        "oracle_drift": lambda *_: hyper,
        "oracle_static": lambda *_: hyper.static(),
    }
    scores = real_time_scores(panel, rules, FIRST, LAST)
    row = {
        "cell": cell,
        "rep": rep,
        "converged": bool(static.converged and moving.converged),
        "lr": 2.0 * (moving.log_likelihood - static.log_likelihood),
        "gamma": moving.hyper.gamma,
        "v_cluster": moving.hyper.v_cluster,
        "v_own": moving.hyper.v_own,
        "haircut_sample": moving.hyper.haircut_sample,
        "haircut_published": moving.hyper.haircut_published,
    }
    for name, values in scores.items():
        for field in ("joint", "marginal", "squared_error", "cross", "square", "weight"):
            row[f"{name}_{field}"] = [getattr(s, field) for s in values]
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell", choices=CELLS, required=True)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--count", type=int, default=25)
    args = parser.parse_args()
    design = Design.from_metadata(signal_doc(), last_year=LAST)
    folder = Path("results/raw/simulation")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{args.cell}_{args.first:04d}.jsonl"
    done = len(path.read_text().splitlines()) if path.exists() else 0
    with path.open("a") as out:
        for rep in range(args.first + done, args.first + args.count):
            out.write(json.dumps(replicate(args.cell, rep, design), default=float) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
