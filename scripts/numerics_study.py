"""Optimiser and filter checks at the full size of the panel.

    python scripts/numerics_study.py --panels 4

For the optimiser, each panel is fitted from several drift rates and the optimum is compared with
a profile of the criterion, which reaches it by another route. For the filter, the fast recursion
is compared with a square-root filter over ordinary and extreme hyperparameters.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from simulation_study import ACROSS, CELLS, MU, WITHIN, truth

from anomdrift.fit import drift_profile, fit_nested
from anomdrift.metadata import signal_doc
from anomdrift.model import Filter, Hyper, run
from anomdrift.noise import estimate_noise
from anomdrift.panel import blocks
from anomdrift.reference import square_root_run
from anomdrift.simulate import Design, block_noise, draw

STARTS = (0.001, 0.01, 0.03, 0.1, 0.3, 1.0)
GRID = np.array([0.0, 0.002, 0.005, 0.01, 0.02, 0.035, 0.05, 0.07, 0.1, 0.2, 0.5, 1.0, 3.0])
HYPERS = {
    "centre": Hyper(0.0025, 0.0025, 0.0049, 0.035, 0.26, 0.58),
    "no drift": Hyper(0.0025, 0.0025, 0.0049, 0.0, 0.26, 0.58),
    "drift of 1e-10": Hyper(0.0025, 0.0025, 0.0049, 1e-10, 0.26, 0.58),
    "largest drift": Hyper(0.0025, 0.0025, 0.0049, 3.0, 0.26, 0.58),
    "largest variances": Hyper(0.25, 0.25, 0.25, 0.035, 0.26, 0.58),
    "variances of 1e-12": Hyper(1e-12, 1e-12, 1e-12, 0.035, 0.26, 0.58),
    "loadings of zero": Hyper(0.0025, 0.0025, 0.0049, 0.035, 1.0, 1.0),
}


def synthetic(cell: str, rep: int, design: Design):
    _, tail, common, stream = CELLS[cell]
    rng = np.random.default_rng([20261228, 400, stream, rep])
    noise = block_noise(design.cluster, WITHIN, ACROSS)
    panel, _ = draw(design, truth(cell), MU, noise, rng, tail, common)
    known = panel.known_at(2015)
    found = estimate_noise(known)
    return known.weighted(found.weight), found.cov


def optimiser(panel, cov) -> dict:
    fits = [fit_nested(panel, cov, starts=(s,)) for s in STARTS]
    values = np.array([f.drifting.log_likelihood for f in fits])
    usual = fit_nested(panel, cov, starts=(0.1,))
    rate = usual.drifting.hyper.gamma
    rates = np.sort(np.append(GRID, rate))
    profile = drift_profile(panel, cov, rates)
    top = max(values.max(), usual.drifting.log_likelihood)
    inside = rates[profile > profile.max() - 1.92]
    return {
        "gamma": rate,
        "gamma_range": [
            min(f.drifting.hyper.gamma for f in fits),
            max(f.drifting.hyper.gamma for f in fits),
        ],
        "shortfall_of_single_start": float(top - usual.drifting.log_likelihood),
        "spread_over_starts": float(values.max() - values.min()),
        "profile_above_optimum": float(profile.max() - usual.drifting.log_likelihood),
        "static_shortfall": float(
            max(f.static.log_likelihood for f in fits) - usual.static.log_likelihood
        ),
        "converged": bool(all(f.drifting.converged and f.static.converged for f in fits)),
        "largest_slope": max(f.drifting.slope for f in fits),
        "profile_maxima": int(
            np.sum(np.diff(np.sign(np.diff(np.r_[-np.inf, profile, -np.inf]))) < 0)
        ),
        "rates": rates.tolist(),
        "profile": (profile - profile.max()).tolist(),
        "within_1.92": [float(inside.min()), float(inside.max())],
    }


def filters(panel, cov) -> dict:
    out = {}
    data = blocks(panel)
    for label, hyper in HYPERS.items():
        fast = Filter(hyper, panel.cluster, cov)
        value = run(fast, data)
        reference, mean, root = square_root_run(hyper, panel, cov)
        # The monthly filter also counts the density of deviations from yearly averages, which
        # does not depend on the hyperparameters, so differences are compared.
        out[label] = {
            "fast": value,
            "reference": reference,
            "root": root,
            "mean": mean,
            "state": fast,
        }
    base = out["centre"]
    report = {}
    for label, r in out.items():
        cov_fast, mean_fast = r["state"].state.cov, r["state"].state.mean
        report[label] = {
            "criterion": abs((r["fast"] - base["fast"]) - (r["reference"] - base["reference"])),
            "mean": float(np.max(np.abs(mean_fast - r["mean"]))),
            "covariance": float(np.linalg.norm(cov_fast - r["root"]) / np.linalg.norm(r["root"])),
            "smallest_eigenvalue": float(np.linalg.eigvalsh(cov_fast)[0]),
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--panels", type=int, default=4)
    args = parser.parse_args()
    design = Design.from_metadata(signal_doc())
    record: dict[str, list | dict] = {"optimiser": []}
    path = Path("results/numerics.json")
    for cell in ("static_t5", "drift20_t5"):
        for rep in range(args.panels):
            panel, cov = synthetic(cell, rep, design)
            if "filter" not in record:
                record["filter"] = {
                    "anomalies": panel.n,
                    "months": len(panel.year),
                    "noise_condition": float(np.linalg.cond(cov)),
                    "cases": filters(panel, cov),
                }
                print(json.dumps(record["filter"], indent=1), flush=True)
            row = {"cell": cell, "rep": rep, **optimiser(panel, cov)}
            print({k: v for k, v in row.items() if k not in ("rates", "profile")}, flush=True)
            record["optimiser"].append(row)
            path.write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
