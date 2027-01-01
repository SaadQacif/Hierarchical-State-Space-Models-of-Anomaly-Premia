"""Size and power of the planned tests on panels that resemble the returns of 1963 to 2009.

    python scripts/calibrated_study.py --panels 60 --workers 4

The static and the drifting model are fitted to all returns up to December 2009. Panels then run
from 1963 to 2025 on the dates of the real anomalies, and the months after 2009 repeat the
coverage of 2009. Residual months, their sizes, the correlation across anomalies and the yearly
shocks are those of the real returns. Expected returns are constant in half of the panels. In the
others they drift, at the estimated rate or with a half-life of a hundred years. The evaluation
is the one planned for 2015 to 2025. No return after 2009 is used.

Rows go to results/raw/calibrated, and a stopped run continues where it was.
"""

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from functools import cache
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import numpy as np  # noqa: E402

from anomdrift.data import build, fetch, read_returns  # noqa: E402
from anomdrift.drift_test import NullModel, likelihood_ratio, null_model  # noqa: E402
from anomdrift.fit import NestedFit, fit_nested  # noqa: E402
from anomdrift.forecast import real_time_scores  # noqa: E402
from anomdrift.inference import group_inference  # noqa: E402
from anomdrift.metadata import signal_doc  # noqa: E402
from anomdrift.model import Hyper  # noqa: E402
from anomdrift.noise import estimate_noise  # noqa: E402
from anomdrift.panel import Panel  # noqa: E402

KNOWN, FIRST, LAST, SEED = 2009, 2015, 2025, 20270101
FOLDER = Path("results/raw/calibrated")
TRUTHS = ("constant", "estimated", "slow")
ORDER = ("constant", "estimated", "constant", "slow")


@cache
def source() -> tuple[NullModel, dict[str, Hyper]]:
    """What panels are drawn from, and the hyperparameters behind each truth."""
    panel = build(read_returns(fetch(), KNOWN), signal_doc(), KNOWN).panel
    noise = estimate_noise(panel)
    weighted = panel.weighted(noise.weight)
    nested = fit_nested(weighted, noise.cov)
    model = null_model(weighted, noise, nested.static)
    last = np.isfinite(panel.y[panel.year == KNOWN]).any(axis=0)
    added = np.repeat(np.arange(KNOWN + 1, LAST + 1), 12)
    longer = Panel(
        np.vstack([panel.y, np.where(last, 0.0, np.nan) * np.ones((added.size, 1))]),
        np.append(panel.year, added),
        panel.sample_end,
        panel.published,
        panel.cluster,
    )
    truths = {
        "constant": nested.static.hyper,
        "estimated": nested.drifting.hyper,
        "slow": replace(nested.drifting.hyper, gamma=float(np.log(2.0) / 100.0)),
    }
    return replace(model, panel=longer), truths


def replicate(truth: str, rep: int) -> dict:
    began = time.perf_counter()
    model, truths = source()
    data_seed, null_seed = np.random.SeedSequence([SEED, TRUTHS.index(truth), rep]).spawn(2)
    panel = model.draw(np.random.default_rng(data_seed), truths[truth])
    fits: dict[int, NestedFit] = {}
    row: dict = {"truth": truth, "rep": rep}

    def nested(year, known, noise) -> NestedFit:
        if year not in fits:
            fits[year] = fit_nested(known, noise.cov, starts=(0.03,), previous=fits.get(year - 1))
            if year == FIRST:
                draw = null_model(known, noise, fits[year].static).draw(
                    np.random.default_rng(null_seed)
                )
                row["lr"], row["null_lr"] = (
                    fits[year].likelihood_ratio,
                    likelihood_ratio(draw)[0],
                )
        return fits[year]

    rules = {
        "static": lambda *a: nested(*a).static.hyper,
        "drift": lambda *a: nested(*a).drifting.hyper,
    }
    scores = real_time_scores(panel, rules, FIRST, LAST)
    for rule, values in scores.items():
        row[f"{rule}_distance"] = float(np.mean([s.distance for s in values]))
        row[f"{rule}_inside"] = float(np.mean([s.inside for s in values]))
        row[f"{rule}_squared_error"] = float(np.mean([s.squared_error for s in values]))
    drift = scores["drift"]
    count = np.array([s.count for s in drift], dtype=float)
    cross = count * np.array([s.cross for s in drift])
    square = count * np.array([s.square for s in drift])
    row["gamma"] = [f.drifting.hyper.gamma for f in fits.values()]
    row["converged"] = all(f.static.converged and f.drifting.converged for f in fits.values())
    row["differ"] = bool(square.sum() > 1e-8)
    if row["differ"]:
        found = group_inference(cross, square, np.array([s.year for s in drift]))
        row["slope"] = found.confidence.estimate
        row["p_above_zero"], row["p_above_half"] = found.above_zero, found.above_half
        row["set"] = [list(pair) for pair in found.confidence.intervals]
    row["seconds"] = round(time.perf_counter() - began, 1)
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--panels", type=int, default=60, help="panels in all")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    FOLDER.mkdir(parents=True, exist_ok=True)
    path = FOLDER / "rows.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    done = {(row["truth"], row["rep"]) for row in rows}
    jobs, used = [], dict.fromkeys(TRUTHS, 0)
    for k in range(args.panels):
        truth = ORDER[k % len(ORDER)]
        jobs.append((truth, used[truth]))
        used[truth] += 1
    todo = [job for job in jobs if job not in done]
    with ProcessPoolExecutor(args.workers) as pool, path.open("a") as out:
        for future in as_completed([pool.submit(replicate, *job) for job in todo]):
            row = future.result()
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(row["truth"], row["rep"], row["seconds"], flush=True)


if __name__ == "__main__":
    main()
