"""The planned procedure, start to finish, on seventeen data-generating processes.

    python scripts/process_study.py --panels 200 --workers 4
    python scripts/process_study.py --panels 200 --process selection --workers 8

Each panel has the 212 anomalies on their real dates. On 1 January of every year from 2015 to 2025
the noise and the hyperparameters are estimated again on what is known that day, and the months of
the year are then predicted and scored. The drift test of H4 is computed in January 2015 with one
null draw per panel, which is enough to measure its rejection rate over many panels (the
warp-speed method of Giacomini, Politis and White, 2013).

Panel r of every process is finished before panel r + 1 begins, and a stopped run continues where
it was, so results are balanced over processes at any time. Rows go to results/raw/processes.
"""

import argparse
import json
import os
import platform
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")  # one panel per core is faster than threads within a panel

import numpy as np  # noqa: E402
import scipy  # noqa: E402

from anomdrift.drift_test import likelihood_ratio, null_model  # noqa: E402
from anomdrift.fit import NestedFit, fit_nested  # noqa: E402
from anomdrift.forecast import real_time_scores  # noqa: E402
from anomdrift.metadata import signal_doc  # noqa: E402
from anomdrift.processes import PROCESSES, generate  # noqa: E402
from anomdrift.simulate import Design  # noqa: E402

FIRST, LAST, SEED = 2015, 2025, 20261229
FOLDER = Path("results/raw/processes")
FIELDS = (
    "count",
    "joint",
    "marginal",
    "squared_error",
    "cross",
    "square",
    "weight",
    "inside",
    "distance",
)
HYPERS = ("v_cluster", "v_own", "gamma", "haircut_sample", "haircut_published")


def replicate(name: str, rep: int) -> dict:
    began = time.perf_counter()
    design = Design.from_metadata(signal_doc(), last_year=LAST)
    seed = np.random.SeedSequence([SEED, list(PROCESSES).index(name), rep])
    data_seed, null_seed = seed.spawn(2)
    panel = generate(PROCESSES[name], design, np.random.default_rng(data_seed))
    fits: dict[int, NestedFit] = {}
    row: dict = {"process": name, "rep": rep}

    def nested(year, known, noise) -> NestedFit:
        if year not in fits:
            fits[year] = fit_nested(known, noise.cov, starts=(0.03,), previous=fits.get(year - 1))
            if year == FIRST:
                model = null_model(known, noise, fits[year].static)
                draw = model.draw(np.random.default_rng(null_seed))
                row["null_lr"] = likelihood_ratio(draw)[0]
                row["tail"], row["typical"] = noise.tail, noise.typical
        return fits[year]

    rules = {
        "static": lambda *a: nested(*a).static.hyper,
        "drift": lambda *a: nested(*a).drifting.hyper,
    }
    scores = real_time_scores(panel, rules, FIRST, LAST)
    row["lr"] = [fits[y].likelihood_ratio for y in sorted(fits)]
    row["converged"] = [fits[y].static.converged and fits[y].drifting.converged for y in fits]
    for rule in ("static", "drifting"):
        for key in HYPERS:
            row[f"{rule}_{key}"] = [getattr(getattr(f, rule).hyper, key) for f in fits.values()]
    for rule, values in scores.items():
        for field in FIELDS:
            row[f"{rule}_{field}"] = [float(f"{getattr(s, field):.8g}") for s in values]
    row["seconds"] = round(time.perf_counter() - began, 1)
    return row


def attempt(name: str, rep: int) -> dict:
    """A failure is a result: it is recorded and counted, never dropped."""
    try:
        return replicate(name, rep)
    except (np.linalg.LinAlgError, RuntimeError, ValueError) as error:
        return {"process": name, "rep": rep, "failure": f"{type(error).__name__}: {error}"}


def finished(name: str) -> set[int]:
    path = FOLDER / f"{name}.jsonl"
    if not path.exists():
        return set()
    return {json.loads(line)["rep"] for line in path.read_text().splitlines()}


def manifest(args: argparse.Namespace) -> dict:
    def git(*words: str) -> str:
        done = subprocess.run(["git", *words], capture_output=True, text=True, check=False)
        return done.stdout.strip()

    return {
        "command": f"python scripts/process_study.py --panels {args.panels}"
        + (f" --process {args.process}" if args.process else ""),
        "commit": git("rev-parse", "HEAD"),
        "uncommitted_changes": bool(git("status", "--porcelain", "--untracked-files=no")),
        "seed": SEED,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": f"{platform.system()} {platform.machine()}",
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--panels", type=int, default=200, help="panels per process")
    parser.add_argument("--process", choices=PROCESSES)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    FOLDER.mkdir(parents=True, exist_ok=True)
    with (FOLDER / "manifest.jsonl").open("a") as out:
        out.write(json.dumps(manifest(args)) + "\n")
    names = [args.process] if args.process else list(PROCESSES)
    done = {name: finished(name) for name in names}
    todo = [(n, r) for r in range(args.panels) for n in names if r not in done[n]]
    signal_doc()  # fetched once here, before the workers all ask for it
    print(f"{len(todo)} panels to run on {args.workers} workers", flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(attempt, *item) for item in todo]
        for k, job in enumerate(as_completed(jobs), 1):
            row = job.result()
            with (FOLDER / f"{row['process']}.jsonl").open("a") as out:
                out.write(json.dumps(row, default=float) + "\n")
            print(
                f"{k}/{len(todo)} {row['process']} {row['rep']} {row.get('seconds')}"
                f" {row.get('failure', '')}",
                flush=True,
            )


if __name__ == "__main__":
    main()
