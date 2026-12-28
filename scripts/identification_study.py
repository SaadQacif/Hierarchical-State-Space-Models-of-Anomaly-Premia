"""How precisely the hyperparameters can be known at the dates of the real panel.

    python scripts/identification_study.py --panels 200

The information matrix is the covariance of the score at the truth, taken over panels drawn from
the model with the noise covariance known. The sample is what a forecaster holds in January 2015.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from anomdrift.metadata import signal_doc
from anomdrift.model import Filter, Hyper, run
from anomdrift.panel import blocks
from anomdrift.simulate import Design, block_noise, draw

NAMES = ("v_common", "v_cluster", "v_own", "gamma", "haircut_sample", "haircut_published")
STEPS = np.array([1e-5, 1e-5, 1e-5, 1e-4, 1e-3, 1e-3])
HALF_LIVES = {"none": np.inf, "50": 50.0, "20": 20.0, "7": 7.0}


def scores(label: str, panels: int) -> np.ndarray:
    design = Design.from_metadata(signal_doc())
    truth = np.array([0.05**2, 0.05**2, 0.07**2, np.log(2) / HALF_LIVES[label], 0.26, 0.58])
    noise = block_noise(design.cluster, 0.5, 0.05)
    known = design.published < 2015
    own = noise[np.ix_(known, known)]
    out = []
    for rep in range(panels):
        rng = np.random.default_rng([20261228, 300, list(HALF_LIVES).index(label), rep])
        panel, _ = draw(design, Hyper(*truth), 0.15, noise, rng)
        panel = panel.known_at(2015)
        data = blocks(panel)

        def value(x, panel=panel, data=data):
            return run(Filter(Hyper(*x), panel.cluster, own), data)

        row = []
        for k, step in enumerate(STEPS):
            up, down = truth.copy(), truth.copy()
            up[k] += step
            if truth[k] - step < 0:  # a one-sided derivative on the boundary, second order
                far = truth.copy()
                far[k] += 2 * step
                row.append((4 * value(up) - value(far) - 3 * value(truth)) / (2 * step))
                continue
            down[k] -= step
            row.append((value(up) - value(down)) / (2 * step))
        out.append(row)
    return np.array(out)


def summary(s: np.ndarray) -> dict:
    """Standard deviation bounds, first with v_common tied to v_cluster and then with it free."""
    tied = np.column_stack([s[:, 0] + s[:, 1], s[:, 2:]])
    out = {}
    for label, x, names in (("tied", tied, ("v_cluster", *NAMES[2:])), ("free", s, NAMES)):
        information = np.cov(x.T)
        inverse = np.linalg.inv(information)
        sd = np.sqrt(np.diag(inverse))
        out[label] = {
            "alone": dict(zip(names, 1 / np.sqrt(np.diag(information)), strict=True)),
            "adjusted": dict(zip(names, sd, strict=True)),
            "correlation": {
                "gamma, p": inverse[names.index("gamma"), -1] / (sd[names.index("gamma")] * sd[-1]),
                "s, p": inverse[-2, -1] / (sd[-2] * sd[-1]),
            },
        }
    z = s.mean(axis=0) / (s.std(axis=0, ddof=1) / np.sqrt(len(s)))
    out["score_z"] = dict(zip(NAMES, z, strict=True))
    out["panels"] = len(s)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--panels", type=int, default=200)
    parser.add_argument("--half-life", choices=HALF_LIVES)
    args = parser.parse_args()
    folder = Path("results/raw/identification")
    folder.mkdir(parents=True, exist_ok=True)
    for label in [args.half_life] if args.half_life else HALF_LIVES:
        np.save(folder / f"{label}.npy", scores(label, args.panels))
    found = {k: summary(np.load(p)) for k in HALF_LIVES if (p := folder / f"{k}.npy").exists()}
    Path("results/identification.json").write_text(
        json.dumps(found, indent=1, default=float) + "\n"
    )
    print(json.dumps(found, indent=1, default=float))


if __name__ == "__main__":
    main()
