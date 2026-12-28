"""Summarise results/raw/simulation into results/simulation.md and results/simulation.json."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from anomdrift.inference import bootstrap_inference, group_inference, group_test, resampling_weights
from anomdrift.metadata import signal_doc
from anomdrift.model import Hyper, prior_covariance
from anomdrift.simulate import Design, block_noise
from anomdrift.theory import expected_gain, modes

ORDER = {
    "static": "none",
    "drift50": "50 years",
    "drift20": "20 years",
    "drift7": "7 years",
    "static_t5": "none, turbulent months",
    "drift20_t5": "20 years, turbulent months",
    "static_own5": "none, heavy tails by anomaly",
    "drift20_own5": "20 years, heavy tails by anomaly",
}
HALF_LIFE = {"drift50": 50.0, "drift20": 20.0, "drift7": 7.0}
HALF_LIFE |= {"drift20_t5": 20.0, "drift20_own5": 20.0}
TRUTH = {"v_cluster": 0.05, "v_own": 0.07, "haircut_sample": 0.26, "haircut_published": 0.58}
YEARS = np.arange(2015, 2026)
TAIL, BLOCK, DRAWS = 0.025, 6, 1999


def load() -> dict[str, list[dict]]:
    out = defaultdict(dict)
    for path in sorted(Path("results/raw/simulation").glob("*.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            out[row["cell"]][row["rep"]] = row
    return {cell: [rows[r] for r in sorted(rows)] for cell, rows in out.items()}


def share(hits: np.ndarray) -> str:
    p, n = hits.mean(), hits.size
    z = 1.96
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return f"{p:.2f} [{max(centre - half, 0):.2f}, {min(centre + half, 1):.2f}]"


def standard_error(x: np.ndarray) -> float:
    return float(x.std(ddof=1) / np.sqrt(x.size))


def difference(row: dict, field: str, a: str = "drift", b: str = "static") -> np.ndarray:
    return np.array(row[f"{a}_{field}"]) - np.array(row[f"{b}_{field}"])


def main() -> None:
    cells = load()
    rng = np.random.default_rng(20261228)
    critical = np.quantile([r["lr"] for r in cells["static"]], 0.95)
    recovery, power, record = [], [], {"lr_critical_95": critical}
    design = Design.from_metadata(signal_doc())
    eligible = (design.published[:, None] < YEARS) & (design.start[:, None] + 5 <= YEARS)
    counts = np.repeat(eligible.sum(axis=0), 12)
    group = np.repeat(YEARS, 12)
    resampling = resampling_weights(group.size, "moving", BLOCK, DRAWS, rng)
    for cell, label in ORDER.items():
        rows = cells.get(cell)
        if not rows:
            continue
        gamma = np.array([r["gamma"] for r in rows])
        true_gamma = np.log(2) / HALF_LIFE.get(cell, np.inf)
        lr = np.array([r["lr"] for r in rows])

        def spread(key: str, rows=rows) -> str:
            x = np.array([r[key] for r in rows])
            x = np.sqrt(x) if key.startswith("v_") else x
            return f"{x.mean():.3f} ({x.std(ddof=1):.3f})"

        recovery.append(
            f"| {label} | {len(rows)} | {true_gamma:.4f} | {np.median(gamma):.4f} "
            f"[{np.quantile(gamma, 0.1):.4f}, {np.quantile(gamma, 0.9):.4f}] "
            f"| {(gamma < 1e-6).mean():.2f} | "
            + " | ".join(spread(k) for k in TRUTH)
            + f" | {share(lr > critical)} |"
        )
        entry = {"replications": len(rows), "converged": sum(r["converged"] for r in rows)}
        entry["lr_critical_95_own"] = float(np.quantile(lr, 0.95))
        slopes, precision, bounded = [], [], []
        hits = {name: [] for name in ("year", "bootstrap", "weighted")}
        for r in rows:
            cross, square = np.array(r["drift_cross"]), np.array(r["drift_square"])
            cross, square = cross * counts, square * counts
            precision.append(np.sqrt(square.sum()))
            if square.sum() < 1e-8:  # the drift estimate is zero: both forecasts coincide
                bounded.append(False)
                for found in hits.values():
                    found.append((False, False))
                continue
            slopes.append(cross.sum() / square.sum())
            w = np.array(r["drift_weight"])
            results = {
                "year": group_inference(cross, square, group),
                "bootstrap": bootstrap_inference(cross, square, resampling),
                "weighted": group_inference(cross * w, square * w, group),
            }
            bounded.append(results["year"].confidence.bounded)
            for name, found in results.items():
                hits[name].append((found.above_zero < TAIL, found.above_half < TAIL))
        support = {name: np.array(found) for name, found in hits.items()}
        for name, found in support.items():
            entry[f"h1_{name}"], entry[f"h2_{name}"] = found.mean(axis=0).tolist()
        entry["bounded_set"] = float(np.mean(bounded))
        joint = np.array([difference(r, "joint").mean() for r in rows])
        marginal = np.array([difference(r, "marginal").mean() for r in rows])
        equal = np.array([group_test(difference(r, "joint"), group) < TAIL for r in rows])
        entry["joint"] = [float(joint.mean()), standard_error(joint)]
        entry["marginal"] = [float(marginal.mean()), standard_error(marginal)]
        entry["joint_supported"] = float(equal.mean())
        entry["median_slope"] = float(np.median(slopes))
        entry["median_root_B"] = float(np.median(precision))
        first, second = support["year"].T
        line = (
            f"| {label} | {np.median(precision):.2f} | {np.median(slopes):.2f} "
            f"| {np.mean(bounded):.2f} | {share(first)} | {share(second)} "
            f"| {1e3 * joint.mean():.3f} ({1e3 * standard_error(joint):.3f}) | {share(equal)} |"
        )
        oracle = np.array(
            [difference(r, "joint", "oracle_drift", "oracle_static").mean() for r in rows]
        )
        mse = np.array([difference(r, "squared_error").mean() for r in rows])
        entry["oracle_joint"] = float(oracle.mean())
        entry["mse"] = [float(mse.mean()), float(mse.std(ddof=1) / np.sqrt(mse.size))]
        power.append(line + f" {1e3 * oracle.mean():.3f} |")
        record[cell] = entry
    v = prior_covariance(Hyper(0.05**2, 0.05**2, 0.07**2), design.cluster)
    signal = modes(v, block_noise(design.cluster, 0.5, 0.05))
    gain = [
        f"| {h} | {1e3 * expected_gain(signal, np.log(2) / h, 40) / design.n:.2f} "
        f"| {1e3 * expected_gain(signal, np.log(2) / h, 40, 0.42) / design.n:.2f} |"
        for h in (200, 100, 50, 20, 10, 7, 3, 1)
    ]
    text = [
        "Generated by `scripts/simulation_report.py`.",
        "",
        "### Recovery",
        "",
        "| Half-life | Panels | True gamma | Median estimate [10%, 90%] | At zero "
        "| Cluster sd (true 0.05) | Own sd (true 0.07) | s (true 0.26) | p (true 0.58) "
        "| LR test rejects static |",
        "|---|---|---|---|---|---|---|---|---|---|",
        *recovery,
        "",
        "### Forecast comparison, 2015 to 2025, drifting minus static",
        "",
        "| Half-life | Median root B | Median slope | Bounded set | Slope above 0 "
        "| Slope above 1/2 | Joint score gain x1000 (s.e.) | Joint gain above 0 "
        "| Same, true parameters |",
        "|---|---|---|---|---|---|---|---|---|",
        *power,
        "",
        "### Exact expected gain, balanced panel, 40 years of history, known hyperparameters",
        "",
        "| Half-life (years) | Joint score x1000, loading 1 | Same, loading 0.42 |",
        "|---|---|---|",
        *gain,
        "",
    ]
    Path("results/simulation.md").write_text("\n".join(text))
    Path("results/simulation.json").write_text(json.dumps(record, indent=1) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
