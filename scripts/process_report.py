"""Summarise results/raw/processes into results/processes.md, .json and _panels.csv.

The csv file has one line per panel and is small enough to keep with the repository. The monthly
rows it comes from can be drawn again from the seeds.
"""

import json
from pathlib import Path

import numpy as np

from anomdrift.inference import group_inference, group_test
from anomdrift.processes import PROCESSES

TAIL = 0.025
GROUP = np.repeat(np.arange(2015, 2026), 12)
INSIDE_MODEL = (
    "constant",
    "drift50",
    "drift20",
    "drift7",
    "common_shocks",
    "own_tails",
    "volatility",
    "volatility_drift20",
    "missing",
    "weak",
)


def load() -> dict[str, list[dict]]:
    """Complete panels only: the same panel numbers for every process."""
    rows = {}
    for name in PROCESSES:
        path = Path(f"results/raw/processes/{name}.jsonl")
        lines = path.read_text().splitlines() if path.exists() else []
        rows[name] = {r["rep"]: r for r in map(json.loads, lines)}
    shared = set.intersection(*(set(r) for r in rows.values()))
    return {name: [r[k] for k in sorted(shared)] for name, r in rows.items()}


def wilson(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(centre - half, 0.0), min(centre + half, 1.0)


def share(hits) -> str:
    hits = np.asarray(hits, dtype=float)
    low, high = wilson(hits.mean(), hits.size)
    return f"{hits.mean():.3f} [{low:.2f}, {high:.2f}]"


def mean(x) -> str:
    x = np.asarray(x, dtype=float)
    return f"{x.mean():.3f} ({x.std(ddof=1) / np.sqrt(x.size):.3f})"


def gain(row: dict, field: str) -> np.ndarray:
    return np.array(row[f"drift_{field}"]) - np.array(row[f"static_{field}"])


def truth(name: str) -> dict[str, float]:
    p = PROCESSES[name]
    return {
        "gamma": np.log(2.0) / p.half_life,
        "v_cluster": p.sd_common,
        "v_own": p.sd_own,
        "haircut_sample": p.haircuts[0],
        "haircut_published": p.haircuts[1],
    }


def summarise(name: str, rows: list[dict], rng: np.random.Generator) -> dict:
    good = [r for r in rows if "failure" not in r]
    out: dict = {"panels": len(rows), "failures": len(rows) - len(good)}
    out["not_converged"] = sum(1 for r in good if not all(r["converged"]))
    cross = np.array([np.multiply(r["drift_cross"], r["drift_count"]) for r in good])
    square = np.array([np.multiply(r["drift_square"], r["drift_count"]) for r in good])
    a, b = cross.sum(axis=1), square.sum(axis=1)
    slope = a.sum() / b.sum()
    out["slope"] = float(slope)
    out["slope_se"] = float(np.sqrt(np.sum((a - slope * b) ** 2)) / b.sum())
    out["root_B"] = float(np.median(np.sqrt(b)))
    first, second, covers, bounded = [], [], [], []
    for x, y in zip(cross, square, strict=True):
        if y.sum() < 1e-8:  # both forecasts coincide: nothing is supported, nothing excluded
            found = (False, False, True, False)
        else:
            result = group_inference(x, y, GROUP)
            found = (
                result.above_zero < TAIL,
                result.above_half < TAIL,
                slope in result.confidence,
                result.confidence.bounded,
            )
        for column, value in zip((first, second, covers, bounded), found, strict=True):
            column.append(value)
    out["h1"], out["h2"] = np.array(first), np.array(second)
    out["covers"], out["bounded"] = np.array(covers), np.array(bounded)
    lr = np.array([r["lr"][0] for r in good])
    null = np.array([r["null_lr"] for r in good])
    for label, level in (("h4_05", 0.05), ("h4", TAIL)):
        out[label] = float(np.mean(lr > np.quantile(null, 1 - level)))
        # Panels are resampled whole, so the error covers the estimated critical value too.
        again = rng.integers(0, lr.size, (2000, lr.size))
        rates = np.mean(lr[again] > np.quantile(null[again], 1 - level, axis=1)[:, None], axis=1)
        out[f"{label}_se"] = float(rates.std())
    out["critical_05"] = float(np.quantile(null, 0.95))
    out["parameters"] = {}
    for key in truth(name):
        x = np.array([r[f"drifting_{key}"][0] for r in good])
        out["parameters"][key] = np.sqrt(x) if key.startswith("v_") else x
    for field in ("joint", "marginal", "squared_error"):
        out[f"gain_{field}"] = np.array([gain(r, field).mean() for r in good])
    out["joint_supported"] = np.array([group_test(gain(r, "joint"), GROUP) < TAIL for r in good])
    for rule in ("static", "drift"):
        for field in ("inside", "distance", "squared_error"):
            out[f"{rule}_{field}"] = np.array([np.mean(r[f"{rule}_{field}"]) for r in good])
    out["seconds"] = float(np.mean([r["seconds"] for r in good]))
    return out


PANEL_COLUMNS = (
    "lr",
    "null_lr",
    "h1",
    "h2",
    "covers",
    "bounded",
    "joint_supported",
    "root_B",
    "gain_joint",
    "gain_marginal",
    "gain_squared_error",
    "static_inside",
    "drift_inside",
    "drift_distance",
    "gamma",
    "v_cluster",
    "v_own",
    "haircut_sample",
    "haircut_published",
)


def panel_lines(name: str, rows: list[dict], s: dict) -> list[str]:
    """One line per panel that did not fail. Estimates are those of January 2015."""
    good = [r for r in rows if "failure" not in r]
    lines = []
    for k, row in enumerate(good):
        values = {
            "lr": row["lr"][0],
            "null_lr": row["null_lr"],
            "root_B": np.sqrt(np.dot(row["drift_square"], row["drift_count"])),
        }
        values |= {key: row[f"drifting_{key}"][0] for key in s["parameters"]}
        for key in PANEL_COLUMNS:
            if key not in values:
                values[key] = float(s[key][k])
        lines.append(f"{name},{row['rep']}," + ",".join(f"{values[c]:.7g}" for c in PANEL_COLUMNS))
    return lines


def plain(value):
    """Figures for the json file: arrays become their mean and standard error."""
    if isinstance(value, np.ndarray):
        value = value.astype(float)
        return [float(value.mean()), float(value.std(ddof=1) / np.sqrt(value.size))]
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    return value


def main() -> None:
    rows, rng = load(), np.random.default_rng(1)
    found = {name: summarise(name, r, rng) for name, r in rows.items()}
    tests, forecasts, estimates = [], [], []
    for name, s in found.items():
        label = PROCESSES[name].note
        tests.append(
            f"| {label} | {s['slope']:.2f} ({s['slope_se']:.2f}) | {share(s['h1'])} "
            f"| {share(s['h2'])} | {share(s['covers'])} | {s['bounded'].mean():.2f} "
            f"| {s['h4_05']:.3f} ({s['h4_05_se']:.3f}) |"
        )
        relative = 100 * s["gain_squared_error"] / s["static_squared_error"]
        forecasts.append(
            f"| {label} | {mean(1e3 * s['gain_joint'])} | {mean(1e3 * s['gain_marginal'])} "
            f"| {mean(relative)} | {share(s['joint_supported'])} "
            f"| {s['static_inside'].mean():.3f}, {s['drift_inside'].mean():.3f} "
            f"| {s['drift_distance'].mean():.3f} |"
        )
        true, cells = truth(name), []
        for key, x in s["parameters"].items():
            if key == "gamma":
                low, middle, high = np.quantile(x, (0.1, 0.5, 0.9))
                cells.append(f"{middle:.4f} [{low:.4f}, {high:.4f}]")
            if name in INSIDE_MODEL:
                rmse = np.sqrt(np.mean((x - true[key]) ** 2))
                digits = 4 if key == "gamma" else 3
                cells.append(f"{x.mean() - true[key]:+.{digits}f}, {rmse:.{digits}f}")
            else:
                cells.append(f"mean {x.mean():.3f}")
        estimates.append(f"| {label} | {true['gamma']:.4f} | " + " | ".join(cells) + " |")
    panels = next(iter(found.values()))["panels"]
    failures = sum(s["failures"] for s in found.values())
    unsettled = sum(s["not_converged"] for s in found.values())
    text = [
        f"Generated by `scripts/process_report.py` from {panels} panels for each of "
        f"{len(found)} processes. Failed panels: {failures}. Panels with a fit that did not "
        f"converge in some year: {unsettled}. Intervals are 95 percent Wilson intervals and "
        "figures in parentheses are Monte Carlo standard errors.",
        "",
        "### Tests",
        "",
        "| Process | Population slope | H1 supported | H2 supported | Set covers the slope "
        "| Bounded | H4 rejects at 0.05 |",
        "|---|---|---|---|---|---|---|",
        *tests,
        "",
        "### Forecasts, drifting minus static",
        "",
        "| Process | Joint score x1000 | Marginal score x1000 | Squared error, percent "
        "| Joint gain supported | Share in 90% interval, static and drifting | Distance |",
        "|---|---|---|---|---|---|---|",
        *forecasts,
        "",
        "### Estimates in January 2015: bias and root mean squared error",
        "",
        "| Process | True gamma | Median gamma [10%, 90%] | gamma | Category sd | Own sd | s | p |",
        "|---|---|---|---|---|---|---|---|",
        *estimates,
        "",
    ]
    lines = [line for name, s in found.items() for line in panel_lines(name, rows[name], s)]
    header = "process,panel," + ",".join(PANEL_COLUMNS)
    Path("results/processes_panels.csv").write_text("\n".join([header, *lines]) + "\n")
    Path("results/processes.md").write_text("\n".join(text))
    Path("results/processes.json").write_text(json.dumps(plain(found), indent=1) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
