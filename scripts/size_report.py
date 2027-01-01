"""Rates of false support and coverage of the frozen model, from the rows of two simulations.

    python scripts/size_report.py

Writes results/size.json. Panels in which every estimated rate is zero count as no support, and
their confidence set is the whole line.
"""

import json
from pathlib import Path

import numpy as np
from scipy.stats import beta

RAW = Path("results/raw")
LEVEL = 0.025


def rows(name: str) -> list[dict]:
    return [json.loads(line) for line in (RAW / name / "rows.jsonl").read_text().splitlines()]


def rate(hits: int, n: int) -> list[float]:
    """Share with its exact 95 percent interval."""
    low = float(beta.ppf(0.025, hits, n - hits + 1)) if hits else 0.0
    high = float(beta.ppf(0.975, hits + 1, n - hits)) if hits < n else 1.0
    return [hits / n, low, high]


def describe(label: str, found: list[dict], truth: float) -> dict:
    observed = json.loads(Path("results/holdout.json").read_text())["primary"]
    n = len(found)
    moves = [r for r in found if r.get("differ", True)]
    if "a" in found[0]:
        # The static forecast is right only under the noise of the model. Elsewhere its errors can
        # be predictable without drift, and the population slope differs from the nominal one.
        a, b = (np.array([r[k] for r in moves]) for k in "ab")
        population = float(a.sum() / b.sum())
        error = float(np.std(a - population * b, ddof=1) / np.sqrt(n) / b.mean())
    else:
        population, error = truth, None
    covers = sum(any(low <= population <= high for low, high in r["set"]) for r in moves)
    return {
        "label": label,
        "slope": population,
        "slope_se": error,
        "panels": n,
        "differ": len(moves),
        "converged": all(r.get("converged", True) for r in found),
        "H1": rate(sum(r["p_above_zero"] < LEVEL for r in moves), n),
        "H2": rate(sum(r["p_above_zero"] < LEVEL and r["p_above_half"] < LEVEL for r in moves), n),
        "covers": rate(n - len(moves) + covers, n),
        "largest_slope": max((r["slope"] for r in moves), default=None),
        "as_strong_as_the_holdout": rate(
            sum(r["p_above_zero"] <= observed["p_above_zero"] for r in moves), n
        ),
        "slope_as_large_as_in_the_holdout": rate(
            sum(r["slope"] >= observed["slope"] and r["p_above_zero"] < LEVEL for r in moves), n
        ),
        "largest_rate": max((max(r["gamma"]) for r in found if "gamma" in r), default=None),
        "largest_likelihood_ratio": max(
            (r.get("likelihood_ratio", r.get("lr", 0.0)) for r in found), default=None
        ),
    }


def main() -> None:
    full, fixed = rows("size"), rows("size_fixed")
    record = {
        "estimated, random": describe(
            "estimated anew, random months",
            [r for r in full if r["world"] == "random months"],
            0.0,
        ),
        "estimated, moving": describe(
            "estimated anew, moving conditions",
            [r for r in full if r["world"] == "moving conditions"],
            0.0,
        ),
    }
    for world, text, truth in (
        ("model noise", "held, noise of the model", 0.0),
        ("random months", "held, random months", 0.0),
        ("moving conditions", "held, moving conditions", 0.0),
        ("model noise, drift", "held, drift, noise of the model", 1.0),
        ("random months, drift", "held, drift, random months", 1.0),
    ):
        record[f"held, {world}"] = describe(text, [r for r in fixed if r["world"] == world], truth)
    Path("results/size.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
