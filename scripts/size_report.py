"""Rates of support, population slopes and coverage of the frozen model, from two simulations.

    python scripts/size_report.py

Writes results/size.json. Two questions are kept apart. Whether the revisions carry information is
H1. Whether a drift of zero is rejected is the likelihood ratio, judged here by the 199 null draws
of H4. Constant expected returns answer the second and not the first: if the forecasters use a
wrong covariance, the static errors can be predictable without drift, and the population slope
E sum(a) / E sum(b) is then not zero. It is therefore estimated in every world, from panels that
play no part in the coverage of the sets. With held parameters these are separate panels. With full
estimation the slope for panels with an even number comes from those with an odd one, and the
reverse. Panels in which the two forecasts never differ count as no support, and their confidence
set is the whole line.
"""

import json
from pathlib import Path

import numpy as np
from scipy.stats import beta, ttest_1samp

RAW = Path("results/raw")
LEVEL, EVALUATED = 0.025, 200


def rows(name: str) -> list[dict]:
    lines = (RAW / name / "rows.jsonl").read_text().splitlines()
    return sorted((json.loads(line) for line in lines), key=lambda r: (r["world"], r["rep"]))


def rate(hits: int, n: int) -> list[float]:
    """Share with its exact 95 percent interval."""
    low = float(beta.ppf(0.025, hits, n - hits + 1)) if hits else 0.0
    high = float(beta.ppf(0.975, hits + 1, n - hits)) if hits < n else 1.0
    return [hits / n, low, high]


def moments(found: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Sums over the evaluation of the cross and the square terms, one pair per panel."""
    if "a_by_year" in found[0]:
        return tuple(np.array([sum(r[f"{k}_by_year"]) for r in found]) for k in "ab")
    return tuple(np.array([r[k] for r in found]) for k in "ab")


def population(found: list[dict]) -> tuple[float, float]:
    """Ratio of the two average moments and its standard error over panels (delta method)."""
    a, b = moments(found)
    slope = float(a.sum() / b.sum())
    return slope, float(np.std(a - slope * b, ddof=1) / np.sqrt(a.size) / b.mean())


def holds(row: dict, slope: float) -> bool:
    return not row.get("differ", True) or any(low <= slope <= high for low, high in row["set"])


def describe(judged: list[dict], pairs: list[tuple[list[dict], list[dict]]]) -> dict:
    """``pairs`` has the panels whose sets are judged with the panels that give their slope."""
    observed = json.loads(Path("results/holdout.json").read_text())["primary"]
    null = np.array(json.loads(Path("results/drift_test.json").read_text())["null"])
    critical = max(3.8415, float(np.sort(null)[int(np.ceil(0.975 * (null.size + 1))) - 1]))
    n = len(judged)
    moves = [r for r in judged if r.get("differ", True)]
    shifted = {0.0: 0, -2.0: 0, 2.0: 0}
    for part, other in pairs:
        slope, error = population(other)
        for step in shifted:
            shifted[step] += sum(holds(r, slope + step * error) for r in part)
    everything = [r for _, other in pairs for r in other]
    slope, error = population(everything)
    a, b = moments(everything)
    out = {
        "panels": n,
        "differ": len(moves),
        "slope": slope,
        "slope_se": error,
        "slope_panels": len(everything),
        "mean_a": [float(a.mean()), float(a.std(ddof=1) / np.sqrt(a.size))],
        "mean_b": [float(b.mean()), float(b.std(ddof=1) / np.sqrt(b.size))],
        "H1": rate(sum(r["p_above_zero"] < LEVEL for r in moves), n),
        "H2": rate(sum(r["p_above_zero"] < LEVEL and r["p_above_half"] < LEVEL for r in moves), n),
        "covers": rate(shifted[0.0], n),
        "covers_if_slope_off_by_two_errors": [shifted[-2.0] / n, shifted[2.0] / n],
        "largest_slope": max((r["slope"] for r in moves), default=None),
        "as_strong_as_the_holdout": rate(
            sum(r["p_above_zero"] <= observed["p_above_zero"] for r in moves), n
        ),
    }
    if "gamma" in judged[0]:
        ratio = np.array([r["likelihood_ratio"][0] for r in judged])
        both = [
            r for r in moves if r["p_above_zero"] < LEVEL and r["likelihood_ratio"][0] > critical
        ]
        out |= {
            "drift_rejects_zero": rate(int(np.sum(ratio > critical)), n),
            "both": len(both),
            "critical_ratio": critical,
            "largest_ratio": float(ratio.max()),
            "largest_rate": max(max(r["gamma"]) for r in judged),
            "converged": sum(all(r["converged"]) for r in judged),
        }
    return out


def against(slope: float) -> float:
    """One-sided p-value of the yearly t test of the holdout against a given slope."""
    months = json.loads(Path("results/revision_parts.json").read_text())["holdout"]["months"]
    a, b = (np.array(months[k]).reshape(-1, 12).mean(axis=1) for k in "ab")
    return float(ttest_1samp(a - slope * b, 0.0, alternative="greater").pvalue)


def main() -> None:
    record = {}
    full, held = rows("full_size"), rows("size_fixed")
    for world in dict.fromkeys(r["world"] for r in full):
        found = [r for r in full if r["world"] == world]
        even, odd = ([r for r in found if r["rep"] % 2 == k] for k in (0, 1))
        record[f"estimated, {world}"] = describe(found, [(even, odd), (odd, even)])
    for world in dict.fromkeys(r["world"] for r in held):
        found = [r for r in held if r["world"] == world]
        judged = [r for r in found if r["rep"] < EVALUATED]
        apart = [r for r in found if r["rep"] >= EVALUATED]
        record[f"held, {world}"] = describe(judged, [(judged, apart)])
    moving = record["held, moving conditions"]
    ends = [moving["slope"] + k * moving["slope_se"] for k in (0.0, 2.0)]
    record["holdout against moving conditions"] = {"slopes": ends, "p": [against(x) for x in ends]}
    Path("results/size.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
