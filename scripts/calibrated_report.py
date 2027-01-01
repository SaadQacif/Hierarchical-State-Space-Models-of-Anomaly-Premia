"""Summarise results/raw/calibrated into results/calibrated.json and results/calibrated.md."""

import json
from pathlib import Path

import numpy as np
from scipy.stats import beta

from anomdrift.drift_test import MIXTURE

LEVEL = 0.025


def rate(hits: np.ndarray) -> list[float]:
    """Share of hits with its exact 95 percent interval (Clopper and Pearson)."""
    k, n = int(hits.sum()), hits.size
    low = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
    high = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
    return [k / n, low, high]


def main() -> None:
    lines = Path("results/raw/calibrated/rows.jsonl").read_text().splitlines()
    rows = [json.loads(line) for line in lines]
    out = {}
    for truth in ("constant", "slow", "estimated"):
        part = [row for row in rows if row["truth"] == truth]
        if not part:
            continue
        # Forecasts that coincide support neither hypothesis.
        above = np.array([row.get("p_above_zero", 1.0) for row in part])
        half = np.array([row.get("p_above_half", 1.0) for row in part])
        null = np.array([row["null_lr"] for row in part])
        ratio = np.array([row["lr"] for row in part])
        out[truth] = {
            "panels": len(part),
            "converged": sum(row["converged"] for row in part),
            "H1": rate(above <= LEVEL),
            "H2": rate((above <= LEVEL) & (half <= LEVEL)),
            "H4": rate(ratio > max(np.quantile(null, 1.0 - LEVEL), MIXTURE)),
            "H4_simulated_null_alone": rate(ratio > np.quantile(null, 1.0 - LEVEL)),
            "ratio_largest": float(ratio.max()),
            "gamma": float(np.median([row["gamma"][0] for row in part])),
            "slope": float(np.median([row["slope"] for row in part if row["differ"]] or [np.nan])),
            "forecasts_differ": float(np.mean([row["differ"] for row in part])),
            "ratio": float(np.median(ratio)),
            "null_ratio_largest": float(null.max()),
            "distance": float(np.mean([row["drift_distance"] for row in part])),
            "inside_90": float(np.mean([row["drift_inside"] for row in part])),
        }
    Path("results/calibrated.json").write_text(json.dumps(out, indent=1) + "\n")
    table = [
        "| Expected returns | Panels | H1 supported | H2 supported | H4 rejects |"
        " Rate found | Slope | Ratio of H4 | Distance | In 90 percent |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for truth, r in out.items():
        cells = [f"{r[h][0]:.2f} ({r[h][1]:.2f}, {r[h][2]:.2f})" for h in ("H1", "H2", "H4")]
        cells += [f"{r['gamma']:.3f}", f"{r['slope']:.2f}", f"{r['ratio']:.1f}"]
        cells += [f"{r['distance']:.2f}", f"{r['inside_90']:.3f}"]
        table.append(f"| {truth} | {r['panels']} | " + " | ".join(cells) + " |")
    Path("results/calibrated.md").write_text("\n".join(table) + "\n")
    print("\n".join(table))


if __name__ == "__main__":
    main()
