"""Compare estimators of the noise covariance when months are missing.

    python scripts/covariance_study.py

Every panel has a free average for each anomaly and year, as in the study. Estimators: rows with
the same months grouped together, pairwise within-year moments, the same shrunk and floored (the
one the study uses), and Gaussian maximum likelihood by EM with the yearly averages either
estimated (ML) or integrated out (REML).
"""

import json
from pathlib import Path

import numpy as np

from anomdrift.noise import pooled_covariance, shrink
from anomdrift.panel import Panel, blocks
from anomdrift.simulate import block_noise

ANOMALIES, YEARS, PANELS = 20, 15, 30


def same_mask_moments(panel: Panel) -> tuple[np.ndarray, np.ndarray]:
    """Moments from runs of consecutive months with an identical set of series."""
    n = panel.n
    total, dof = np.zeros((n, n)), np.zeros((n, n))
    for block in blocks(panel, scatter=True):
        if block.present.size == 0:
            continue
        index = np.ix_(block.present, block.present)
        total[index] += block.scatter.T @ block.scatter
        dof[index] += block.months - 1
    with np.errstate(invalid="ignore"):
        return total / dof, dof


def em(panel: Panel, restricted: bool, rounds: int = 80, tolerance: float = 1e-3) -> np.ndarray:
    """Gaussian EM for C with a free mean per anomaly and year and missing months.

    With ``restricted`` the means have a flat prior and are integrated out, which restores the
    degrees of freedom they use. Otherwise they are replaced by their estimates.
    """
    n = panel.n
    c = np.eye(n)
    years = [np.flatnonzero(panel.year == year) for year in np.unique(panel.year)]
    seen = ~np.isnan(panel.y)
    for _ in range(rounds):
        total = np.zeros((n, n))
        for rows in years:
            precision, score, parts = np.zeros((n, n)), np.zeros(n), []
            for t in rows:
                o = np.flatnonzero(seen[t])
                inverse = np.linalg.inv(c[np.ix_(o, o)])
                precision[np.ix_(o, o)] += inverse
                score[o] += inverse @ panel.y[t, o]
                parts.append((t, o, c[:, o] @ inverse))
            has = np.flatnonzero(np.diag(precision) > 0)
            spread, mean = np.zeros((n, n)), np.zeros(n)
            spread[np.ix_(has, has)] = np.linalg.inv(precision[np.ix_(has, has)])
            mean[has] = spread[np.ix_(has, has)] @ score[has]
            for t, o, k in parts:
                e = k @ (panel.y[t, o] - mean[o])
                total += np.outer(e, e) + c - k @ c[o]
                if restricted:
                    total += k @ spread[np.ix_(o, o)] @ k.T
        new = total / len(panel.year)
        change = np.abs(new - c).max()
        c = (new + new.T) / 2
        if change < tolerance:
            break
    return c


def masks(kind: str, rng: np.random.Generator) -> np.ndarray:
    months = 12 * YEARS
    missing = np.zeros((months, ANOMALIES), dtype=bool)
    if kind == "one series a month":
        missing[np.arange(months), rng.integers(0, ANOMALIES, months)] = True
    elif kind == "10% at random":
        missing = rng.random(missing.shape) < 0.1
    elif kind == "40% at random":
        missing = rng.random(missing.shape) < 0.4
    elif kind == "late starts and 10%":
        start = 12 * rng.integers(0, YEARS - 6, ANOMALIES)
        missing = (np.arange(months)[:, None] < start) | (rng.random(missing.shape) < 0.1)
    return missing


def loss(estimate: np.ndarray, truth: np.ndarray) -> dict:
    """Relative Frobenius error, scale and, when it exists, Stein's loss per series."""
    if not np.all(np.isfinite(estimate)):
        return {"frobenius": np.nan, "scale": np.nan, "definite": False, "stein": np.nan}
    values = np.linalg.eigvalsh(estimate)
    ratio = np.linalg.solve(truth, estimate)
    definite = bool(values[0] > 0)
    stein = np.trace(ratio) - np.linalg.slogdet(ratio)[1] - len(truth) if definite else np.nan
    return {
        "frobenius": float(np.linalg.norm(estimate - truth) / np.linalg.norm(truth)),
        "scale": float(np.trace(estimate) / np.trace(truth)),
        "definite": definite,
        "stein": float(stein / len(truth)),
    }


def main() -> None:
    cluster = np.arange(ANOMALIES) % 4
    year, far = np.repeat(np.arange(2000, 2000 + YEARS), 12), np.full(ANOMALIES, 2100)
    table = {}
    for kind in (
        "none",
        "one series a month",
        "10% at random",
        "40% at random",
        "late starts and 10%",
    ):
        results: dict[str, list[dict]] = {}
        for rep in range(PANELS):
            rng = np.random.default_rng([20261228, 200, rep])
            # Correlations vary around the block structure, so the shrinkage target is wrong.
            load = rng.normal(0, 0.35, (ANOMALIES, 3))
            truth = block_noise(cluster, 0.5, 0.05) + load @ load.T
            scale = np.sqrt(np.diag(truth))
            truth /= np.outer(scale, scale)
            level = rng.normal(0, 0.1, (YEARS, ANOMALIES)).repeat(12, axis=0)
            noise = rng.normal(size=(12 * YEARS, ANOMALIES)) @ np.linalg.cholesky(truth).T
            y = level + noise
            y[masks(kind, rng)] = np.nan
            panel = Panel(y, year, far, far, cluster)
            pairwise = pooled_covariance(panel)
            restricted = em(panel, restricted=True)
            estimates = {
                "same-mask runs": same_mask_moments(panel)[0],
                "pairwise": pairwise[0],
                "pairwise, shrunk": shrink(*pairwise, cluster),
                "EM, ML": em(panel, restricted=False),
                "EM, REML": restricted,
                "EM, REML, shrunk": shrink(restricted, pairwise[1], cluster),
            }
            for name, value in estimates.items():
                results.setdefault(name, []).append(loss(value, truth))
        table[kind] = {}
        for name, rows in results.items():
            usable = [r for r in rows if np.isfinite(r["frobenius"])]
            entry = {"usable": len(usable) / PANELS}
            for key in ("frobenius", "scale", "stein"):
                x = np.array([r[key] for r in usable if np.isfinite(r[key])])
                error = x.std(ddof=1) / np.sqrt(x.size) if x.size > 1 else None
                entry[key] = [x.mean(), error] if x.size else None
            entry["definite"] = float(np.mean([r["definite"] for r in rows]))
            table[kind][name] = entry
    lines = [
        "Generated by `scripts/covariance_study.py`. Means over "
        f"{PANELS} panels of {ANOMALIES} anomalies and {YEARS} years.",
        "",
        "| Missing months | Estimator | Usable | Positive definite | Relative Frobenius error "
        "| Variance / true | Stein loss per series |",
        "|---|---|---|---|---|---|---|",
    ]
    for kind, rows in table.items():
        for name, e in rows.items():
            cells = [f"{e[k][0]:.3f}" if e[k] else "" for k in ("frobenius", "scale", "stein")]
            lines.append(
                f"| {kind} | {name} | {e['usable']:.2f} | {e['definite']:.2f} | "
                + " | ".join(cells)
                + " |"
            )
    Path("results/covariance.md").write_text("\n".join(lines) + "\n")
    Path("results/covariance.json").write_text(json.dumps(table, indent=1, default=float) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
