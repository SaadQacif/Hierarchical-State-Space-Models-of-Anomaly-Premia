"""An exact test of the slope for forecasts that learn, from the signs of its terms.

    python scripts/sign_test.py

Proposition 12 of docs/theory.md gives the argument. The monthly test counts the months in which
revision and error point the same way. The yearly test counts the years in which the revision of
1 January and the error of the average of the year do. Both were added after the holdout run. The
terms come from results/revision_parts.json and results/paths.json, and the output is
results/sign_test.json.
"""

import json
from pathlib import Path

import numpy as np
from scipy.stats import binom


def sign_p(terms: np.ndarray) -> float:
    """One-sided p-value for a conditional median of at most zero in every term."""
    terms = np.asarray(terms)
    return float(binom.sf(np.sum(terms > 0.0) - 1, terms.size, 0.5))


def sign_set(a: np.ndarray, b: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Values of a constant slope that two one-sided sign tests keep, each at (1 - level) / 2."""
    ratio = np.sort(np.asarray(a) / np.asarray(b))
    n = ratio.size
    k = int(binom.ppf((1.0 - level) / 2.0, n, 0.5))
    if binom.cdf(k, n, 0.5) > (1.0 - level) / 2.0:
        k -= 1
    return (float(ratio[k]), float(ratio[n - 1 - k])) if k >= 0 else (-np.inf, np.inf)


def main() -> None:
    parts = json.loads(Path("results/revision_parts.json").read_text())
    paths = json.loads(Path("results/paths.json").read_text())
    out = {}
    for period, r in parts.items():
        found = {}
        for name, a, b in (("all", "a", "b"), ("drift alone", "a_own", "b_drift")):
            a, b = np.array(r["months"][a]), np.array(r["months"][b])
            use = b > 1e-12
            a, b = a[use], b[use]
            found[name] = {
                "months": a.size,
                "positive": int(np.sum(a > 0.0)),
                "p": sign_p(a),
                "median": float(np.median(a / b)),
                "set": sign_set(a, b),
            }
        rows = [p for p in paths.values() if p["period"] == period]
        january = np.array([p["common_product"] + p["cross_product"] for p in rows])
        january = january[[p["common_square"] + p["cross_square"] > 1e-12 for p in rows]]
        found["years, january revision"] = {
            "years": january.size,
            "positive": int(np.sum(january > 0.0)),
            "p": sign_p(january),
        }
        out[period] = found
    Path("results/sign_test.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
