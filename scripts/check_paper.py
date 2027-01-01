"""Compare the numbers in the text of the paper with the stored results.

Each line of `claims` has a value computed from results/ and the words of paper/main.tex that state
it. The script stops at the first sentence that no longer matches: python scripts/check_paper.py
"""

import csv
import json
import math
import re
from pathlib import Path

import numpy as np
from scipy.stats import ttest_1samp


def load(name: str) -> dict:
    return json.loads(Path(f"results/{name}.json").read_text())


def claims() -> list[str]:
    dev, val, hold = (load(p) for p in ("development", "validation", "holdout"))
    versions, drift, paths = load("ablations_holdout"), load("drift_test"), load("paths")
    data, panels, made = load("data_2014"), load("calibrated"), load("processes")
    first, error, rate = hold["primary"], hold["yearly_error"], hold["gamma"]
    gain = {k: 100 * (1 - error["drift"] / error[k]) for k in ("static", "zero")}
    low, high = first["set"][0]
    null = np.array(drift["null"])
    years = [r for r in paths.values() if r["period"] == "holdout"]
    a, b = (np.array([r[k] for r in years]) for k in "ab")
    left_out = [(np.delete(a, k), np.delete(b, k)) for k in range(len(a))]
    slopes = [x.sum() / y.sum() for x, y in left_out]
    p_left_out = [ttest_1samp(x, 0.0, alternative="greater").pvalue for x, _ in left_out]
    late = [r["gamma"] for y, r in paths.items() if int(y) >= 2007]
    half_lives = [math.log(2) / g for g in rate.values()]
    robust = [r["slope"] for r in versions.values() if r["set"][0][0] > 0]
    no_share = versions["no specific share"]
    haircuts = [
        round(100 * drift[model][f"haircut_{part}"])
        for model in ("static", "drifting")
        for part in ("sample", "published")
    ]
    with Path("results/holdout_scores.csv").open() as file:
        scores = [r for r in csv.DictReader(file) if r["model"] == "drift" and r["year"] == "2020"]
    count = np.array([float(r["count"]) for r in scores])
    inside_2020 = float(np.average([float(r["inside"]) for r in scores], weights=count))
    common = {k: np.array([r[f"common_{k}"] for r in years]) for k in ("product", "square")}
    cross = {k: np.array([r[f"cross_{k}"] for r in years]) for k in ("product", "square")}
    mean = {k: np.mean([r[k] for r in years]) for k in ("static", "drift", "realised")}
    assert (null < 1e-6).mean() > 0.5 and hold["H1"] and not hold["H2"] and drift["H4"]
    assert all(r["own_share"] == 0.3 for y, r in paths.items() if int(y) >= 2009)
    assert sum(a > 0) == 9 and len(a) == 11 and max(p_left_out) < 0.007
    assert min(val["yearly_error"], key=val["yearly_error"].get) == "drift"
    assert min(error, key=error.get) == "drift"
    assert sorted(dev["yearly_error"], key=dev["yearly_error"].get)[:2] == [
        "static, discounted",
        "drift",
    ]
    assert ttest_1samp(cross["product"], 0.0, alternative="greater").pvalue < 0.001
    assert all(r["H1"][0] == r["H4"][0] == (k != "constant") for k, r in panels.items())
    assert no_share["gamma"]["2025"] > 10 * rate["2025"]
    break_error = 100 * versions["as in the study"]["yearly_error"]["static after a break"]
    return [
        f"with a slope of {first['slope']:.2f} (95 percent confidence set {low:.2f} to {high:.2f}, "
        f"$p={first['p_above_zero']:.3f}$)",
        f"two earlier periods give {dev['primary']['slope']:.2f} and {val['primary']['slope']:.2f}",
        f"with a half-life of {min(half_lives):.0f} to {max(half_lives):.0f} years",
        f"forecasts is {gain['static']:.1f} percent lower than under",
        f"the error is {gain['static']:.1f} percent below that of the static model and "
        f"{gain['zero']:.1f} percent below that of a forecast of zero",
        f"The rule leaves {data['eligible']['1990']} anomalies in January 1990, "
        f"{data['eligible']['2010']} in 2010",
        f"stays between {min(late):.3f} and {max(late):.3f} afterwards, a half-life of "
        f"{math.log(2) / max(late):.0f} to {math.log(2) / min(late):.0f} years",
        f"ratio of zero drift is {drift['likelihood_ratio']:.1f}. The largest of "
        f"{len(null)} ratios simulated without drift is {null.max():.1f}",
        f"the $p$-value is {drift['p_value']:.3f} and H4",
        "haircuts at {} percent after the sample and {} percent after publication, the drifting "
        "model at {} and {} percent".format(*haircuts),
        f"the slope is {first['slope']:.2f} with a confidence set from {low:.2f} to {high:.2f}",
        f"with a $p$-value of {first['p_above_zero']:.4f}",
        f"calm months has a slope of {hold['weighted']['slope']:.2f}",
        f"the slope lies between {min(slopes):.2f} and {max(slopes):.2f}",
        f"differ by {hold['joint_difference']['mean']:.4f} per return and month in favour of the "
        f"drifting model, with a one-sided $p$-value of "
        f"{hold['joint_difference']['p_above_zero']:.2f}",
        f"The slope stays between {min(robust):.2f} and {max(robust):.2f}",
        f"has an error of {break_error:.2f}",
        f"close to the {100 * error['drift']:.2f} of the drifting model",
        f"rate in 2025 is {no_share['gamma']['2025']:.2f}",
        f"the slope is ${no_share['slope']:.2f}$",
        f"forecast is {no_share['distance']:.2f} in units of the predictive covariance, against "
        f"{versions['as in the study']['distance']:.2f} with it",
        f"expected {mean['static']:.3f} on average and the drifting model {mean['drift']:.3f}, and "
        f"{mean['realised']:.3f} was realised",
        f"with a $p$-value of "
        f"{ttest_1samp(common['product'], 0.0, alternative='greater').pvalue:.2f} since",
        f"has a slope of {cross['product'].sum() / cross['square'].sum():.2f} and a $p$-value",
        f"is supported in {100 * made['driftless']['h1'][0]:.1f} percent of 900 panels",
        f"gives a slope of {made['gradual']['slope']:.2f} and leads H4 to reject in "
        f"{100 * made['gradual']['h4']:.0f} percent",
        f"In 2020 only {100 * inside_2020:.0f} percent of returns lie in their 90 percent "
        "intervals",
        f"against {100 * versions['as in the study']['inside_90']:.0f} percent over the holdout",
    ]


if __name__ == "__main__":
    text = re.sub(r"\s+", " ", Path("paper/main.tex").read_text())
    found = claims()
    missing = [c for c in found if c not in text]
    if missing:
        raise SystemExit("not in the paper:\n" + "\n".join(missing))
    print(f"{len(found)} statements agree with the stored results")
