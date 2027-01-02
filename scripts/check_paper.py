"""Compare the numbers of the paper with the stored results: python scripts/check_paper.py

Each line of `claims` has a value computed from results/ and the words of the paper that state it.
The rows of the tables come from scripts/paper_tables.py. Both are looked up in the text of
paper/main.pdf, which the program pdftotext of Poppler extracts. Spaces, line breaks, hyphens
between letters and LaTeX commands are left out of the comparison, because the text of a PDF does
not keep them. The script fails if a statement or a row is not in the paper.
"""

import csv
import json
import lzma
import math
import re
import subprocess
import tempfile
import unicodedata
from pathlib import Path

import numpy as np
import paper_tables
from scipy.stats import ttest_1samp

DRIFTLESS = ("constant", "common_shocks", "own_tails", "correlation", "volatility", "missing")

FRESH = ("moving conditions", "moving conditions, hidden years", "random months")
HELD = ("held, model noise", "held, random months", "held, moving conditions")


def hold_scores() -> list[dict]:
    with Path("results/holdout_scores.csv").open() as file:
        return list(csv.DictReader(file))


def load(name: str) -> dict:
    return json.loads(Path(f"results/{name}.json").read_text())


def upward(value: float, digits: int = 3) -> str:
    """An upper bound is rounded up."""
    return f"{math.ceil(value * 10**digits) / 10**digits:.{digits}f}"


def claims() -> list[str]:
    dev, val, hold = (load(p) for p in ("development", "validation", "holdout"))
    versions, drift, paths = load("ablations_holdout"), load("drift_test"), load("paths")
    data, panels, made = load("data_2014"), load("calibrated"), load("processes")
    first, error, rate = hold["primary"], hold["yearly_error"], hold["gamma"]
    gain = {k: 100 * (1 - error["drift"] / error[k]) for k in ("static", "zero")}
    low, high = first["set"][0]
    null = np.array(drift["null"])
    signs, parts = load("sign_test")["holdout"], load("revision_parts")
    alone = parts["holdout"]["drift alone"]
    with Path("results/processes_panels.csv").open() as file:
        panel_rows = list(csv.DictReader(file))
    rows = len(panel_rows)
    quiet = [r for r in panel_rows if r["process"] in DRIFTLESS]
    false = sum(float(r["h1"]) > 0 for r in quiet)
    assert signs["years, january revision"]["positive"] == 9
    learn, january = load("adaptive_size"), load("january_terms")
    sure, drawn = load("certified_bound"), learn["simulated"]
    robust_set, top = (
        sure["sets"]["registered"][0],
        {k: v["bound"] for k, v in sure["bounds"].items()},
    )
    spread, centred = drawn["sd of log scale"][1:], learn["means that add up to zero"]
    size = load("size")
    held, still = size["held, moving conditions"], size["held, model noise"]
    monthly = [r for r in hold_scores() if r["model"] == "drift"]
    when = np.array([r["year"] for r in monthly])
    terms = np.array([float(r["cross"]) * float(r["count"]) for r in monthly])
    squares = np.array([float(r["square"]) * float(r["count"]) for r in monthly])
    gap = terms - held["slope"] * squares
    against = [gap[when == y].mean() for y in np.unique(when)]
    p_against = ttest_1samp(against, 0.0, alternative="greater").pvalue
    fresh = {k: size[f"estimated, {k}"] for k in FRESH}
    hits = [round(r["panels"] * r["H1"][0]) for r in fresh.values()]
    words = {1: "one", 2: "two", 3: "three"}
    records = [
        json.loads(line)
        for line in lzma.decompress(
            Path("results/records/full_size_rows.jsonl.xz").read_bytes()
        ).splitlines()
    ]
    most = max(sum(r["b_by_year"]) for r in records if "gradual" not in r["world"])
    assert all(p["parameters alone"]["slope"] < 0 for p in parts.values())
    assert (
        0.15
        < -parts["holdout"]["share of the product"]["parameters"]
        / parts["holdout"]["share of the product"]["drift"]
        < 0.25
    )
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
    scores = [r for r in hold_scores() if r["model"] == "drift" and r["year"] == "2020"]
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
        f"its estimated precision, gives a slope of {hold['weighted']['slope']:.2f}",
        f"the slope lies between {min(slopes):.2f} and {max(slopes):.2f}",
        f"differ by {hold['joint_difference']['mean']:.4f} per return and month in favour of the "
        f"drifting model, with a one-sided $p$-value of "
        f"{hold['joint_difference']['p_above_zero']:.2f}",
        f"The slope stays between {min(robust):.2f} and {max(robust):.2f}",
        f"has an error of {break_error:.2f}",
        f"close to the {100 * error['drift']:.2f} of the drifting model",
        f"rate in 2025 is {no_share['gamma']['2025']:.2f}",
        f"slope in the holdout is ${no_share['slope']:.2f}$",
        f"forecast is {no_share['distance']:.2f} in units of the predictive covariance, against "
        f"{versions['as in the study']['distance']:.2f} with it",
        f"expected {mean['static']:.3f} on average and the drifting model {mean['drift']:.3f}, and "
        f"{mean['realised']:.3f} was realised",
        f"with a $p$-value of "
        f"{ttest_1samp(common['product'], 0.0, alternative='greater').pvalue:.2f} since",
        f"has a slope of {cross['product'].sum() / cross['square'].sum():.2f} and a $p$-value",
        f"H1 is supported in {false} of {len(quiet)} panels, or {100 * false / len(quiet):.1f} "
        f"percent",
        f"Of 2,550 panels {rows:,} were completed",
        f"H1 is supported in {100 * still['H1'][0]:.1f} percent of the panels without drift",
        f"H1 is then supported in {100 * held['H1'][0]:.1f} percent of the panels",
        f"the population slope is {held['slope']:.2f} and not zero",
        f"The largest slope in the 600 panels without drift and with held parameters is "
        f"{max(r['largest_slope'] for k, r in size.items() if k in HELD):.2f}",
        f"a one-sided $p$-value of {p_against:.3f}.",
        f"H1 is supported in {words[hits[0]]} of {fresh[FRESH[0]]['panels']} panels with moving "
        f"conditions, in {words[hits[1]]} of {fresh[FRESH[1]]['panels']} with informative missing "
        f"years and in {words[hits[2]]} of {fresh[FRESH[2]]['panels']} with random months",
        f"with three in 110 the exact upper limit is {100 * fresh[FRESH[0]]['H1'][2]:.1f} percent",
        f"The sum of $b_t$ is at most {most:.1f} in a panel without drift, against "
        f"{squares.sum():.0f} in the holdout",
        f"Zero drift is rejected in {100 * fresh[FRESH[0]]['drift_rejects_zero'][0]:.1f} and "
        f"{100 * fresh[FRESH[1]]['drift_rejects_zero'][0]:.1f} percent of the panels",
        f"never exceeds {max(r.get('largest_rate', 0.0) for r in size.values()):.4f} in the new "
        f"panels, against {min(rate.values()):.3f} or more in the returns",
        f"however the revisions react to earlier errors, and the slopes kept by the test with the "
        f"larger critical value run from {robust_set[0]:.2f} to {robust_set[1]:.2f}",
        f"has a probability of at most {upward(top['registered'])} however",
        f"can bring the $p$-value above {upward(top['registered'])}",
        f"the slope is {january['slope']:.2f}, the nominal $p$-value "
        f"{january['p_above_zero']:.4f} and its worst case at most {upward(top['january'])}",
        f"worst case is about {100 * sure['bounds']['nominal']['attained'][0]:.0f} percent in "
        "place of",
        f"A critical value of {sure['bounds']['robust']['statistic']:.2f} in place of 2.23",
        f"With {sure['cells']:,} cells the bound at the statistic of the holdout is "
        f"{upward(100 * top['registered'], 2)} percent. A strategy attains "
        f"{100 * sure['bounds']['registered']['attained'][0]:.2f} percent",
        f"At the critical value {sure['bounds']['robust']['statistic']:.2f} the bound is "
        f"{upward(100 * top['robust'], 2)} percent",
        f"varies by {100 * min(spread):.0f} to {100 * max(spread):.0f} percent around its median, "
        f"and the nominal test rejects in "
        f"{100 * drawn['registered']['nominal']['rate']:.1f} percent of {drawn['paths']:,} draws",
        f"have a correlation of {np.mean(drawn['correlation']):.2f}",
        f"is {100 * centred['holdout']['nominal']['size']:.1f} percent at a nominal 2.5, and "
        f"{100 * centred['one of three']['nominal']['size']:.1f} percent if one year",
        f"in {signs['all']['positive']} of {signs['all']['months']} months, with a one-sided "
        f"$p$-value of {signs['all']['p']:.4f}",
        f"with a $p$-value of {signs['years, january revision']['p']:.3f}",
        f"permitting drift gives a slope of {alone['slope']:.2f} in the holdout with a set from "
        f"{alone['set'][0][0]:.2f} to {alone['set'][0][1]:.2f}, and "
        f"{parts['development']['drift alone']['slope']:.2f} and "
        f"{parts['validation']['drift alone']['slope']:.2f} in the two earlier periods",
        f"gives a slope of {made['gradual']['slope']:.2f} and leads H4 to reject in "
        f"{100 * made['gradual']['h4']:.0f} percent",
        f"In 2020 only {100 * inside_2020:.0f} percent of returns lie in their 90 percent "
        "intervals",
        f"against {100 * versions['as in the study']['inside_90']:.0f} percent over the holdout",
    ]


def plain(text: str) -> str:
    """Letters, digits and signs, the same for LaTeX and for the text of a PDF."""
    text = re.sub(r"\\ge(?![a-z])", "\u2265", text)
    text = unicodedata.normalize("NFKC", text).replace("\u2212", "-")
    text = re.sub(r"\\(?:textbf|hat|[,; ])|[$\\{}_\s]", "", text)
    return re.sub(r"(?<=[^\W\d])-(?=[^\W\d])", "", text)


def pdf_text(path: str = "paper/main.pdf") -> str:
    command = ["pdftotext", "-raw", path, "-"]
    text = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    return plain(re.sub(r"\n\d+\n\f", "\n", text))  # without the page numbers


def table_rows() -> list[str]:
    """The rows of every table, as scripts/paper_tables.py writes them from the results."""
    with tempfile.TemporaryDirectory() as folder:
        paper_tables.write(Path(folder))
        lines = [x for f in sorted(Path(folder).iterdir()) for x in f.read_text().splitlines()]
    return [x[:-2].replace("&", " ") for x in lines if x.endswith(r"\\")]


if __name__ == "__main__":
    text, found, rows = pdf_text(), claims(), table_rows()
    missing = [x for x in found + rows if plain(x) not in text]
    if missing:
        raise SystemExit("not in the paper:\n" + "\n".join(missing))
    print(f"{len(found)} statements and {len(rows)} table rows agree with the stored results")
