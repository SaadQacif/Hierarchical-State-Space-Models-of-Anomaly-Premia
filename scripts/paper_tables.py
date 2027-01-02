"""Write the tables of the paper from the stored results: python scripts/paper_tables.py

The LaTeX files in paper/tables are not committed, because the repository holds the paper as a PDF.
scripts/check_paper.py compares their rows with those of paper/main.pdf.
"""

import json
from pathlib import Path

import numpy as np
from scipy.stats import ttest_1samp

from anomdrift.processes import PROCESSES

OUT = Path("paper/tables")
APPENDIX = ("yearly", "calibrated", "processes_tests", "processes_scores")
SHORT = {
    "breaks": "one break, 40 percent of series",
    "regimes": "common premium with two levels",
    "correlation": "correlation with two levels",
    "mixed_rates": "no drift for half, else 20 or 5 years",
}


def table(name: str, columns: str, head: list[str], rows: list[list[str]], caption: str) -> None:
    at = "!ht" if name in APPENDIX else "t"
    lines = [
        "% written by scripts/paper_tables.py",
        rf"\begin{{table}}[{at}]\centering\footnotesize\setlength{{\tabcolsep}}{{3.5pt}}",
        rf"\caption{{{caption}}}\label{{tab:{name}}}",
        rf"\begin{{tabular}}{{{columns}}}\toprule",
        " & ".join(head) + r" \\ \midrule",
        *(" & ".join(row) + r" \\" for row in rows),
        r"\bottomrule\end{tabular}\end{table}",
    ]
    (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n")


def load(name: str) -> dict:
    return json.loads(Path(f"results/{name}.json").read_text())


def identification() -> None:
    rows = []
    for half_life, r in load("identification").items():
        bound = r["tied"]["adjusted"]
        cells = [f"{bound[k]:.4f}" for k in ("gamma", "v_cluster", "v_own")]
        cells += [f"{bound[k]:.3f}" for k in ("haircut_sample", "haircut_published")]
        free = r["free"]["adjusted"]["v_common"]
        rows.append([half_life, *cells, r"$\ge 1.42$" if half_life == "none" else f"{free:.4f}"])
    head = ["Half-life, years", r"$\gamma$", "$v_c$", "$v_o$", "$s$", "$p$", "$v_g$, if free"]
    table(
        "identification",
        "lrrrrrr",
        head,
        rows,
        "Lower bounds for the standard deviation of unbiased estimates at the dates of the real "
        "panel, all parameters unknown and noise known. True values are $v_c=v_g=0.0025$, "
        "$v_o=0.0049$, $s=0.26$ and $p=0.58$. The last entry of the first row is the bound of "
        r"Proposition~\ref{prop:common}. Covariance of the score over 200 panels per row.",
    )


def inference() -> None:
    tests = ["year t", "moving 6", "stationary 6", "wild 6", "moving 12", "moving 24"]
    rows = []
    for name, r in load("inference").items():
        worst = [max(r["tests"][t]["above_truth"], r["tests"][t]["below_truth"]) for t in tests]
        rows.append([name, *(f"{100 * w:.1f}" for w in worst)])
    head = ["Process", "Yearly $t$", "Moving 6", "Stationary 6", "Wild 6", "Moving 12", "Moving 24"]
    table(
        "inference",
        "lrrrrrr",
        head,
        rows,
        "Larger of the two one-sided rejection rates of the true slope, in percent, at a nominal "
        "2.5 percent. Numbers after the bootstraps are block lengths in months. 8,000 panels per "
        "row, standard error about 0.2.",
    )


def processes() -> None:
    record = load("processes")
    tests, scores = [], []
    for name in PROCESSES:
        r = record[name]
        label = SHORT.get(name, PROCESSES[name].note)
        cells = [f"{r['slope']:.2f} ({r['slope_se']:.2f})".replace("-", "$-$")]
        cells += [f"{100 * r[k][0]:.0f} ({100 * r[k][1]:.0f})" for k in ("h1", "h2", "covers")]
        cells += [f"{100 * r['bounded'][0]:.0f}", f"{100 * r['h4']:.0f} ({100 * r['h4_se']:.0f})"]
        tests.append([label, *cells])
        joint, marginal = r["gain_joint"], r["gain_marginal"]
        inside = (r["static_inside"][0], r["drift_inside"][0])
        cells = [f"{1000 * v:.3f} ({1000 * se:.3f})" for v, se in (joint, marginal)]
        cells += [f"{100 * r['gain_squared_error'][0]:.3f}"]
        cells += [f"{100 * inside[0]:.1f}", f"{100 * inside[1]:.1f}"]
        cells += [f"{r['drift_distance'][0]:.2f}"]
        scores.append([label, *(c.replace("-", "$-$") for c in cells)])
    panels = {record[name]["panels"] for name in PROCESSES}
    count = (
        f"{panels.pop()} panels planned per process, Monte Carlo standard errors in parentheses."
    )
    head = ["Process", "Slope", "H1", "H2", "Coverage", "Bounded", "H4"]
    table(
        "processes_tests",
        "lrrrrrr",
        head,
        tests,
        "The tests on synthetic panels. The slope is the population value under each process. The "
        "other columns are percentages of panels: support for H1 and H2 at a one-sided 0.025, the "
        "95 percent set containing the slope, the set being bounded, and rejection by the "
        f"bootstrap test of H4 at 0.025. {count}",
    )
    head = ["Process", "Joint", "Marginal", "Sq.\\ error", "Static", "Drifting", "Distance"]
    table(
        "processes_scores",
        "lrrrrrr",
        head,
        scores,
        "Forecasts on synthetic panels. The first three columns are the drifting minus the static "
        "score per anomaly-month, log densities times 1,000 and squared error times "
        "100. The next two give the share of months inside the 90 percent "
        "interval and the last the scaled squared distance, which is one if calibrated. " + count,
    )


def interval(pairs: list[list[float]]) -> str:
    return " and ".join(f"[{a:.2f}, {b:.2f}]" for a, b in pairs).replace("-", r"$-$")


PERIODS = {
    "development": "1990 to 2009",
    "validation": "2010 to 2014",
    "holdout": r"\textbf{2015 to 2025}",
}


def main_result() -> None:
    rows = []
    for name, label in PERIODS.items():
        r = load(name)
        first = r["primary"]
        rows.append(
            [
                label,
                name,
                f"{first['slope']:.2f}",
                interval(first["set"]),
                f"{first['p_above_zero']:.4f}",
                f"{first['p_above_half']:.2f}",
                interval(r["bootstrap"]["set"]),
                f"{r['weighted']['slope']:.2f} {interval(r['weighted']['set'])}",
            ]
        )
    head = ["Forecasts for", "Role", r"$\hat\beta$", r"95\% set", r"$p$, $\beta\le0$"]
    head += [r"$p$, $\beta\le\frac12$", "Bootstrap set", "Weighted by calmness"]
    table(
        "main",
        "llrlrrll",
        head,
        rows,
        "Slope of realised errors on forecast revisions. The set and the one-sided $p$-values come "
        "from the $t$ test on calendar-year averages. The bootstrap uses moving blocks of six "
        "months. Only the last row is confirmatory.",
    )


def accuracy() -> None:
    names = {
        "drift": "drifting model",
        "static": "static model",
        "static, discounted": "static, discounted, half-life 2 years",
        "publication-adjusted mean": "average kept since publication",
        "static, no haircuts": "static without haircuts",
        "expanding mean": "own average",
        "discoveries": "own average of discoveries, else zero",
        "zero": "zero",
    }
    found = {name: load(name) for name in PERIODS}
    rows = []
    for key, label in names.items():
        cells = [f"{100 * found[p]['yearly_error'][key]:.2f}" for p in PERIODS]
        tested = found["holdout"]["H3_p_values"].get(key)
        rows.append([label, *cells, f"{tested['raw']:.2f}" if tested else ""])
        rows[-1].append(f"{tested['holm']:.2f}" if tested else "")
    head = ["Forecast", "1990--2009", "2010--2014", "2015--2025", "$p$", "Holm"]
    table(
        "accuracy",
        "lrrrrr",
        head,
        rows,
        "Mean squared error of the forecast of a calendar-year average, made on 1 January, times "
        "100. The one-sided $p$-values are for the hypothesis that the drifting model has the "
        "lower error in the holdout. The sequence of tests did not reach them.",
    )


def variants() -> None:
    early, late = load("ablations_validation"), load("ablations_holdout")
    rows = []
    for name, r in late.items():
        error = r["yearly_error"]
        cells = [f"{early[name]['slope']:.2f}", f"{r['slope']:.2f}", interval(r["set"])]
        cells += [f"{r['gamma']['2025']:.3f}", f"{100 * error['static']:.2f}"]
        cells += [f"{100 * error['drift']:.2f}", f"{r['distance']:.2f}"]
        rows.append([name, *(c.replace("-", "$-$", 1) if c[0] == "-" else c for c in cells)])
    head = ["Version", "Slope", "Slope", r"95\% set", r"$\hat\gamma$", "Static", "Drifting"]
    table(
        "variants",
        "lrrlrrrr",
        [*head, "Distance"],
        rows,
        "Versions that change one element in both models. The first slope is for 2010 to 2014 and "
        "everything else for 2015 to 2025. $\\hat\\gamma$ is the rate in January 2025. Errors are "
        "those of Table~\\ref{tab:accuracy}. The distance is the scaled squared distance of "
        "returns from the drifting forecast, one if calibrated.",
    )


def calibrated() -> None:
    names = {"constant": "constant", "slow": "half-life 100", "estimated": "estimated rate"}
    rows = []
    for key, r in load("calibrated").items():
        cells = [f"{100 * r[h][0]:.0f} ({100 * r[h][1]:.0f}, {100 * r[h][2]:.0f})" for h in HS]
        rows.append([names[key], str(r["panels"]), *cells, f"{r['gamma']:.3f}"])
    table(
        "calibrated",
        "lrrrrr",
        ["Expected returns", "Panels", *HS, r"Median $\hat\gamma$"],
        rows,
        "The tests on panels drawn from the model fitted to returns up to 2009, with real residual "
        "months. Percentages of panels in which a hypothesis is supported, with exact 95 percent "
        "intervals.",
    )


def yearly() -> None:
    rows = []
    for year, r in load("paths").items():
        if r["period"] != "holdout":
            continue
        cells = [f"{r[k]:.3f}" for k in ("gamma", "static", "drift", "realised")]
        cells += [f"{r['a']:.2f}", f"{r['b']:.2f}"]
        cells = [c.replace("-", "$-$") for c in cells]
        rows.append([year, str(r["anomalies"]), *cells])
    head = ["Year", "Anomalies", r"$\hat\gamma$", "Static", "Drifting", "Realised"]
    table(
        "yearly",
        "rrrrrrrr",
        [*head, r"$\bar a$", r"$\bar b$"],
        rows,
        "The holdout by year, for the anomalies with returns in it. Static, "
        "drifting and realised are averages over anomalies of the "
        "January forecast and of the average scaled return that followed. $\\bar a$ and $\\bar b$ "
        "are the yearly averages of the terms of the slope, whose ratio of sums is $\\hat\\beta$.",
    )


def parts() -> None:
    record = load("paths")
    rows = []
    for name, label in PERIODS.items():
        years = [r for r in record.values() if r["period"] == name]
        cells = [f"{np.mean([r[k] for r in years]):.3f}" for k in ("static", "drift", "realised")]
        for part in ("common", "cross"):
            product = np.array([r[f"{part}_product"] for r in years])
            square = np.array([r[f"{part}_square"] for r in years])
            p = ttest_1samp(product, 0.0, alternative="greater").pvalue
            cells += [f"{product.sum() / square.sum():.2f}", f"{p:.4f}"]
        rows.append([label.replace(r"\textbf{", "").rstrip("}"), *cells])
    head = ["Forecasts for", "Static", "Drifting", "Realised", "Common", "$p$", "Cross-section"]
    table(
        "parts",
        "lrrrrrrr",
        [*head, "$p$"],
        rows,
        "Exploratory split of the January forecasts. The first three columns are averages over "
        "anomalies and years. The slopes regress the error of the static forecast of a yearly "
        "average on the revision, without weights, once for the average over anomalies and once "
        "for deviations from it. One-sided $p$-values from yearly products.",
    )


def signed(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}".replace("-", "$-$")


def split() -> None:
    rows = []
    for name, label in PERIODS.items():
        r = load("revision_parts")[name]
        for step, text in (
            ("all", "revision of the study"),
            ("drift alone", "drift, parameters held"),
            ("parameters alone", "parameters, no drift"),
        ):
            part = {"drift alone": "drift", "parameters alone": "parameters"}.get(step)
            share = r["share of the product"][part] if part else 1.0
            first = label.replace(r"\textbf{", "").rstrip("}") if step == "all" else ""
            cells = [signed(r[step]["slope"]), interval(r[step]["set"])]
            cells += [f"{r[step]['p_above_zero']:.4f}", signed(100 * share, 0)]
            rows.append([first, text, *cells])
    table(
        "split",
        "llrlrr",
        ["Forecasts for", "Step", "Slope", r"95\% set", r"$p$, $\beta\le0$", "Share"],
        rows,
        "Exploratory split of the revision into the step due to re-estimated parameters and the "
        "step due to drift. Each slope refers to the error of the forecast from which the step is "
        "taken. The share is the part, in percent, that a step contributes to the sum of products "
        "of revision and error.",
    )


def noise() -> None:
    names = {
        "as in the study": "shocks and specific share (study)",
        "no specific share": "shocks, no specific share",
        "neither shocks nor share": "neither",
        "uncorrelated noise": "uncorrelated across anomalies",
    }
    found = [load(f"ablations_{p}") for p in PERIODS]
    rows = []
    for key, label in names.items():
        cells = [f"{list(d[key]['gamma'].values())[-1]:.3f}" for d in found]
        cells += [f"{d[key]['distance']:.2f}" for d in found]
        cells += [signed(d[key]["slope"]) for d in found]
        rows.append([label, *cells])
    ends = ["2009", "2014", "2025"]
    spans = [r"\multicolumn{3}{c}{" + t + "}" for t in ("Rate", "Distance", "Slope")]
    table(
        "noise",
        "lrrrrrrrrr",
        [" & ".join(["", *spans]) + r" \\ Description of the noise", *ends, *ends, *ends],
        rows,
        "The model under four descriptions of the noise, for the periods ending in 2009, 2014 and "
        "2025. The first three columns are the estimated rate of drift in the last January of the "
        "period, the next three the scaled squared distance of returns from the drifting "
        "forecast, one if calibrated, and the last three the slope.",
    )


WORLDS = {
    "estimated, random months": "estimated, random months",
    "estimated, moving conditions": "estimated, moving conditions",
    "estimated, moving conditions, hidden years": "estimated, worst years hidden",
    "held, model noise": "held, noise of the model",
    "held, random months": "held, random months",
    "held, moving conditions": "held, moving conditions",
    "estimated, moving conditions, gradual decline": "estimated, gradual decline",
    "held, model noise, drift": "held, drift, noise of the model",
    "held, random months, drift": "held, drift, random months",
}


def size() -> None:
    record = load("size")
    rows = []
    for name, label in WORLDS.items():
        r = record[name]
        cells = [f"{r['panels']:,}", f"{r['differ']:,}"]
        digits = 2 if r["slope_se"] > 0.1 else 3
        cells.append(f"{signed(r['slope'])} ({r['slope_se']:.{digits}f})")
        k, low, high = (100 * v for v in r["H1"])
        cells += [f"{k:.1f} ({low:.1f}, {high:.1f})", f"{100 * r['H2'][0]:.1f}"]
        cells.append(f"{100 * r['covers'][0]:.1f}")
        zero = r.get("drift_rejects_zero")
        cells.append("" if zero is None else f"{100 * zero[0]:.1f}")
        rows.append([label, *cells])
    table(
        "size",
        "lrrrrrrr",
        ["World", "Panels", "Revised", "Slope", "H1", "H2", "Coverage", "$\\gamma=0$"],
        rows,
        "The tests with the frozen model, with parameters estimated anew each January or held at "
        "the fit to returns up to 2009. Expected returns are constant in the first six rows, have "
        "a gradual decline at publication in the seventh and drift in the last two. Revised is the "
        "number of panels in which the two forecasts differ at all. The slope is the ratio of the "
        "average moments with its standard error, from panels that are not used for the coverage. "
        "The next columns are percentages of panels in which H1 is supported, with an exact 95 "
        "percent interval, in which H2 is supported and in which the 95 percent set contains that "
        "slope, and the last one is the percentage in which the likelihood ratio rejects zero "
        "drift. Without drift the nominal rate of H1 is 2.5.",
    )


HS = ("H1", "H2", "H4")


def write(out: Path) -> None:
    global OUT
    OUT = out
    OUT.mkdir(parents=True, exist_ok=True)
    identification()
    inference()
    processes()
    main_result()
    accuracy()
    variants()
    calibrated()
    yearly()
    parts()
    split()
    noise()
    size()


if __name__ == "__main__":
    write(OUT)
