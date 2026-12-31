"""Write the tables of the paper from the stored results: python scripts/paper_tables.py"""

import json
from pathlib import Path

from anomdrift.processes import PROCESSES

OUT = Path("paper/tables")
SHORT = {
    "breaks": "one break, 40 percent of series",
    "regimes": "common premium with two levels",
    "correlation": "correlation with two levels",
    "mixed_rates": "no drift for half, else 20 or 5 years",
}


def table(name: str, columns: str, head: list[str], rows: list[list[str]], caption: str) -> None:
    lines = [
        "% written by scripts/paper_tables.py",
        r"\begin{table}[t]\centering\footnotesize\setlength{\tabcolsep}{3.5pt}",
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
        cells = [f"{r['slope']:.2f} ({r['slope_se']:.2f})"]
        cells += [f"{100 * r[k][0]:.0f} ({100 * r[k][1]:.0f})" for k in ("h1", "h2", "covers")]
        cells += [f"{100 * r['bounded'][0]:.0f}", f"{100 * r['h4']:.0f} ({100 * r['h4_se']:.0f})"]
        tests.append([label, *cells])
        joint, marginal = r["gain_joint"], r["gain_marginal"]
        inside = (r["static_inside"][0], r["drift_inside"][0])
        scores.append(
            [
                label,
                f"{1000 * joint[0]:.3f} ({1000 * joint[1]:.3f})",
                f"{1000 * marginal[0]:.3f} ({1000 * marginal[1]:.3f})",
                f"{100 * r['gain_squared_error'][0]:.3f}",
                f"{100 * inside[0]:.1f}",
                f"{100 * inside[1]:.1f}",
                f"{r['drift_distance'][0]:.2f}",
            ]
        )
    panels = {record[name]["panels"] for name in PROCESSES}
    count = f"{panels.pop()} panels per process, Monte Carlo standard errors in parentheses."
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


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    identification()
    inference()
    processes()
