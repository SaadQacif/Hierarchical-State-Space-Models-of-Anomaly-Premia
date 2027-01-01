"""Draw the figures of the paper from the stored results: python scripts/paper_figures.py"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path("paper/figures")
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"
STYLE = {
    "font.family": "serif",
    "font.serif": ["cmr10"],
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "font.size": 9,
    "axes.edgecolor": MUTED,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": INK,
    "axes.labelcolor": INK,
    "pdf.fonttype": 3,
}


def load(name: str) -> dict:
    return json.loads(Path(f"results/{name}.json").read_text())


def periods(axis, top: float) -> None:
    for edge in (2009.5, 2014.5):
        axis.axvline(edge, color=MUTED, lw=0.6, ls=(0, (4, 3)))
    for at, label in ((1999.5, "development"), (2012, "validation"), (2020, "holdout")):
        axis.text(at, top, label, ha="center", va="bottom", color=MUTED, fontsize=8)


def paths() -> None:
    rows = load("paths")
    years = [int(y) for y in rows]
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.6, 2.7), layout="constrained")
    left.plot(years, [r["gamma"] for r in rows.values()], color=ORANGE, lw=2)
    left.set_ylabel(r"estimated yearly rate of drift, $\hat\gamma$")
    left.set_ylim(0, 0.04)
    periods(left, 0.0402)
    right.axhline(0, color=MUTED, lw=0.6)
    right.plot(
        years,
        [r["realised"] for r in rows.values()],
        "o",
        ms=3.5,
        color=MUTED,
        mec="white",
        mew=0.5,
        label="realised",
    )
    right.plot(years, [r["static"] for r in rows.values()], color=BLUE, lw=2, label="static")
    right.plot(years, [r["drift"] for r in rows.values()], color=ORANGE, lw=2, label="drifting")
    right.set_ylabel("average monthly Sharpe ratio")
    right.set_ylim(-0.2, 0.6)
    periods(right, 0.605)
    right.legend(frameon=False, loc="upper right", fontsize=8, borderaxespad=0.2)
    for axis in (left, right):
        axis.grid(axis="y", color=GRID, lw=0.6)
        axis.set_axisbelow(True)
        axis.set_xlim(1989, 2026)
        axis.set_xticks([1990, 2000, 2010, 2020])
    fig.savefig(OUT / "paths.pdf", metadata={"CreationDate": None})


def slopes() -> None:
    rows = []
    labels = {
        "development": "1990 to 2009",
        "validation": "2010 to 2014",
        "holdout": "2015 to 2025",
    }
    for name, label in labels.items():
        r = load(name)["primary"]
        rows.append((label, r["slope"], r["set"], BLUE if name != "holdout" else ORANGE))
    rows.append(None)
    for name, r in load("ablations_holdout").items():
        if name != "as in the study":
            rows.append((name, r["slope"], r["set"], MUTED))
    fig, axis = plt.subplots(figsize=(6.0, 3.3), layout="constrained")
    ticks = []
    for k, row in enumerate(rows):
        if row is None:
            continue
        label, slope, pieces, color = row
        for low, high in pieces:
            axis.plot([low, high], [-k, -k], color=color, lw=2, solid_capstyle="round")
        axis.plot(slope, -k, "o", ms=6, color=color, mec="white", mew=1)
        ticks.append((-k, label))
    for at in (0.0, 0.5, 1.0):
        axis.axvline(at, color=MUTED if at == 0 else GRID, lw=0.8, zorder=0)
    axis.text(1.32, -1, "study design,\nby period", color=INK, fontsize=8, va="center")
    axis.text(1.32, -8, "one element changed,\n2015 to 2025", color=INK, fontsize=8, va="center")
    axis.set_yticks([t for t, _ in ticks], [label for _, label in ticks])
    axis.tick_params(axis="y", length=0)
    axis.spines["left"].set_visible(False)
    axis.set_xlim(-0.75, 1.75)
    axis.set_xticks([-0.5, 0, 0.5, 1.0])
    axis.set_xlabel(r"slope $\hat\beta$ with its 95 percent confidence set")
    fig.savefig(OUT / "slopes.pdf", metadata={"CreationDate": None})


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        paths()
        slopes()
