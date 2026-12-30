"""The data structure every model reads: a monthly panel with publication metadata."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

IN_SAMPLE, POST_SAMPLE, POST_PUBLICATION = 0, 1, 2
MIN_MONTHS = 60


@dataclass(frozen=True)
class Panel:
    """Volatility-scaled long-short returns.

    ``y`` has one row per month and one column per anomaly, with NaN where a series does not
    exist. ``year`` is the calendar year of each row; rows are consecutive months. An anomaly is
    in sample up to December of ``sample_end``, between sample and publication up to December of
    ``published``, and published from the January after that. Only the year of publication is on
    record, so this is the first month in which every paper of that year was certainly public.
    ``weight`` is the precision of a month relative to the noise covariance, one by default.
    """

    y: np.ndarray
    year: np.ndarray
    sample_end: np.ndarray
    published: np.ndarray
    cluster: np.ndarray
    weight: np.ndarray = None  # type: ignore[assignment]  # ones if not given

    def __post_init__(self) -> None:
        months, n = self.y.shape
        if self.weight is None:
            object.__setattr__(self, "weight", np.ones(months))
        if self.weight.shape != (months,) or not np.all(
            np.isfinite(self.weight) & (self.weight > 0)
        ):
            raise ValueError("weight needs one positive finite entry per row of y")
        if self.year.shape != (months,):
            raise ValueError("year needs one entry per row of y")
        if not np.issubdtype(self.year.dtype, np.integer):
            raise ValueError("year must hold integers")
        step = np.diff(self.year)
        if np.any(step < 0) or np.any(step > 1):
            raise ValueError("rows must be consecutive months in time order")
        _, rows = np.unique(self.year, return_counts=True)
        if np.any(rows > 12) or np.any(rows[1:-1] != 12):
            raise ValueError("every year needs twelve rows, except a partial first or last one")
        for name in ("sample_end", "published", "cluster"):
            if getattr(self, name).shape != (n,):
                raise ValueError(f"{name} needs one entry per column of y")
        if np.any(self.published < self.sample_end):
            raise ValueError("an anomaly cannot be published before its sample ends")
        if np.any(np.isinf(self.y)):
            raise ValueError("y may hold NaN for missing months but not infinities")

    @property
    def n(self) -> int:
        return self.y.shape[1]

    def stage(self) -> np.ndarray:
        """0 in sample, 1 between sample end and publication, 2 after publication."""
        year = self.year[:, None]
        return (year > self.sample_end).astype(np.int8) + (year > self.published).astype(np.int8)

    def weighted(self, weight: np.ndarray) -> Panel:
        return replace(self, weight=weight)

    def columns(self, pick: np.ndarray) -> Panel:
        """The panel of the anomalies ``pick``, in that order."""
        return Panel(
            self.y[:, pick],
            self.year,
            self.sample_end[pick],
            self.published[pick],
            self.cluster[pick],
            self.weight,
        )

    def eligible(self, year: int, min_months: int = MIN_MONTHS) -> np.ndarray:
        """Anomalies that may be forecast from 1 January of ``year``.

        They were published in an earlier year and have at least ``min_months`` observed months.
        """
        months = np.sum(~np.isnan(self.y[self.year < year]), axis=0)
        return (self.published < year) & (months >= min_months)

    def known_at(self, year: int, min_months: int = MIN_MONTHS) -> Panel:
        """What a forecaster holds on 1 January of ``year``.

        Rows stop at the previous December and columns are the eligible anomalies.
        """
        rows, columns = self.year < year, self.eligible(year, min_months)
        return Panel(
            self.y[np.ix_(rows, columns)],
            self.year[rows],
            self.sample_end[columns],
            self.published[columns],
            self.cluster[columns],
            self.weight[rows],
        )


@dataclass(frozen=True)
class Block:
    """Consecutive months of one calendar year with the same series present."""

    year: int
    weight: np.ndarray
    present: np.ndarray
    stage: np.ndarray
    mean: np.ndarray
    scatter: np.ndarray | None

    @property
    def months(self) -> int:
        return self.weight.size

    @property
    def precision(self) -> float:
        return float(self.weight.sum())


def blocks(panel: Panel, scatter: bool = False) -> list[Block]:
    """Compress a panel into sufficient statistics.

    Expected returns are constant within a calendar year in the model, and the stage of an
    anomaly changes only on 1 January, so within a block the monthly returns are independent
    draws with one mean. Their weighted average is sufficient for that mean. ``scatter`` keeps the
    within-block deviations, which enter the likelihood only through the noise covariance.
    """
    stage = panel.stage()
    seen = ~np.isnan(panel.y)
    out: list[Block] = []
    start = 0
    for t in range(1, len(panel.year) + 1):
        if (
            t < len(panel.year)
            and panel.year[t] == panel.year[start]
            and np.array_equal(seen[t], seen[start])
        ):
            continue
        present = np.flatnonzero(seen[start])
        rows = panel.y[start:t][:, present]
        weight = panel.weight[start:t]
        mean = weight @ rows / weight.sum() if present.size else np.empty(0)
        out.append(
            Block(
                int(panel.year[start]),
                weight,
                present,
                stage[start, present],
                mean,
                rows - mean if scatter and present.size else None,
            )
        )
        start = t
    return out
