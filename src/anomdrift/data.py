"""Returns of the Open Source Asset Pricing release, from the published file to a panel.

The file is read at run time and stays out of the repository. Its digest is recorded on the first
download and compared ever after. Months from 2015 on are the holdout. Nothing here returns them
unless the preregistration has been frozen, see ``holdout_is_open``.
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from pyarrow import dataset

from anomdrift.panel import Panel

RELEASE = "Data-Release-2026.10"
URL = (
    "https://huggingface.co/datasets/OpenSourceAP/CrossSection/resolve/"
    f"{RELEASE}/Portfolios/Full%20Sets%20OP/PredictorPortsFull.parquet"
)
FILE = "PredictorPortsFull.parquet"
FIRST_YEAR, HOLDOUT, LAST_YEAR = 1963, 2015, 2025
DECAY, START_MONTHS = 0.97, 24
DIGESTS, FREEZE = Path("data_digests.json"), Path("FREEZE.json")
PROTOCOL = Path("PREREGISTRATION.md")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(folder: Path = Path("data"), record: Path = DIGESTS) -> Path:
    """The returns file, downloaded once. A file that changes later is refused."""
    path = folder / FILE
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=300) as reply:
            path.write_bytes(reply.read())
    found = digest(path)
    known = json.loads(record.read_text()) if record.exists() else {}
    if FILE not in known:
        known[FILE] = {"sha256": found, "source": URL, "retrieved": date.today().isoformat()}
        record.write_text(json.dumps(known, indent=1) + "\n")
    elif known[FILE]["sha256"] != found:
        raise ValueError(f"{path} has SHA-256 {found}, recorded was {known[FILE]['sha256']}")
    return path


def holdout_is_open(freeze: Path = FREEZE, protocol: Path = PROTOCOL) -> bool:
    """Whether a freeze is on record for the preregistration exactly as it stands.

    ``FREEZE.json`` is written by hand at the freeze. It names the digest of the document, so a
    later edit of the document closes the holdout again.
    """
    if not (freeze.exists() and protocol.exists()):
        return False
    text = protocol.read_bytes().replace(b"\r\n", b"\n")
    return json.loads(freeze.read_text()).get("sha256") == hashlib.sha256(text).hexdigest()


def read_returns(path: Path, last_year: int, open_holdout: bool | None = None) -> pd.DataFrame:
    """Monthly long-short returns in percent, one column per predictor, through ``last_year``.

    Later rows are filtered out while the file is read, so they never reach the caller.
    """
    if open_holdout is None:
        open_holdout = holdout_is_open()
    if last_year >= HOLDOUT and not open_holdout:
        raise PermissionError(
            f"months from {HOLDOUT} on are the holdout, which opens with the freeze"
        )
    source = dataset.dataset(path)
    end = pa.scalar(date(last_year + 1, 1, 1)).cast(source.schema.field("date").type)
    rows = (dataset.field("port") == "LS") & (dataset.field("date") < end)
    table = source.to_table(columns=["signalname", "date", "ret"], filter=rows).to_pandas()
    return tidy(table.assign(month=pd.to_datetime(table["date"]).dt.to_period("M")))


def tidy(table: pd.DataFrame) -> pd.DataFrame:
    """Checks on the long table, then one row per calendar month without gaps."""
    if table.empty:
        raise ValueError("no long-short return was found")
    if table.duplicated(["signalname", "month"]).any():
        raise ValueError("a predictor has two returns in one month")
    if np.isinf(table["ret"]).any():
        raise ValueError("returns may be missing but not infinite")
    wide = table.pivot(index="month", columns="signalname", values="ret").sort_index()
    wide = wide.reindex(pd.period_range(wide.index[0], wide.index[-1], freq="M"))
    spread = float(wide.std().median())
    if not 0.5 < spread < 20.0:
        raise ValueError(f"the median monthly deviation is {spread:.3g}, so units are not percent")
    return wide.astype(float)


def scale(returns: np.ndarray, decay: float = DECAY, start: int = START_MONTHS) -> np.ndarray:
    """Each return divided by a volatility known one month earlier.

    The variance starts as the mean square of the first ``start`` observed months, which are
    dropped, and then follows v <- decay * v + (1 - decay) * r^2 over observed months. The mean is
    not subtracted, as usual at monthly frequency, where it is small next to the deviation.
    """
    out = np.full(returns.shape, np.nan)
    for j in range(returns.shape[1]):
        rows = np.flatnonzero(~np.isnan(returns[:, j]))
        if rows.size <= start:
            continue
        r = returns[rows, j]
        variance = np.mean(r[:start] ** 2)
        for k in range(start, rows.size):
            if variance <= 0:
                raise ValueError("a series is constant at zero, so it has no scale")
            out[rows[k], j] = r[k] / np.sqrt(variance)
            variance = decay * variance + (1.0 - decay) * r[k] ** 2
    return out


@dataclass(frozen=True)
class Study:
    """The panel with the names of its columns."""

    panel: Panel
    names: tuple[str, ...]


def build(wide: pd.DataFrame, table: pd.DataFrame, last_year: int) -> Study:
    """Scaled panel from January 1963 to December of ``last_year`` in the order of ``table``."""
    names = tuple(table["acronym"])
    absent, extra = set(names) - set(wide.columns), set(wide.columns) - set(names)
    if absent or extra:
        raise ValueError(f"names differ from the documentation: {sorted(absent | extra)}")
    months = pd.period_range(f"{FIRST_YEAR}-01", f"{last_year}-12", freq="M")
    if wide.index[-1] < months[-1]:
        raise ValueError(f"the returns end in {wide.index[-1]}, before December {last_year}")
    scaled = pd.DataFrame(scale(wide[list(names)].to_numpy()), index=wide.index)
    y = scaled.reindex(months).to_numpy()
    panel = Panel(
        y,
        months.year.to_numpy(),
        table["sample_end"].to_numpy(),
        table["published"].to_numpy(),
        table["cluster"].to_numpy(),
    )
    return Study(panel, names)


def coverage(study: Study, table: pd.DataFrame) -> dict:
    """What is missing, by anomaly and year. No return enters the report."""
    y, year = study.panel.y, study.panel.year
    seen, months = ~np.isnan(y), len(year)
    starts = np.maximum(table["sample_start"].to_numpy(), FIRST_YEAR)
    empty, gaps, early, late = [], {}, {}, {}
    for j, name in enumerate(study.names):
        rows = np.flatnonzero(seen[:, j])
        if rows.size == 0:
            empty.append(name)
            continue
        missing = int(rows[-1] - rows[0] + 1 - rows.size)
        if missing:
            gaps[name] = missing
        if rows[-1] < months - 1:
            early[name] = int(year[rows[-1]])
        if year[rows[0]] > starts[j] + START_MONTHS // 12 + 1:
            late[name] = int(year[rows[0]])
    years = range(1990, int(year[-1]) + 2)
    return {
        "months": months,
        "anomalies": study.panel.n,
        "without_any_month": empty,
        "gaps_inside_history": gaps,
        "last_year_if_early": early,
        "first_year_if_late": late,
        "eligible": {a: int(study.panel.eligible(a).sum()) for a in years},
    }
