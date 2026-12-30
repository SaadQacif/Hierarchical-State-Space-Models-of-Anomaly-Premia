"""The data pipeline on made-up files with the layout of the release."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from anomdrift import data
from anomdrift.baselines import Models, yearly_errors
from anomdrift.panel import Panel

NAMES = ["Alpha", "Beta", "Gamma", "Delta", "Omega"]
TABLE = pd.DataFrame(
    {
        "acronym": NAMES,
        "sample_start": [1963, 1965, 1963, 1970, 1963],
        "sample_end": [1975, 1978, 1972, 1980, 1974],
        "published": [1977, 1980, 1974, 1984, 1976],
        "cluster": [0, 0, 1, 1, 2],
    }
)


def table(last: int = 2020, seed: int = 0) -> pd.DataFrame:
    """Long format as published: every portfolio, last trading day of the month, percent."""
    rng = np.random.default_rng(seed)
    rows = []
    for name, start in zip(NAMES, TABLE["sample_start"], strict=True):
        months = pd.period_range(f"{start - 1}-06", f"{last}-12", freq="M")
        when = pd.date_range(months[0].to_timestamp(), periods=len(months), freq="BME")
        for port in ("01", "10", "LS"):
            ret = rng.normal(0.5, 3.0, len(months))
            rows.append(pd.DataFrame({"signalname": name, "port": port, "date": when, "ret": ret}))
    return pd.concat(rows, ignore_index=True)


@pytest.fixture(params=["date", "timestamp"])
def file(tmp_path, request):
    out = table()
    if request.param == "date":
        out["date"] = out["date"].dt.date
    path = tmp_path / data.FILE
    out.to_parquet(path)
    return path


def test_the_holdout_is_closed(file, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(PermissionError):
        data.read_returns(file, 2015)
    wide = data.read_returns(file, 2014)
    assert str(wide.index[-1]) == "2014-12"


def test_the_freeze_opens_it_only_for_the_document_as_frozen(tmp_path):
    protocol, freeze = tmp_path / "P.md", tmp_path / "F.json"
    protocol.write_bytes(b"rules\n")
    assert not data.holdout_is_open(freeze, protocol)
    freeze.write_text(json.dumps({"sha256": hashlib.sha256(b"rules\n").hexdigest()}))
    assert data.holdout_is_open(freeze, protocol)
    protocol.write_bytes(b"rules\r\n")  # the same text checked out on Windows
    assert data.holdout_is_open(freeze, protocol)
    protocol.write_bytes(b"other rules\n")
    assert not data.holdout_is_open(freeze, protocol)


def test_only_long_short_rows_are_read(file):
    wide = data.read_returns(file, 1999)
    original = table()
    pick = (original["port"] == "LS") & (original["signalname"] == "Beta")
    expected = original[pick & (original["date"] < "2000-01-01")]["ret"].to_numpy()
    np.testing.assert_allclose(wide["Beta"].dropna().to_numpy(), expected)


def test_a_changed_file_is_refused(tmp_path):
    folder, record = tmp_path / "data", tmp_path / "digests.json"
    folder.mkdir()
    (folder / data.FILE).write_bytes(b"one")
    data.fetch(folder, record)
    data.fetch(folder, record)
    (folder / data.FILE).write_bytes(b"two")
    with pytest.raises(ValueError, match="SHA-256"):
        data.fetch(folder, record)


def long(ret, name="Alpha", start="1990-01"):
    months = pd.period_range(start, periods=len(ret), freq="M")
    return pd.DataFrame({"signalname": name, "month": months, "ret": ret})


def test_bad_tables_are_refused():
    good = long(np.random.default_rng(0).normal(0, 3, 60))
    assert data.tidy(good).shape == (60, 1)
    with pytest.raises(ValueError, match="two returns"):
        data.tidy(pd.concat([good, good.iloc[[5]]]))
    with pytest.raises(ValueError, match="units"):
        data.tidy(good.assign(ret=good["ret"] / 100))
    with pytest.raises(ValueError, match="infinite"):
        data.tidy(good.assign(ret=np.where(np.arange(60) == 3, np.inf, good["ret"])))
    with pytest.raises(ValueError, match="no long-short"):
        data.tidy(good.iloc[:0])


def test_a_lost_calendar_month_becomes_a_missing_row():
    wide = data.tidy(long(np.random.default_rng(0).normal(0, 3, 60)).drop(index=[10, 11]))
    assert len(wide) == 60 and wide["Alpha"].isna().sum() == 2


def test_scaling_by_hand_and_across_a_gap():
    r = np.random.default_rng(1).normal(0, 4, 40)
    r[30] = np.nan
    y = data.scale(r[:, None])[:, 0]
    assert np.isnan(y[:24]).all() and np.isnan(y[30])
    v = np.mean(r[:24] ** 2)
    for t in range(24, 40):
        if t == 30:
            continue
        assert y[t] == pytest.approx(r[t] / np.sqrt(v))
        v = 0.97 * v + 0.03 * r[t] ** 2


def test_scaling_uses_only_the_past():
    r = np.random.default_rng(2).normal(0, 4, (80, 2))
    changed = r.copy()
    changed[50:] *= 9.0
    a, b = data.scale(r), data.scale(changed)
    np.testing.assert_array_equal(a[:50], b[:50])
    np.testing.assert_allclose(b[50], 9.0 * a[50])  # its own scale was fixed the month before


def test_scaled_returns_do_not_depend_on_units():
    r = np.random.default_rng(3).normal(0, 4, (80, 2))
    np.testing.assert_allclose(data.scale(r), data.scale(r / 100.0))


def test_panel_dates_names_and_report(file):
    study = data.build(data.read_returns(file, 2009), TABLE, 2009)
    panel = study.panel
    assert panel.y.shape == (47 * 12, 5) and study.names == tuple(NAMES)
    first = [panel.year[np.argmax(~np.isnan(panel.y[:, j]))] for j in range(5)]
    assert first == [1964, 1966, 1964, 1971, 1964]  # June of the year before, plus 24 months
    found = data.coverage(study, TABLE)
    assert found["gaps_inside_history"] == {} and found["without_any_month"] == []
    assert found["eligible"][1990] == 5
    assert "ret" not in json.dumps(found)
    with pytest.raises(ValueError, match="names differ"):
        data.build(data.read_returns(file, 2009), TABLE.iloc[:4], 2009)
    with pytest.raises(ValueError, match="before December"):
        data.build(data.read_returns(file, 2005), TABLE, 2009)


def test_forecasts_change_only_when_a_publication_date_says_so(file):
    """Moving one publication later removes that anomaly and no more until it is published."""
    panel = data.build(data.read_returns(file, 1990), TABLE, 1990).panel
    later = panel.published.copy()
    later[3] = 1987
    moved = Panel(panel.y, panel.year, panel.sample_end, later, panel.cluster)
    without = panel.columns(np.array([0, 1, 2, 4]))
    a = yearly_errors(moved, {"drift": Models().drift}, 1985, 1987)
    b = yearly_errors(without, {"drift": Models().drift}, 1985, 1987)
    np.testing.assert_allclose(a.error["drift"], b.error["drift"], rtol=1e-6)
    np.testing.assert_array_equal(a.count, 4)
