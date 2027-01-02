"""The comparison of a rerun with the holdout on record refuses what it cannot confirm."""

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import archive_records  # noqa: E402
from compare_holdout import (  # noqa: E402
    FILES,
    TOLERANCE,
    Mismatch,
    authenticate,
    compare,
    differences,
    largest,
    read,
)


@pytest.fixture
def rerun(tmp_path, monkeypatch):
    """A faithful rerun: the same numbers, another start, and a log that belongs to it."""
    monkeypatch.chdir(ROOT)
    folder = tmp_path / "results"
    folder.mkdir()
    shutil.copy("results/holdout_scores.csv", folder)
    result = json.loads(Path("results/holdout.json").read_text())
    result["provenance"]["started"] = "2027-01-05T10:00:00Z"
    write(folder, result)
    return folder


def write(folder: Path, result: dict) -> None:
    (folder / "holdout.json").write_text(json.dumps(result))
    ran = result["provenance"]
    log = [
        {"event": "started", **ran},
        {"event": "finished", "commit": ran["commit"], "ended": "2027-01-05T10:03:00Z"},
    ]
    (folder / "holdout_log.jsonl").write_text("".join(json.dumps(e) + "\n" for e in log))


def refused(folder: Path, reason: str) -> None:
    with pytest.raises(Mismatch, match=reason):
        compare(folder, history=False)


def test_a_faithful_rerun_is_accepted(rerun):
    count, _, worst = compare(rerun, history=False)
    assert count > 2900 and worst == 0.0
    result = json.loads((rerun / "holdout.json").read_text())
    result["primary"]["slope"] *= 1.0 + 1e-9
    write(rerun, result)
    assert 0.0 < compare(rerun, history=False)[2] < TOLERANCE


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize(
    "path", [("primary", "slope"), ("gamma", "2019"), ("errors_by_year", "drift", 3)]
)
def test_a_result_that_is_not_finite_is_refused(rerun, path, value):
    result = json.loads((rerun / "holdout.json").read_text())
    inner = result
    for key in path[:-1]:
        inner = inner[key]
    inner[path[-1]] = value
    write(rerun, result)
    refused(rerun, "not a number")
    # A number too large for a float is read as infinity and is no named constant.
    text = (rerun / "holdout.json").read_text()
    for name in ("NaN", "-Infinity", "Infinity"):
        text = text.replace(name, "1e999")
    (rerun / "holdout.json").write_text(text)
    refused(rerun, "differ by inf")


@pytest.mark.parametrize("column", ["cross", "square", "joint", "distance"])
@pytest.mark.parametrize("text", ["nan", "inf", "-inf", "1e999", "", "0.1x"])
def test_a_score_that_is_not_a_number_is_refused(rerun, column, text):
    path = rerun / "holdout_scores.csv"
    lines = path.read_text().splitlines()
    cells, at = lines[200].split(","), lines[0].split(",").index(column)
    cells[at] = text
    lines[200] = ",".join(cells)
    path.write_text("\n".join(lines) + "\n")
    refused(rerun, "not finite|not a number")


CHANGES = {
    "a field is missing": (lambda r: r.pop("weighted"), "other fields in the result"),
    "a field is added": (lambda r: r.update(note="x"), "other fields in the result"),
    "a verdict is a number": (lambda r: r.update(H1=1.0), "H1 is not of type"),
    "a verdict changed": (lambda r: r.update(H2=True), "differ by inf at .*H2"),
    "a name changed": (lambda r: r.update(H3="reached"), "differ by inf at .*H3"),
    "a number moved": (lambda r: r["primary"].update(slope=0.5832), "differ by .* at .*slope"),
    "a number is text": (lambda r: r["primary"].update(slope="0.5831"), "other type"),
    "a number is a verdict": (lambda r: r["primary"].update(slope=True), "other type"),
    "the set is empty": (lambda r: r["primary"].update(set=[]), "set of primary is empty"),
    "a year is missing": (lambda r: r["gamma"].pop("2020"), "gamma does not cover"),
    "a method lacks a year": (lambda r: r["errors_by_year"]["zero"].pop(), "lacks a year"),
    "another period": (lambda r: r.update(period=[2014, 2025]), "another period"),
}


@pytest.mark.parametrize("name", CHANGES)
def test_a_changed_result_is_refused(rerun, name):
    change, reason = CHANGES[name]
    result = json.loads((rerun / "holdout.json").read_text())
    change(result)
    write(rerun, result)
    refused(rerun, reason)


PROVENANCE = {
    "commit": ("0" * 40, "another commit"),
    "source": ("0" * 40, "another source"),
    "data_sha256": ("0" * 64, "other returns"),
    "python": ("3.12.1", "another Python"),
    "versions": ({"numpy": "1.0"}, "other versions"),
    "started": ("2026-12-31T00:00:00Z", "before the freeze"),
}


@pytest.mark.parametrize("name", PROVENANCE)
def test_equal_numbers_do_not_excuse_another_provenance(rerun, name):
    value, reason = PROVENANCE[name]
    result = json.loads((rerun / "holdout.json").read_text())
    result["provenance"][name] = value
    write(rerun, result)
    refused(rerun, reason)


def test_rows_and_columns_have_to_be_the_expected_ones(rerun):
    path = rerun / "holdout_scores.csv"
    lines = path.read_text().splitlines()
    for changed in (lines[:-1], [*lines, lines[-1]], [lines[0], *lines[2:], lines[1]]):
        path.write_text("\n".join(changed) + "\n")
        refused(rerun, "other rows")
    path.write_text("\n".join([lines[0].replace("cross", "crossed"), *lines[1:]]) + "\n")
    refused(rerun, "other columns")
    path.unlink()
    refused(rerun, "missing")


def test_the_record_cannot_confirm_itself(rerun, tmp_path):
    refused(Path("results"), "cannot confirm itself")
    linked = tmp_path / "linked"
    linked.symlink_to(ROOT / "results")
    refused(linked, "cannot confirm itself")
    copied = tmp_path / "copied"
    copied.mkdir()
    for name in FILES:
        shutil.copy(ROOT / "results" / name, copied)
    refused(copied, "the recorded run and not another one")


def test_the_log_has_to_belong_to_the_run(rerun):
    path = rerun / "holdout_log.jsonl"
    started, finished = path.read_text().splitlines()
    path.write_text(started + "\n")
    refused(rerun, "not of one run")
    path.write_text("\n".join([started, started, finished]) + "\n")
    refused(rerun, "not of one run")
    path.write_text("\n".join([started.replace("10:00:00", "09:00:00"), finished]) + "\n")
    refused(rerun, "does not belong")


@pytest.mark.parametrize("name", FILES)
def test_an_edited_reference_is_refused(rerun, tmp_path, name):
    stored = tmp_path / "stored"
    stored.mkdir()
    for file in (*FILES, "reference.json"):
        shutil.copy(ROOT / "results" / file, stored)
    authenticate(stored, history=False)
    (stored / name).write_text((stored / name).read_text().replace("0", "1", 1))
    with pytest.raises(Mismatch, match="not the file on record"):
        compare(rerun, stored, history=False)


def test_the_reference_is_the_file_of_the_commit_that_recorded_it(monkeypatch):
    monkeypatch.chdir(ROOT)
    commit = json.loads(Path("results/reference.json").read_text())["recorded_in"]
    if subprocess.run(["git", "cat-file", "-e", commit], capture_output=True).returncode:
        pytest.skip("this clone lacks the history")
    authenticate()
    read(Path("results"))


def test_no_difference_escapes_as_nan():
    for value in (math.nan, math.inf):
        assert differences([value], [1.0]) == [("/0: not finite", math.inf)]
        assert differences([value], [value]) == [("/0: not finite", math.inf)]
    assert largest([("a", 0.0), ("b", math.nan), ("c", 1.0)])[0] == "b"
    with pytest.raises(Mismatch, match="nothing"):
        largest([])


def test_summaries_are_held_to_the_same_rules(tmp_path):
    before, after = tmp_path / "before", tmp_path / "after"
    for folder in (before, after):
        folder.mkdir()
        for name in archive_records.SUMMARIES:
            (folder / f"{name}.json").write_text('{"rate": 0.5, "set": [[0.1, 0.9]]}')
    assert archive_records.compare(before, after) == 0.0
    with pytest.raises(Mismatch, match="cannot confirm itself"):
        archive_records.compare(after, after)
    for text in ('{"rate": NaN, "set": [[0.1, 0.9]]}', '{"rate": 0.5, "set": []}', '{"rate": 0.5}'):
        (after / "size.json").write_text(text)
        assert archive_records.compare(before, after) == math.inf
