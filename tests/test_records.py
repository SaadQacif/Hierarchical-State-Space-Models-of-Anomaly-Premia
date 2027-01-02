"""The archive of simulation records keeps every byte and notices a change."""

import json
import lzma
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from archive_records import pack, unpack  # noqa: E402
from compare_holdout import Mismatch  # noqa: E402


def small_archive(folder: Path) -> tuple[Path, Path]:
    raw, kept = folder / "raw", folder / "records"
    (raw / "study").mkdir(parents=True)
    (raw / "study" / "rows.jsonl").write_text('{"rep": 0}\n{"rep": 1}\n')
    (raw / "draws.jsonl").write_text("[0, 0.5]\n")
    found = pack(raw, kept, {"study": ("a.py", 1), "draws.jsonl": ("b.py", 2)})
    assert [f["rows"] for f in found["files"].values()] == [2, 1]
    return raw, kept


def test_records_return_unchanged(tmp_path):
    raw, kept = small_archive(tmp_path)
    assert unpack(tmp_path / "again", kept) == 2
    for name in ("study/rows.jsonl", "draws.jsonl"):
        assert (tmp_path / "again" / name).read_bytes() == (raw / name).read_bytes()
    assert unpack(raw, kept) == 2


def test_a_changed_record_is_refused(tmp_path):
    raw, kept = small_archive(tmp_path)
    (kept / "draws.jsonl.xz").write_bytes(lzma.compress(b"[0, 0.6]\n"))
    with pytest.raises(SystemExit, match="recorded digest"):
        unpack(tmp_path / "again", kept)


def test_a_newer_raw_file_is_not_overwritten(tmp_path):
    raw, kept = small_archive(tmp_path)
    (raw / "draws.jsonl").write_text("[0, 0.5]\n[1, 0.7]\n")
    with pytest.raises(SystemExit, match="differs from its record"):
        unpack(raw, kept)
    pack(raw, kept, {"study": ("a.py", 1), "draws.jsonl": ("b.py", 2)})
    assert json.loads((kept / "manifest.json").read_text())["files"]["draws.jsonl"]["rows"] == 2
    unpack(raw, kept)


def test_a_manifest_that_hides_or_misdescribes_a_record_is_refused(tmp_path):
    _, kept = small_archive(tmp_path)
    path = kept / "manifest.json"
    whole = path.read_text()
    fewer = json.loads(whole)
    del fewer["files"]["draws.jsonl"]
    wrong = json.loads(whole)
    wrong["files"]["draws.jsonl"]["rows"] = 7
    away = json.loads(whole)
    away["files"]["../draws.jsonl"] = away["files"].pop("draws.jsonl")
    for changed, reason in ((fewer, "other files"), (wrong, "number of rows"), (away, "leaves")):
        path.write_text(json.dumps(changed))
        with pytest.raises(Mismatch, match=reason):
            unpack(tmp_path / "again", kept)
