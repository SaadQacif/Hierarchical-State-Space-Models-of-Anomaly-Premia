"""Keep the raw simulation records with their digests, or restore and check them.

    python scripts/archive_records.py pack
    python scripts/archive_records.py unpack
    python scripts/archive_records.py compare FOLDER

Every table of a simulation is a summary of records with one row per panel, or one file per
process, which the long scripts write to results/raw. `pack` compresses these to results/records
and writes results/records/manifest.json with the SHA-256 digest, the size and the number of rows
of each file, the script and the seed behind it and the versions in use. `unpack` restores
results/raw from there and stops if a digest differs. Continuous integration does that, computes
the summaries again and compares them with the stored ones by `compare FOLDER`, where FOLDER is a
copy of results from before. The records come from synthetic panels and hold no return.
"""

import argparse
import hashlib
import json
import lzma
import platform
from pathlib import Path

import numpy as np
import scipy
from compare_holdout import TOLERANCE, Mismatch, differences, largest, need

SUMMARIES = ("processes", "calibrated", "inference", "size")
RAW, KEPT = Path("results/raw"), Path("results/records")
LOCAL = {
    "python": platform.python_version(),
    "numpy": np.__version__,
    "scipy": scipy.__version__,
    "platform": f"{platform.system()} {platform.machine()}",
}
# Folder or file below results/raw, the script that writes it and its seed.
SOURCES = {
    "processes": ("scripts/process_study.py", 20261229),
    "inference": ("scripts/inference_study.py", 20261228),
    "calibrated": ("scripts/calibrated_study.py", 20270101),
    "drift_test.jsonl": ("scripts/run_drift_test.py", 20150102),
    "size_fixed": ("scripts/final_size.py", 20270101),
    "full_size": ("scripts/calibrated_size.py", 20270101),
}


def digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def pack(raw: Path = RAW, kept: Path = KEPT, sources: dict = SOURCES) -> dict:
    kept.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, (script, seed) in sources.items():
        paths = sorted((raw / name).glob("*.json*")) if (raw / name).is_dir() else [raw / name]
        for path in paths:
            content = path.read_bytes()
            where = path.relative_to(raw)
            target = kept / f"{'_'.join(where.parts)}.xz"
            if not target.exists() or digest(lzma.decompress(target.read_bytes())) != digest(
                content
            ):
                target.write_bytes(lzma.compress(content, preset=9 | lzma.PRESET_EXTREME))
            files[where.as_posix()] = {
                "record": target.name,
                "sha256": digest(content),
                "bytes": len(content),
                "rows": content.count(b"\n") if path.suffix == ".jsonl" else 1,
                "script": script,
                "seed": seed,
            }
    manifest = {"versions": LOCAL, "files": files}
    (kept / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def unpack(raw: Path = RAW, kept: Path = KEPT) -> int:
    """Restore every record. A file that exists with other content is left alone and reported."""
    files = json.loads((kept / "manifest.json").read_text())["files"]
    names = {about["record"] for about in files.values()}
    need(names == {p.name for p in kept.glob("*.xz")}, "records and manifest name other files")
    need(len(names) == len(files), "two files share a record")
    for name, about in files.items():
        content = lzma.decompress((kept / about["record"]).read_bytes())
        if digest(content) != about["sha256"]:
            raise SystemExit(f"{about['record']} does not have the recorded digest")
        need(len(content) == about["bytes"], f"{name} does not have the recorded size")
        rows = content.count(b"\n") if name.endswith(".jsonl") else 1
        need(rows == about["rows"], f"{name} does not have the recorded number of rows")
        target = raw / name
        need(raw.resolve() in target.resolve().parents, f"{name} leaves the folder of the records")
        if target.exists() and target.read_bytes() != content:
            raise SystemExit(f"{target} exists and differs from its record")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    return len(files)


def compare(before: Path, after: Path = Path("results")) -> float:
    """Largest relative difference between two sets of summaries."""
    need(before.is_dir() and not before.samefile(after), "a summary cannot confirm itself")
    worst = 0.0
    for name in SUMMARIES:
        old, new = (json.loads((folder / f"{name}.json").read_text()) for folder in (before, after))
        place, gap = largest(differences(old, new))
        print(f"{name}: largest relative difference {gap:.1e} at {place}")
        worst = max(worst, gap)
    return worst


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("pack", "unpack", "compare"))
    parser.add_argument("folder", nargs="?", type=Path)
    args = parser.parse_args()
    if args.step == "pack":
        print(f"{len(pack()['files'])} records packed")
    elif args.step == "unpack":
        print(f"{unpack()} records restored, all digests agree")
    elif args.folder is None:
        parser.error("compare needs a folder")
    else:
        need(compare(args.folder) <= TOLERANCE, "the summaries do not follow from the records")


if __name__ == "__main__":
    try:
        main()
    except Mismatch as error:
        raise SystemExit(f"refused: {error}") from error
