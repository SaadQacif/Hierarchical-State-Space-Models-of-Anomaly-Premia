import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "run_study", Path(__file__).parents[1] / "scripts/run_study.py"
)
run_study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_study)


@pytest.mark.parametrize("changed", [None, "requirements.lock", "results/development.json"])
def test_the_holdout_refuses_any_frozen_file_that_changed(tmp_path, monkeypatch, changed):
    (tmp_path / "results").mkdir()
    names = {
        "requirements_lock_sha256": "requirements.lock",
        "development_result_sha256": "results/development.json",
    }
    frozen = {"source": "s", "data_sha256": "d"}
    for key, name in names.items():
        (tmp_path / name).write_text(name)
        frozen[key] = hashlib.sha256(name.encode()).hexdigest()
    (tmp_path / "FREEZE.json").write_text(json.dumps(frozen))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_study, "git", lambda *_: "")
    monkeypatch.setattr(run_study, "holdout_is_open", lambda: True)
    found = {"source": "s", "data_sha256": "d"}
    if changed is None:
        run_study.check_freeze(found)
        for name in found:
            with pytest.raises(SystemExit, match=name):
                run_study.check_freeze(found | {name: "other"})
        return
    (tmp_path / changed).write_text("edited")
    with pytest.raises(SystemExit, match=changed):
        run_study.check_freeze(found)


def test_only_recorded_amendments_of_the_package_pass(monkeypatch):
    root = Path(__file__).parents[1]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    monkeypatch.chdir(root)
    import verify_freeze

    record = json.loads(Path("AMENDMENTS.json").read_text())
    (name, about), *_ = record["files"].items()
    listing = {
        "ls-tree": f"100644 blob {about['frozen_blob']}\t{name}\n100644 blob x\tsrc/other.py",
        "ls-files": f"{name}\nsrc/other.py",
    }
    now = {name: about["current_blob"], "src/other.py": "x"}
    answer = lambda *w: now[w[1]] if w[0] == "hash-object" else listing[w[0]]  # noqa: E731
    monkeypatch.setattr(verify_freeze, "git", answer)
    assert verify_freeze.amended() == verify_freeze.recorded()
    for changed in (name, "src/other.py"):
        kept, now[changed] = now[changed], "edited"
        assert verify_freeze.amended() != verify_freeze.recorded()
        now[changed] = kept
    listing["ls-files"] = name
    assert "src/other.py" in verify_freeze.amended()
    assert verify_freeze.repeats()
