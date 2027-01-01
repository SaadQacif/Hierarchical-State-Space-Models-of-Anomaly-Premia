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
