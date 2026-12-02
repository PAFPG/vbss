from __future__ import annotations

from pathlib import Path

import pytest

from vbsdecode import _atomic_replace
from vbsdecode._atomic_replace import replace_file


def _flaky_replace(failures: int):
    real_replace = Path.replace
    calls = {"count": 0}

    def replace(self, target):
        calls["count"] += 1
        if calls["count"] <= failures:
            raise PermissionError("sharing violation")
        return real_replace(self, target)

    return replace, calls


def test_replace_file_moves_the_file(tmp_path):
    source = tmp_path / "data.json.tmp"
    target = tmp_path / "data.json"
    source.write_text("new")
    target.write_text("old")

    replace_file(source, target)

    assert target.read_text() == "new"
    assert not source.exists()


def test_replace_file_retries_after_permission_error(tmp_path, monkeypatch):
    source = tmp_path / "data.json.tmp"
    target = tmp_path / "data.json"
    source.write_text("new")
    replace, calls = _flaky_replace(failures=3)
    monkeypatch.setattr(Path, "replace", replace)
    monkeypatch.setattr(_atomic_replace.time, "sleep", lambda _seconds: None)

    replace_file(source, target)

    assert calls["count"] == 4
    assert target.read_text() == "new"


def test_replace_file_raises_the_last_permission_error(tmp_path, monkeypatch):
    source = tmp_path / "data.json.tmp"
    source.write_text("new")
    replace, calls = _flaky_replace(failures=100)
    monkeypatch.setattr(Path, "replace", replace)
    monkeypatch.setattr(_atomic_replace.time, "sleep", lambda _seconds: None)

    with pytest.raises(PermissionError):
        replace_file(source, tmp_path / "data.json", attempts=4)

    assert calls["count"] == 4
