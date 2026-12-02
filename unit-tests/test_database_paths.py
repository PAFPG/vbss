from __future__ import annotations

import json
from pathlib import Path

import vbsdecode._database_paths as database_paths


def test_default_databases_dir_uses_pyinstaller_bundle(monkeypatch, tmp_path: Path) -> None:
    bundle_dir = tmp_path / "dist" / "vbs" / "_internal"
    databases_dir = bundle_dir / "databases"
    databases_dir.mkdir(parents=True)

    def fail_installed_project_lookup() -> Path | None:
        raise AssertionError("frozen lookup must not use installation metadata")

    monkeypatch.setattr(database_paths.sys, "frozen", True, raising=False)
    monkeypatch.setattr(database_paths.sys, "_MEIPASS", str(bundle_dir), raising=False)
    monkeypatch.setattr(database_paths, "_installed_project_dir", fail_installed_project_lookup)

    assert database_paths.default_databases_dir() == databases_dir


def test_default_databases_dir_uses_local_install_source(monkeypatch, tmp_path: Path) -> None:
    project_dir = tmp_path / "project"
    databases_dir = project_dir / "databases"
    databases_dir.mkdir(parents=True)

    installed_package_dir = project_dir / ".venv" / "Lib" / "site-packages" / "vbsdecode"
    stale_databases_dir = project_dir / ".venv" / "Lib" / "databases"
    stale_databases_dir.mkdir(parents=True)

    direct_url_text = json.dumps({"dir_info": {}, "url": project_dir.as_uri()})

    monkeypatch.setattr(database_paths, "__file__", str(installed_package_dir / "_database_paths.py"))
    monkeypatch.setattr(database_paths, "_read_direct_url_text", lambda: direct_url_text)

    assert database_paths.default_databases_dir() == databases_dir.resolve()
