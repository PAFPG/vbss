from __future__ import annotations

import importlib.util
from datetime import date
from pathlib import Path

_SCRIPT_PATH = Path(__file__).parents[1] / "scripts" / "sync-release-metadata.py"


def _load_release_metadata_module():
    spec = importlib.util.spec_from_file_location("sync_release_metadata", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_pyproject(path: Path, version: str) -> None:
    path.write_text(f'[project]\nname = "vbss"\nversion = "{version}"\n', encoding="utf-8")


def _write_frozen_version(path: Path, version: str) -> None:
    path.write_text(f'_FROZEN_RELEASE_VERSION = "{version}"\n', encoding="utf-8")


def _write_presentation(path: Path, release_date: str) -> None:
    path.write_text(
        "\n".join(
            (
                '_PROGRAM_NAME = "Video Backup System Salvager"',
                f'_RELEASE_DATE = "{release_date}"',
            )
        )
        + "\n",
        encoding="utf-8",
    )


def test_sync_release_metadata_updates_display_version_and_date_after_package_bump(tmp_path: Path) -> None:
    release_metadata = _load_release_metadata_module()
    pyproject_path = tmp_path / "pyproject.toml"
    frozen_version_path = tmp_path / "_package_version.py"
    presentation_path = tmp_path / "_cli_presentation.py"
    _write_pyproject(pyproject_path, "1.2.0")
    _write_frozen_version(frozen_version_path, "1.0")
    _write_presentation(presentation_path, "24.04.2026")

    changed = release_metadata.sync_release_metadata(
        pyproject_path,
        frozen_version_path,
        presentation_path,
        current_date=date(2026, 7, 31),
    )

    assert changed is True
    assert frozen_version_path.read_text(encoding="utf-8") == '_FROZEN_RELEASE_VERSION = "1.2"\n'
    assert (
        presentation_path.read_text(encoding="utf-8")
        == '_PROGRAM_NAME = "Video Backup System Salvager"\n_RELEASE_DATE = "31.07.2026"\n'
    )


def test_sync_release_metadata_leaves_date_unchanged_without_package_bump(tmp_path: Path) -> None:
    release_metadata = _load_release_metadata_module()
    pyproject_path = tmp_path / "pyproject.toml"
    frozen_version_path = tmp_path / "_package_version.py"
    presentation_path = tmp_path / "_cli_presentation.py"
    _write_pyproject(pyproject_path, "1.0.0")
    _write_frozen_version(frozen_version_path, "1.0")
    _write_presentation(presentation_path, "24.04.2026")

    changed = release_metadata.sync_release_metadata(
        pyproject_path,
        frozen_version_path,
        presentation_path,
        current_date=date(2026, 7, 31),
    )

    assert changed is False
    assert '_RELEASE_DATE = "24.04.2026"' in presentation_path.read_text(encoding="utf-8")
