from __future__ import annotations

from importlib.metadata import PackageNotFoundError
from pathlib import Path

from vbsdecode import _package_version as package_version


def test_source_package_version_uses_pyproject_before_installed_metadata(monkeypatch) -> None:
    monkeypatch.setattr(package_version, "_source_project_version", lambda: "0.9.0")
    monkeypatch.setattr(package_version, "version", lambda _distribution_name: "1.0.0")

    assert package_version._package_version() == "0.9.0"
    assert package_version._display_package_version() == "0.9"


def test_package_version_uses_installed_distribution_metadata_when_outside_source_tree(monkeypatch) -> None:
    monkeypatch.setattr(package_version, "_source_project_version", lambda: None)
    monkeypatch.setattr(package_version, "version", lambda _distribution_name: "1.2.3")

    assert package_version._package_version() == "1.2.3"
    assert package_version._display_package_version() == "1.2.3"


def test_package_version_uses_synced_fallback_when_distribution_metadata_is_unavailable(monkeypatch) -> None:
    def _missing_distribution(_distribution_name: str) -> str:
        raise PackageNotFoundError

    monkeypatch.setattr(package_version, "_source_project_version", lambda: None)
    monkeypatch.setattr(package_version, "version", _missing_distribution)

    assert package_version._package_version() == package_version._FROZEN_RELEASE_VERSION


def test_read_project_version_reads_current_package_metadata() -> None:
    pyproject_path = Path(__file__).parents[1] / "pyproject.toml"

    assert package_version._source_project_version() == package_version._read_project_version(pyproject_path)


def test_display_version_omits_only_trailing_zero_components() -> None:
    assert package_version._display_version("1.2.0") == "1.2"
    assert package_version._display_version("1.0.1") == "1.0.1"
    assert package_version._display_version("1.0.0") == "1.0"
