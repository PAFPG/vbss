from __future__ import annotations

import re
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

_DISTRIBUTION_NAME = "vbss"
_FROZEN_RELEASE_VERSION = "1.0"
_PROJECT_VERSION_PATTERN = re.compile(r'(?ms)^\[project\]\s*$.*?^version\s*=\s*"(?P<version>[^"]+)"\s*$')


def _read_project_version(pyproject_path: Path) -> str:
    match = _PROJECT_VERSION_PATTERN.search(pyproject_path.read_text(encoding="utf-8"))
    if match is None:
        raise ValueError(f"[project].version not found: {pyproject_path}")
    return match.group("version")


def _source_project_version() -> str | None:
    for parent in Path(__file__).resolve().parents:
        pyproject_path = parent / "pyproject.toml"
        if pyproject_path.is_file():
            return _read_project_version(pyproject_path)
    return None


def _display_version(package_version: str) -> str:
    parts = package_version.split(".")
    if not all(part.isdecimal() for part in parts):
        return package_version
    while len(parts) > 2 and parts[-1] == "0":
        parts.pop()
    return ".".join(parts)


def _package_version() -> str:
    source_package_version = _source_project_version()
    if source_package_version is not None:
        return source_package_version
    try:
        return version(_DISTRIBUTION_NAME)
    except PackageNotFoundError:
        return _FROZEN_RELEASE_VERSION


def _display_package_version() -> str:
    return _display_version(_package_version())
