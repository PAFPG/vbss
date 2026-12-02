from __future__ import annotations

import argparse
import re
import sys
from datetime import date
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_FROZEN_RELEASE_VERSION_PATTERN = re.compile(r'^_FROZEN_RELEASE_VERSION = "[^"]+"$', re.MULTILINE)
_RELEASE_DATE_PATTERN = re.compile(r'^_RELEASE_DATE = "[^"]+"$', re.MULTILINE)


def _version_helpers():
    source_dir = str(_PROJECT_ROOT / "src")
    if source_dir not in sys.path:
        sys.path.insert(0, source_dir)
    from vbsdecode._package_version import _display_version, _read_project_version

    return _read_project_version, _display_version


def _replace_assignment(source: str, pattern: re.Pattern[str], assignment: str, *, path: Path) -> str:
    updated, replacements = pattern.subn(assignment, source)
    if replacements != 1:
        raise ValueError(f"expected one matching release assignment: {path}")
    return updated


def sync_release_metadata(
    pyproject_path: Path,
    frozen_version_path: Path,
    presentation_path: Path,
    *,
    current_date: date,
    write: bool = True,
) -> bool:
    read_project_version, display_version = _version_helpers()
    package_version = read_project_version(pyproject_path)
    release_version = display_version(package_version)
    frozen_version_source = frozen_version_path.read_text(encoding="utf-8")
    version_match = _FROZEN_RELEASE_VERSION_PATTERN.search(frozen_version_source)
    if version_match is None:
        raise ValueError(f"_FROZEN_RELEASE_VERSION not found: {frozen_version_path}")
    if version_match.group(0) == f'_FROZEN_RELEASE_VERSION = "{release_version}"':
        return False

    updated_frozen_version_source = _replace_assignment(
        frozen_version_source,
        _FROZEN_RELEASE_VERSION_PATTERN,
        f'_FROZEN_RELEASE_VERSION = "{release_version}"',
        path=frozen_version_path,
    )
    presentation_source = presentation_path.read_text(encoding="utf-8")
    updated_presentation_source = _replace_assignment(
        presentation_source,
        _RELEASE_DATE_PATTERN,
        f'_RELEASE_DATE = "{current_date:%d.%m.%Y}"',
        path=presentation_path,
    )
    if write:
        frozen_version_path.write_text(updated_frozen_version_source, encoding="utf-8")
        presentation_path.write_text(updated_presentation_source, encoding="utf-8")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Synchronize CLI release version and date from pyproject.toml")
    parser.add_argument("--check", action="store_true", help="report stale metadata without modifying files")
    args = parser.parse_args()

    pyproject_path = _PROJECT_ROOT / "pyproject.toml"
    frozen_version_path = _PROJECT_ROOT / "src" / "vbsdecode" / "_package_version.py"
    presentation_path = _PROJECT_ROOT / "src" / "vbsdecode" / "_cli_presentation.py"
    changed = sync_release_metadata(
        pyproject_path,
        frozen_version_path,
        presentation_path,
        current_date=date.today(),
        write=not args.check,
    )
    if not changed:
        return 0

    if args.check:
        print("Release metadata is stale. Run: python scripts/sync-release-metadata.py", file=sys.stderr)
    else:
        print(
            "Updated frozen release version and CLI date; stage src/vbsdecode/_package_version.py "
            "and src/vbsdecode/_cli_presentation.py.",
            file=sys.stderr,
        )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
