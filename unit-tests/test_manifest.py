from __future__ import annotations

from pathlib import Path


def test_manifest_includes_package_and_native_sources() -> None:
    manifest_path = Path(__file__).parents[1] / "MANIFEST.in"
    rules = set(manifest_path.read_text(encoding="utf-8").splitlines())

    assert {
        "include LICENSE",
        "include README.md",
        "include pyproject.toml",
        "include setup.py",
        "include vbss.py",
        "include vbse.py",
        "include adfid.py",
        "recursive-include src/vbsdecode *.py *.pyx *.c",
    } <= rules
