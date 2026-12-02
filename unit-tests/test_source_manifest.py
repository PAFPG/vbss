"""Unit tests for identification database source manifests (_source_manifest.py)."""

from __future__ import annotations

import os
from pathlib import Path

from vbsdecode._source_manifest import FINGERPRINT_EDGE_BYTES, build_source_manifest


def _write(path: Path, data: bytes) -> Path:
    path.write_bytes(data)
    return path


def test_manifest_ignores_modification_time(tmp_path: Path) -> None:
    source = _write(tmp_path / "a.dat", b"x" * (3 * FINGERPRINT_EDGE_BYTES))
    before = build_source_manifest([source])

    os.utime(source, ns=(1_000_000_000, 1_000_000_000))

    assert build_source_manifest([source]) == before


def test_manifest_detects_changes_at_start_and_end(tmp_path: Path) -> None:
    data = bytearray(b"x" * (3 * FINGERPRINT_EDGE_BYTES))
    source = _write(tmp_path / "a.dat", bytes(data))
    original = build_source_manifest([source])

    data[0] = ord("y")
    _write(source, bytes(data))
    changed_start = build_source_manifest([source])
    data[0] = ord("x")
    data[-1] = ord("y")
    _write(source, bytes(data))
    changed_end = build_source_manifest([source])

    assert changed_start != original
    assert changed_end != original
    assert changed_start != changed_end


def test_manifest_lists_name_size_and_fingerprint_of_small_files(tmp_path: Path) -> None:
    source = _write(tmp_path / "small.db", b"ADF database v12\n")

    ((name, size, fingerprint),) = build_source_manifest([source])

    assert name == "small.db"
    assert size == len(b"ADF database v12\n")
    assert len(fingerprint) == 64
