from __future__ import annotations

import hashlib
from pathlib import Path

# Bytes read from the start and from the end of every source file for its fingerprint.
FINGERPRINT_EDGE_BYTES = 64 * 1024

SourceManifest = tuple[tuple[str, int, str], ...]


def source_file_fingerprint(path: Path, size: int) -> str:
    """SHA-256 of the first and last ``FINGERPRINT_EDGE_BYTES`` of a file.

    The fingerprint depends only on file content, so copying, unpacking or checking out
    a database file does not invalidate a cache built from it. Database updates change
    the header at the start (TOSEC version and date) or the entries at the end, and
    usually the size.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        digest.update(handle.read(FINGERPRINT_EDGE_BYTES))
        if size > FINGERPRINT_EDGE_BYTES:
            handle.seek(max(FINGERPRINT_EDGE_BYTES, size - FINGERPRINT_EDGE_BYTES))
            digest.update(handle.read(FINGERPRINT_EDGE_BYTES))
    return digest.hexdigest()


def build_source_manifest(paths: list[Path]) -> SourceManifest:
    """Describe identification database source files as ``(name, size, fingerprint)``."""
    manifest: list[tuple[str, int, str]] = []
    for path in paths:
        size = path.stat().st_size
        manifest.append((path.name, size, source_file_fingerprint(path, size)))
    return tuple(manifest)
