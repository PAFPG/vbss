"""File replacement that tolerates short-lived sharing violations on Windows."""

from __future__ import annotations

import time
from pathlib import Path


def replace_file(source: Path, target: Path, *, attempts: int = 10, delay: float = 0.05) -> None:
    """Move ``source`` over ``target`` like ``Path.replace``, retrying on ``PermissionError``.

    On Windows an antivirus scanner or an indexer can hold a freshly written file for a moment,
    which makes the rename fail with "access denied" although nothing is wrong. The delay grows
    with every attempt; the last failure is raised unchanged.
    """
    for attempt in range(attempts):
        try:
            source.replace(target)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(delay * (attempt + 1))
