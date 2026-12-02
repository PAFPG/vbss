from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from ._summary_formatting import _adfw_similarity_score_bp


def load_restore_baseline(index_path: Path, backup_numbers: Sequence[int]) -> dict[int, dict | None]:
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    entries = {entry["backup_number"]: entry for entry in payload["backups"]}
    return {number: entries.get(number) for number in backup_numbers}


def _metrics(entry: dict) -> dict[str, tuple[int, bool]]:
    result: dict[str, tuple[int, bool]] = {}
    files = entry.get("file_backup")
    if isinstance(files, dict):
        for label, total, restored in (
            ("missing files", "files", "recovered_files"),
            ("missing directories", "directories", "recovered_directories"),
        ):
            if type(files.get(total)) is int and type(files.get(restored)) is int:
                result[label] = (files[total] - files[restored], False)
    else:
        bad, missing = entry.get("bad_sectors"), entry.get("missing_sectors")
        if type(bad) is int and type(missing) is int:
            total = bad + missing
            result["bad+missing"] = (total, False)
            unused, missing_unused = entry.get("bad_unused_sectors"), entry.get("missing_unused_sectors")
            if type(unused) is int and type(missing_unused) is int:
                result["used bad+missing"] = (total - unused, False)
        unconfirmed = entry.get("unconfirmed_sectors")
        if type(unconfirmed) is int:
            result["unconfirmed"] = (unconfirmed, False)
    identification = entry.get("disk_identification")
    if isinstance(identification, dict):
        score = (
            10_000 if identification.get("selected_source") == "tosec" else _adfw_similarity_score_bp(identification)
        )
        if score is not None:
            result["ID %"] = (score, True)
    return result


def restore_comparison(previous: dict | None, current: dict | None) -> tuple[str, str]:
    if previous is None:
        return "Not compared", "no previous index entry"
    if previous.get("decoded") is False:
        return "Not compared", "previous backup was not decoded"
    if current is None or current.get("decoded") is False:
        return "Not compared", "no new decoded result"
    before, after = _metrics(previous), _metrics(current)
    improved = worsened = False
    details = []
    for label, (old, higher_is_better) in before.items():
        if label not in after:
            continue
        new = after[label][0]
        if new != old:
            better = (new > old) == higher_is_better
            improved |= better
            worsened |= not better
        values = f"{old / 100:.2f} -> {new / 100:.2f}" if label == "ID %" else f"{old} -> {new}"
        details.append(f"{label}: {values}")
    if not details:
        return "Not compared", "no comparable index metrics"
    unavailable = sorted(before.keys() ^ after.keys())
    if unavailable:
        details.append("not compared: " + ", ".join(unavailable))
    status = "Mixed" if improved and worsened else "Improved" if improved else "Worsened" if worsened else "Unchanged"
    return status, "; ".join(details)


def print_restore_comparison(baseline: dict[int, dict | None], entries: Sequence[dict]) -> None:
    current = {entry["backup_number"]: entry for entry in entries}
    counts: Counter[str] = Counter()
    print("\nRestore comparison (previous index -> current result):")
    for number, previous in sorted(baseline.items()):
        new = current.get(number)
        status, details = restore_comparison(previous, new)
        counts[status] += 1
        label = (new or previous or {}).get("backup_name", "unknown")
        print(f"  {number:03d} [{status}] {label}: {details}")
    print(
        "  "
        + ", ".join(
            f"{status}: {counts[status]}" for status in ("Improved", "Worsened", "Mixed", "Unchanged", "Not compared")
        )
    )
