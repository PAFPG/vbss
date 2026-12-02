from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ._index_report import _has_mixed_vbs_versions, _render_index_html
from ._output_paths import (
    _sanitize_output_component,
    _split_output_dir,
    _video_output_root_candidates,
    _visual_lead_in_frames,
)
from ._summary_formatting import (
    _adfw_similarity_score_bp,
    _format_disk_identification_summary,
    _format_total_score,
    _recovery_summary_payload,
)
from .png_input import FrameSource


@dataclass(frozen=True)
class _RestoreBackupWindow:
    index_path: Path
    backup_number: int
    label: str
    start_frame: int
    end_frame: int


@dataclass(frozen=True)
class _BackupIndexRow:
    backup_number: int
    label: str
    bad_sectors: int | None
    identification: str
    start_frame: int | None
    end_frame: int | None
    incomplete_restore: bool | None = None


def _format_backup_index_bad_sectors(
    bad_sectors: object,
    unconfirmed_sectors: object = 0,
    missing_sectors: object = 0,
    bad_unused_sectors: object = 0,
    interrupted: bool = False,
    missing_unused_sectors: int = 0,
) -> str:
    """✅, ❌ N for bad sectors (+ M missing sectors of tracks absent from the recording), and ⚠️ N for
    unconfirmed sectors (no TOSEC/ADF-W confirmation)."""
    unconfirmed_text = (
        f"⚠️ {unconfirmed_sectors}" if isinstance(unconfirmed_sectors, int) and unconfirmed_sectors > 0 else ""
    )
    bad_count = bad_sectors if isinstance(bad_sectors, int) and bad_sectors > 0 else 0
    missing_count = missing_sectors if isinstance(missing_sectors, int) and missing_sectors > 0 else 0
    unused_count = (
        min(bad_count + missing_count, max(0, bad_unused_sectors)) if isinstance(bad_unused_sectors, int) else 0
    )
    if unused_count:
        missing_unused = min(missing_count, unused_count, max(0, missing_unused_sectors))
        bad_unused = min(bad_count, unused_count - missing_unused)
        status = "(✅) " if unused_count == bad_count + missing_count and not interrupted else ""
        counts = []
        if bad_count:
            counts.append(f"{bad_count} bad" + (f" ({bad_unused} unused)" if bad_unused else ""))
        if missing_count:
            counts.append(f"{missing_count} missing" + (f" ({missing_unused} unused)" if missing_unused else ""))
        status += ", ".join(counts)
        interrupted_text = "interrupted" if interrupted else ""
        return " ".join(
            part
            for part in (
                status,
                interrupted_text,
                unconfirmed_text,
            )
            if part
        )
    if not bad_count and not missing_count:
        return unconfirmed_text or "✅"
    missing_text = f"+ {missing_count} missing" if missing_count else ""
    return " ".join(part for part in ("❌", str(bad_count), missing_text, unconfirmed_text) if part)


def _format_backup_index_file_counts(counts: dict[str, object]) -> str:
    """✅ or ❌ with restored/total directories and files of a FileSystem backup."""
    directories = int(counts.get("directories", 0) or 0)
    recovered_directories = int(counts.get("recovered_directories", 0) or 0)
    files = int(counts.get("files", 0) or 0)
    recovered_files = int(counts.get("recovered_files", 0) or 0)
    errors = int(counts.get("uncorrected_errors", 0) or 0)
    damaged_files = int(counts.get("damaged_files", 0) or 0)
    clean = (recovered_directories, recovered_files) == (directories, files) and not errors and not damaged_files
    status = "✅" if clean else "❌"
    details = f", {damaged_files} damaged files, {errors} checksum errors" if errors or damaged_files else ""
    return f"{status} {recovered_directories}/{directories} dirs, {recovered_files}/{files} files{details}"


def _backup_index_status_cell(entry: dict[str, object]) -> str:
    if entry.get("decoded") is False and entry.get("error"):
        return "❌ File backup not decoded"
    file_counts = entry.get("file_backup")
    if isinstance(file_counts, dict):
        return _format_backup_index_file_counts(file_counts)
    if entry.get("bad_sectors") is None:
        return "unknown"
    return _format_backup_index_bad_sectors(
        entry.get("bad_sectors"),
        entry.get("unconfirmed_sectors", 0),
        entry.get("missing_sectors", 0),
        entry.get("bad_unused_sectors", 0),
        bool(entry.get("interrupted", False)),
        int(entry.get("missing_unused_sectors", 0) or 0),
    )


def _format_backup_index_id(disk_identification: object) -> str:
    return _format_disk_identification_summary(disk_identification if isinstance(disk_identification, dict) else None)


def _backup_index_row_is_incomplete_restore_candidate(row: _BackupIndexRow) -> bool:
    if row.incomplete_restore is not None:
        return row.incomplete_restore
    return isinstance(row.bad_sectors, int) and row.bad_sectors > 0


def _existing_restore_backup_index_paths(
    input_path: Path,
    *,
    restore_backup_dir: Path | None = None,
    restore_backup_index: Path | None = None,
) -> list[Path]:
    return [
        path
        for path in _restore_backup_index_candidates(
            input_path,
            restore_backup_dir=restore_backup_dir,
            restore_backup_index=restore_backup_index,
        )
        if path.exists()
    ]


def _read_backup_index_rows(index_paths: Sequence[Path]) -> list[_BackupIndexRow]:
    """Rows from the given index files; the first file listing a backup number wins, like restore lookup."""
    rows: dict[int, _BackupIndexRow] = {}
    for path in index_paths:
        for row in _read_backup_index_file(path):
            if row.backup_number not in rows:
                rows[row.backup_number] = row
    return [rows[number] for number in sorted(rows)]


def _read_backup_index_file(path: Path) -> list[_BackupIndexRow]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid backup index JSON: {path}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("backups"), list):
        raise ValueError(f"backup index requires a backups array: {path}")
    rows: list[_BackupIndexRow] = []
    for entry in payload["backups"]:
        if not isinstance(entry, dict) or type(entry.get("backup_number")) is not int:
            raise ValueError(f"backup index requires integer backup numbers: {path}")
        start = entry.get("start")
        end = entry.get("end")
        start_frame = start.get("frame") if isinstance(start, dict) else None
        end_frame = end.get("frame") if isinstance(end, dict) else None
        if any(frame is not None and (type(frame) is not int or frame < 0) for frame in (start_frame, end_frame)):
            raise ValueError(f"backup index has invalid frame bounds: {path}")
        if start_frame is not None and end_frame is not None and start_frame > end_frame:
            raise ValueError(f"backup index has reversed frame bounds: {path}")
        file_counts = entry.get("file_backup")
        bad_sectors = entry.get("bad_sectors")
        if isinstance(file_counts, dict):
            bad_sectors = int(
                bool(file_counts.get("uncorrected_errors") or file_counts.get("damaged_files"))
                or any(
                    file_counts.get(restored) != file_counts.get(total)
                    for restored, total in (("recovered_directories", "directories"), ("recovered_files", "files"))
                )
            )
        elif type(bad_sectors) is int:
            bad_sectors += int(entry.get("missing_sectors") or 0)
        identification = entry.get("disk_identification")
        incomplete_restore = None
        if isinstance(identification, dict):
            if identification.get("selected_source") == "tosec":
                incomplete_restore = False
            elif (score := _adfw_similarity_score_bp(identification)) is not None:
                incomplete_restore = score < 10_000
        rows.append(
            _BackupIndexRow(
                backup_number=entry["backup_number"],
                label=str(entry.get("backup_name") or "unknown"),
                bad_sectors=bad_sectors if type(bad_sectors) is int else None,
                identification=_format_backup_index_id(entry.get("disk_identification")),
                start_frame=start_frame,
                end_frame=end_frame,
                incomplete_restore=incomplete_restore,
            )
        )
    return rows


def _restore_backup_index_candidates(
    input_path: Path,
    *,
    restore_backup_dir: Path | None = None,
    restore_backup_index: Path | None = None,
) -> tuple[Path, ...]:
    if restore_backup_index is not None:
        return (restore_backup_index,)

    if restore_backup_dir is not None:
        return (restore_backup_dir / "index.json",)

    candidates = tuple(
        root / "index.json" for root in _video_output_root_candidates(input_path) if (root / "index.json").is_file()
    )
    if len(candidates) > 1:
        choices = "".join(f"\n  {path}" for path in candidates)
        raise ValueError(
            f"--restore-backup found {len(candidates)} backup indexes for {input_path.name}; "
            f"choose one with --restore-index:{choices}"
        )
    return candidates


def _resolve_restore_backup_window(
    input_path: Path,
    backup_number: int,
    *,
    restore_backup_dir: Path | None = None,
    restore_backup_index: Path | None = None,
) -> _RestoreBackupWindow:
    if restore_backup_dir is not None and not restore_backup_dir.exists():
        raise ValueError(f"restore-backup directory does not exist: {restore_backup_dir}")
    if restore_backup_dir is not None and not restore_backup_dir.is_dir():
        raise ValueError(f"restore-backup directory is not a directory: {restore_backup_dir}")
    if restore_backup_index is not None and not restore_backup_index.exists():
        raise ValueError(f"restore-backup index does not exist: {restore_backup_index}")
    if restore_backup_index is not None and not restore_backup_index.is_file():
        raise ValueError(f"restore-backup index is not a file: {restore_backup_index}")

    existing_paths = _existing_restore_backup_index_paths(
        input_path,
        restore_backup_dir=restore_backup_dir,
        restore_backup_index=restore_backup_index,
    )
    if not existing_paths:
        if restore_backup_index is not None:
            raise ValueError(
                f"--restore-backup {backup_number:03d} requires an existing backup index file: {restore_backup_index}"
            )
        if restore_backup_dir is not None:
            raise ValueError(
                f"--restore-backup {backup_number:03d} requires an existing backup index (index.json) in "
                f"{restore_backup_dir}"
            )
        raise ValueError(
            f"--restore-backup {backup_number:03d} requires an existing backup index (index.json) for {input_path.name}"
        )

    for path in existing_paths:
        for row in _read_backup_index_file(path):
            if row.backup_number != backup_number:
                continue
            if row.start_frame is None or row.end_frame is None:
                raise ValueError(f"backup {backup_number:03d} in {path} does not have numeric frame bounds")
            return _RestoreBackupWindow(
                index_path=path,
                backup_number=row.backup_number,
                label=row.label,
                start_frame=row.start_frame,
                end_frame=row.end_frame,
            )

    raise ValueError(f"backup {backup_number:03d} was not found in {', '.join(str(path) for path in existing_paths)}")


def _resolve_incomplete_restore_backup_windows(
    input_path: Path,
    *,
    bad_only: bool = False,
    restore_backup_dir: Path | None = None,
    restore_backup_index: Path | None = None,
) -> tuple[_RestoreBackupWindow, ...]:
    selection = "bad" if bad_only else "incomplete"
    existing_paths = _existing_restore_backup_index_paths(
        input_path,
        restore_backup_dir=restore_backup_dir,
        restore_backup_index=restore_backup_index,
    )
    if not existing_paths:
        if restore_backup_index is not None:
            raise ValueError(
                f"--restore-backup {selection} requires an existing backup index file: {restore_backup_index}"
            )
        if restore_backup_dir is not None:
            raise ValueError(
                f"--restore-backup {selection} requires an existing backup index (index.json) in {restore_backup_dir}"
            )
        raise ValueError(
            f"--restore-backup {selection} requires an existing backup index (index.json) for {input_path.name}"
        )

    index_path = existing_paths[0]
    restore_windows: list[_RestoreBackupWindow] = []
    for row in _read_backup_index_file(index_path):
        selected = (
            isinstance(row.bad_sectors, int) and row.bad_sectors > 0
            if bad_only
            else _backup_index_row_is_incomplete_restore_candidate(row)
        )
        if not selected:
            continue
        if row.start_frame is None or row.end_frame is None:
            raise ValueError(f"backup {row.backup_number:03d} in {index_path} does not have numeric frame bounds")
        restore_windows.append(
            _RestoreBackupWindow(
                index_path=index_path,
                backup_number=row.backup_number,
                label=row.label,
                start_frame=row.start_frame,
                end_frame=row.end_frame,
            )
        )
    if not restore_windows:
        raise ValueError(f"no {selection} backups were found in {index_path}")
    return tuple(restore_windows)


def _restore_backup_vbss_dir(
    input_path: Path,
    *,
    restore_backup_dir: Path | None = None,
    restore_backup_index: Path | None = None,
) -> Path:
    if restore_backup_index is not None:
        return restore_backup_index.parent / "vbss"
    return (restore_backup_dir or _split_output_dir(input_path)) / "vbss"


def _restore_backup_vbss_match_sort_key(path: Path) -> tuple[int, int, str]:
    try:
        stat = path.stat()
        modified_ns = int(stat.st_mtime_ns)
    except OSError:
        modified_ns = -1
    has_suffix_copy = 1 if path.stem.endswith(")") else 0
    return has_suffix_copy, modified_ns, path.name.lower()


def _resolve_restore_backup_vbss_path(vbss_dir: Path, window: _RestoreBackupWindow) -> Path:
    backup_prefix = f"{window.backup_number:03d} - "
    matches = sorted(
        (path.resolve() for path in vbss_dir.glob(f"{backup_prefix}*.vbss") if path.is_file()),
        key=lambda path: path.name.lower(),
    )
    if not matches:
        raise ValueError(f"--use-vbss could not find backup {window.backup_number:03d} .vbss in {vbss_dir}")
    if len(matches) == 1:
        return matches[0]

    sanitized_label = _sanitize_output_component(window.label)
    preferred_prefix = f"{backup_prefix}{sanitized_label}"
    preferred_matches = [
        path for path in matches if path.stem == preferred_prefix or path.stem.startswith(f"{preferred_prefix} (")
    ]
    if len(preferred_matches) == 1:
        return preferred_matches[0]
    if preferred_matches:
        return max(preferred_matches, key=_restore_backup_vbss_match_sort_key)
    return max(matches, key=_restore_backup_vbss_match_sort_key)


def _resolve_restore_backup_vbss_paths(
    input_path: Path,
    *,
    restore_backup: tuple[int, ...] | None = None,
    restore_incomplete_backups: bool = False,
    restore_bad_backups: bool = False,
    restore_backup_dir: Path | None = None,
    restore_backup_index: Path | None = None,
) -> tuple[Path, ...]:
    if restore_backup is None and not (restore_incomplete_backups or restore_bad_backups):
        raise ValueError("--use-vbss requires --restore-backup")

    if restore_backup is not None:
        restore_windows = tuple(
            _resolve_restore_backup_window(
                input_path,
                backup_number,
                restore_backup_dir=restore_backup_dir,
                restore_backup_index=restore_backup_index,
            )
            for backup_number in restore_backup
        )
    else:
        restore_windows = _resolve_incomplete_restore_backup_windows(
            input_path,
            bad_only=restore_bad_backups,
            restore_backup_dir=restore_backup_dir,
            restore_backup_index=restore_backup_index,
        )

    vbss_dir = _restore_backup_vbss_dir(
        input_path,
        restore_backup_dir=restore_backup_dir,
        restore_backup_index=restore_backup_index,
    )
    if not vbss_dir.exists():
        raise ValueError(f"--use-vbss requires an existing vbss directory: {vbss_dir}")
    if not vbss_dir.is_dir():
        raise ValueError(f"--use-vbss vbss path is not a directory: {vbss_dir}")

    return tuple(_resolve_restore_backup_vbss_path(vbss_dir, window) for window in restore_windows)


def _format_backup_index_time(seconds: float | None) -> str | None:
    if seconds is None:
        return None
    total_ms = max(0, int(round(seconds * 1000)))
    minutes, rem_ms = divmod(total_ms, 60_000)
    whole_seconds, milliseconds = divmod(rem_ms, 1_000)
    return f"{minutes:02d}m {whole_seconds:02d}s {milliseconds:03d}ms"


def _format_backup_index_counter_time(seconds: float | None) -> str:
    if seconds is None:
        return "unknown"
    total_seconds = max(0, int(round(seconds)))
    hours, rem_seconds = divmod(total_seconds, 3600)
    minutes, whole_seconds = divmod(rem_seconds, 60)
    return f"{hours:02d}:{minutes:02d}:{whole_seconds:02d}"


def _format_backup_index_type(type_name: str | None, type_code: int | None = None) -> str:
    if type_name and "Floppy" in type_name:
        return "💾"
    if type_name and "FileSystem" in type_name:
        return "📄"
    if type_code == 2:
        return "💾"
    if type_code in (1, 5, 6):
        return "📄"
    if not type_name:
        return "unknown"
    return type_name


def _format_backup_index_file_size(input_path: Path) -> str | None:
    try:
        size_bytes = input_path.stat().st_size
    except OSError:
        return None

    units = ("B", "KB", "MB", "GB", "TB")
    value = float(size_bytes)
    unit_index = 0
    while value >= 1024.0 and unit_index < len(units) - 1:
        value /= 1024.0
        unit_index += 1
    if unit_index == 0:
        return f"{int(value)} {units[unit_index]}"
    if value >= 10.0:
        return f"{value:.0f} {units[unit_index]}"
    return f"{value:.1f} {units[unit_index]}"


def _format_backup_index_video_summary(
    input_path: Path,
    source: FrameSource,
    *,
    strip_scan_type_from_opened_video_info,
    detect_video_system_from_video_info,
    format_opened_video_info,
) -> str:
    details: list[str] = []
    file_size = _format_backup_index_file_size(input_path)
    if file_size is not None:
        details.append(file_size)

    video_info = getattr(source, "video_info", None)
    if isinstance(video_info, str) and video_info.strip():
        opened_video_info = strip_scan_type_from_opened_video_info(video_info.strip())
        detected_video_system, video_width, video_height, video_ratio = detect_video_system_from_video_info(
            opened_video_info
        )
        if detected_video_system is not None:
            opened_video_info = format_opened_video_info(
                opened_video_info,
                detected_video_system=detected_video_system,
                video_width=video_width,
                video_height=video_height,
                video_ratio=video_ratio,
            )
        details.append(opened_video_info)

    if not details:
        return input_path.name
    return f"{input_path.name} - {', '.join(details)}"


def _backup_index_decoded_entries(entries: Sequence[dict[str, object]]) -> list[dict[str, object]]:
    return [entry for entry in entries if entry.get("decoded") is True]


def _backup_index_recovery_total_bp(entries: Sequence[dict[str, object]]) -> int | None:
    scored_entries = [
        entry for entry in entries if entry.get("decoded") is True and not bool(entry.get("interrupted", False))
    ]
    recovery_values = [entry.get("recovery_score_bp") for entry in scored_entries]
    if not scored_entries or any(value is None for value in recovery_values):
        return None
    return sum(int(value or 0) for value in recovery_values)


def _backup_index_vbs_summary(entries: Sequence[dict[str, object]]) -> dict[str, object]:
    decoded_entries = _backup_index_decoded_entries(entries)
    total_vbs_blocks_detected = sum(int(entry.get("total_vbs_blocks_detected", 0) or 0) for entry in decoded_entries)
    total_vbs_blocks_missed = sum(int(entry.get("total_vbs_blocks_missed", 0) or 0) for entry in decoded_entries)
    sum_checksum_matches = sum(int(entry.get("sum_checksum_matches", 0) or 0) for entry in decoded_entries)
    crc8_checksum_matches = sum(int(entry.get("crc8_checksum_matches", 0) or 0) for entry in decoded_entries)
    show_vbs_block_stats = bool(total_vbs_blocks_detected or total_vbs_blocks_missed)
    show_detected_vbs_version = show_vbs_block_stats or bool(sum_checksum_matches or crc8_checksum_matches)
    detected_vbs_version = "unknown"
    if any(entry.get("detected_vbs_version") == "3.0+" for entry in decoded_entries):
        detected_vbs_version = "3.0+"
    elif sum_checksum_matches > crc8_checksum_matches:
        detected_vbs_version = "2.0"
    elif crc8_checksum_matches > sum_checksum_matches:
        detected_vbs_version = "1.0"

    total_vbs_blocks = total_vbs_blocks_detected + total_vbs_blocks_missed
    metrics: dict[str, object] = {}
    if show_detected_vbs_version and not _has_mixed_vbs_versions(entries):
        metrics["Detected VBS version"] = detected_vbs_version
    if show_vbs_block_stats:
        metrics["Total VBS blocks detected"] = (
            f"{total_vbs_blocks_detected} ({100 * total_vbs_blocks_detected / total_vbs_blocks:.2f}%)"
        )
        metrics["Total VBS blocks missed"] = (
            f"{total_vbs_blocks_missed} ({100 * total_vbs_blocks_missed / total_vbs_blocks:.2f}%)"
        )
    return metrics


def _backup_index_missing_and_file_summary(decoded_entries: Sequence[dict[str, object]]) -> dict[str, object]:
    metrics: dict[str, object] = {}
    missing_sectors = sum(int(entry.get("missing_sectors", 0) or 0) for entry in decoded_entries)
    if missing_sectors:
        metrics["Missing sectors"] = missing_sectors
    file_counts = [entry["file_backup"] for entry in decoded_entries if isinstance(entry.get("file_backup"), dict)]
    if file_counts:
        totals = {
            key: sum(int(counts.get(key, 0) or 0) for counts in file_counts)
            for key in ("directories", "recovered_directories", "files", "recovered_files")
        }
        metrics["Restored directories"] = f"{totals['recovered_directories']}/{totals['directories']}"
        metrics["Restored files"] = f"{totals['recovered_files']}/{totals['files']}"
    return metrics


def _format_backup_index_tag_time(seconds: float) -> str:
    total_seconds = max(0, int(round(seconds)))
    hours, rem_seconds = divmod(total_seconds, 3600)
    minutes, whole_seconds = divmod(rem_seconds, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{whole_seconds:02d}s"
    if minutes:
        return f"{minutes}m{whole_seconds:02d}s"
    return f"{whole_seconds}s"


def _backup_index_entry_problem_sectors(entry: dict[str, object]) -> int:
    bad_sectors = entry.get("bad_sectors")
    missing_sectors = entry.get("missing_sectors")
    return (bad_sectors if isinstance(bad_sectors, int) else 0) + (
        missing_sectors if isinstance(missing_sectors, int) else 0
    )


def _backup_index_entry_is_clean(entry: dict[str, object]) -> bool:
    if bool(entry.get("interrupted", False)) or _backup_index_entry_problem_sectors(entry):
        return False
    file_counts = entry.get("file_backup")
    if isinstance(file_counts, dict) and (file_counts.get("uncorrected_errors") or file_counts.get("damaged_files")):
        return False
    score_bp = entry.get("recovery_score_bp")
    if score_bp is None:
        score_bp = entry.get("quality_score_bp", 10_000)
    return int(score_bp or 0) >= 10_000


def _backup_index_entry_is_identified(entry: dict[str, object]) -> bool:
    disk_identification = entry.get("disk_identification")
    return isinstance(disk_identification, dict) and disk_identification.get("selected_source") in ("tosec", "adfw")


def _backup_index_summary_tag_parts(
    entries: Sequence[dict[str, object]],
    *,
    total_wall: float | None = None,
    identify_disk: bool = False,
) -> tuple[str, ...]:
    # Unlike the index summary, the tag scores interrupted backups too (missing tracks count as lost).
    recovered_entries = _backup_index_decoded_entries(entries)
    if not recovered_entries:
        return ()
    total_score_bp = sum(int(entry.get("quality_score_bp", 10_000) or 0) for entry in recovered_entries)
    tag_parts = [
        _format_total_score(total_score_bp, len(recovered_entries)),
        f"t={len(recovered_entries)}",
        f"ok={sum(1 for entry in recovered_entries if _backup_index_entry_is_clean(entry))}",
    ]
    if identify_disk:
        tag_parts.append(f"id={sum(1 for entry in recovered_entries if _backup_index_entry_is_identified(entry))}")
    total_bad_sectors = _recovery_summary_payload(list(recovered_entries), decoded_by_default=False).total_bad_sectors
    tag_parts.append(f"bs={total_bad_sectors}")
    if total_wall is not None:
        tag_parts.append(f"time={_format_backup_index_tag_time(total_wall)}")
    return tuple(tag_parts)


def _format_backup_index_video_summary_bound(
    input_path: Path,
    source: FrameSource,
    *,
    strip_scan_type_from_opened_video_info,
    detect_video_system_from_video_info,
    format_opened_video_info,
) -> str:
    return _format_backup_index_video_summary(
        input_path,
        source,
        strip_scan_type_from_opened_video_info=strip_scan_type_from_opened_video_info,
        detect_video_system_from_video_info=detect_video_system_from_video_info,
        format_opened_video_info=format_opened_video_info,
    )


def _build_backup_index_payload(
    input_path: Path,
    source: FrameSource,
    entries: Sequence[dict[str, object]],
    *,
    format_backup_index_video_summary,
    program_version: str,
    total_wall: float | None = None,
    invocation: dict[str, object] | None = None,
) -> dict[str, object]:
    return _build_index_payload(
        input_path,
        entries,
        kind="video",
        title=f"Tape Log of {input_path.stem}",
        video=format_backup_index_video_summary(input_path, source),
        program_version=program_version,
        total_wall=total_wall,
        invocation=invocation,
    )


def _build_backup_index_payload_bound(
    input_path: Path,
    source: FrameSource,
    entries: Sequence[dict[str, object]],
    *,
    format_backup_index_video_summary,
    program_version: str,
    total_wall: float | None = None,
    invocation: dict[str, object] | None = None,
) -> dict[str, object]:
    return _build_backup_index_payload(
        input_path,
        source,
        entries,
        format_backup_index_video_summary=format_backup_index_video_summary,
        program_version=program_version,
        total_wall=total_wall,
        invocation=invocation,
    )


def _build_index_payload(
    source_path: Path,
    entries: Sequence[dict[str, object]],
    *,
    kind: str,
    title: str,
    program_version: str,
    video: str | None = None,
    total_wall: float | None = None,
    invocation: dict[str, object] | None = None,
) -> dict[str, object]:
    backups = []
    for position, entry in enumerate(entries, start=1):
        number = entry.get("backup_number")
        backups.append(
            {
                **entry,
                "backup_number": number if type(number) is int else position,
                "start": entry.get("start"),
                "end": entry.get("end"),
                "status": _backup_index_status_cell(entry),
                "identification": _format_backup_index_id(entry.get("disk_identification")),
                "score": _format_total_score(
                    int(entry.get("quality_score_bp", 10_000) or 0),
                    1,
                    recovery_total_basis_points=entry.get("recovery_score_bp"),
                )
                if entry.get("decoded") is True and entry.get("quality_score_bp") is not None
                else None,
            }
        )
    summary, totals = _backup_index_report_summary(entries, total_wall=total_wall)
    return {
        "kind": kind,
        "title": title,
        "source": source_path.name,
        "video": video,
        "created_at": time.strftime("%d.%m.%Y %H:%M:%S"),
        "program_version": program_version,
        "invocation": invocation,
        "backups": backups,
        "summary": summary,
        "totals": totals,
    }


def _backup_index_report_summary(
    entries: Sequence[dict[str, object]],
    *,
    total_wall: float | None,
) -> tuple[dict[str, object], dict[str, object]]:
    payload = _recovery_summary_payload(list(entries), decoded_by_default=False)
    summary: dict[str, object] = {"Indexed backups": payload.indexed_backups}
    totals: dict[str, object] = {}
    if total_wall is not None:
        totals["Total Time Taken"] = _format_backup_index_time(total_wall)
    if not payload.recovered_backups:
        failed = sum(entry.get("decoded") is False and bool(entry.get("error")) for entry in entries)
        if failed:
            summary["Recovered backups"] = 0
            summary["Interrupted"] = sum(bool(entry.get("interrupted")) for entry in entries)
            summary["With errors"] = failed
        else:
            summary["Recovery summary"] = "unavailable in header-only scan mode"
        return summary, totals
    summary.update(_backup_index_vbs_summary(entries))
    summary.update(
        {
            "Recovered backups": payload.recovered_backups,
            "Interrupted": sum(bool(entry.get("interrupted")) for entry in entries),
            "Scored backups": payload.scored_backups,
            "100% score": payload.perfect_backups,
            "With errors": payload.backups_with_errors
            + sum(entry.get("decoded") is False and bool(entry.get("error")) for entry in entries),
            "Bad sectors": payload.total_bad_sectors,
        }
    )
    summary.update(_backup_index_missing_and_file_summary(_backup_index_decoded_entries(entries)))
    unused_total = sum(int(entry.get("bad_unused_sectors", 0) or 0) for entry in _backup_index_decoded_entries(entries))
    missing_unused_total = sum(
        int(entry.get("missing_unused_sectors", 0) or 0) for entry in _backup_index_decoded_entries(entries)
    )
    if unused_total:
        summary["Bad unused sectors (included above)"] = unused_total - missing_unused_total
        summary["Missing unused sectors (included above)"] = missing_unused_total
    totals["Total Score"] = _format_total_score(
        payload.total_score_bp,
        payload.scored_backups,
        recovery_total_basis_points=_backup_index_recovery_total_bp(entries),
    )
    return summary, totals


def _build_vbss_backup_index_payload(
    output_dir: Path,
    entries: Sequence[dict[str, object]],
    *,
    program_version: str,
    total_wall: float | None = None,
    invocation: dict[str, object] | None = None,
) -> dict[str, object]:
    return _build_index_payload(
        output_dir,
        entries,
        kind="vbss",
        title=f"VBS Dump Index of {output_dir.name}",
        program_version=program_version,
        total_wall=total_wall,
        invocation=invocation,
    )


def _build_vbss_backup_index_payload_bound(
    output_dir: Path,
    entries: Sequence[dict[str, object]],
    *,
    program_version: str,
    total_wall: float | None = None,
    invocation: dict[str, object] | None = None,
) -> dict[str, object]:
    return _build_vbss_backup_index_payload(
        output_dir,
        entries,
        program_version=program_version,
        total_wall=total_wall,
        invocation=invocation,
    )


def _write_index_files(output_dir: Path, payload: dict[str, object]) -> Path:
    html = _render_index_html(payload)
    content = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "index.html").write_text(html, encoding="utf-8")
    index_path = output_dir / "index.json"
    index_path.write_text(content, encoding="utf-8")
    return index_path


def _write_vbss_backup_index(
    output_dir: Path,
    entries: Sequence[dict[str, object]],
    *,
    dry_run: bool,
    total_wall: float | None = None,
    build_vbss_backup_index_payload,
) -> Path | None:
    if not entries:
        return None
    if dry_run:
        return output_dir / "index.json"
    return _write_index_files(
        output_dir,
        build_vbss_backup_index_payload(output_dir, entries, total_wall=total_wall),
    )


def _write_vbss_backup_index_bound(
    output_dir: Path,
    entries: Sequence[dict[str, object]],
    *,
    dry_run: bool,
    total_wall: float | None = None,
    build_vbss_backup_index_payload,
) -> Path | None:
    return _write_vbss_backup_index(
        output_dir,
        entries,
        dry_run=dry_run,
        total_wall=total_wall,
        build_vbss_backup_index_payload=build_vbss_backup_index_payload,
    )


def _backup_index_frame_number(source: FrameSource, frame: int) -> int:
    to_progressive_frame_number = getattr(source, "to_progressive_frame_number", None)
    if getattr(source, "scan_mode", None) == "i" and callable(to_progressive_frame_number):
        return int(to_progressive_frame_number(frame))
    return frame


def _build_backup_index_entry(
    source: FrameSource,
    *,
    label: str,
    backup_type: str | None,
    backup_type_code: int | None,
    interrupted: bool,
    lead_in_seconds: float,
    start_frame: int,
    end_frame: int,
    index_metadata: dict[str, object] | None = None,
    display_backup_label,
) -> dict[str, object]:
    metadata = index_metadata or {}
    video_time_seconds = getattr(source, "video_time_seconds", None)
    start_seconds = video_time_seconds(start_frame) if callable(video_time_seconds) else None
    end_seconds = video_time_seconds(end_frame) if callable(video_time_seconds) else None
    adjusted_start_seconds = max(0.0, start_seconds - max(0.0, lead_in_seconds)) if start_seconds is not None else None
    index_start_frame = _backup_index_frame_number(source, start_frame)
    source_fps = getattr(source, "source_fps", None)
    if isinstance(source_fps, (int, float)) and source_fps > 0:
        index_start_frame = max(0, index_start_frame - _visual_lead_in_frames(source_fps, lead_in_seconds))
    index_end_frame = _backup_index_frame_number(source, end_frame)
    entry: dict[str, object] = {
        "backup_name": display_backup_label(label, interrupted=interrupted),
        "backup_type": _format_backup_index_type(backup_type, backup_type_code),
        "bad_sectors": metadata.get("bad_sectors", 0),
        "dump_path": metadata.get("dump_path"),
        "output_path": metadata.get("output_path"),
        "missing_sectors": int(metadata.get("missing_sectors", 0) or 0),
        "unconfirmed_sectors": int(metadata.get("unconfirmed_sectors", 0) or 0),
        "bad_unused_sectors": int(metadata.get("bad_unused_sectors", 0) or 0),
        "missing_unused_sectors": int(metadata.get("missing_unused_sectors", 0) or 0),
        "sector_status_tooltip": metadata.get("sector_status_tooltip"),
        "sampling_time_seconds": metadata.get("sampling_time_seconds"),
        "assembling_time_seconds": metadata.get("assembling_time_seconds"),
        "restore_time_seconds": metadata.get("restore_time_seconds"),
        "disk_identification": metadata.get("disk_identification"),
        "decoded": bool(metadata.get("decoded", False)),
        "interrupted": interrupted,
        "quality_score_bp": int(metadata.get("quality_score_bp", 10_000) or 0),
        "recovery_score_bp": metadata.get("recovery_score_bp"),
        "total_vbs_blocks_detected": int(metadata.get("total_vbs_blocks_detected", 0) or 0),
        "total_vbs_blocks_missed": int(metadata.get("total_vbs_blocks_missed", 0) or 0),
        "sum_checksum_matches": int(metadata.get("sum_checksum_matches", 0) or 0),
        "crc8_checksum_matches": int(metadata.get("crc8_checksum_matches", 0) or 0),
        "detected_vbs_version": str(metadata.get("detected_vbs_version", "unknown") or "unknown"),
        "start": {
            "time": _format_backup_index_counter_time(adjusted_start_seconds),
            "frame": index_start_frame,
        },
        "end": {
            "time": _format_backup_index_counter_time(end_seconds),
            "frame": index_end_frame,
        },
    }
    if isinstance(metadata.get("file_backup"), dict):
        entry["file_backup"] = metadata["file_backup"]
    return entry


def _build_backup_index_entry_bound(
    source: FrameSource,
    *,
    label: str,
    backup_type: str | None,
    backup_type_code: int | None,
    interrupted: bool,
    lead_in_seconds: float,
    start_frame: int,
    end_frame: int,
    index_metadata: dict[str, object] | None = None,
    display_backup_label,
) -> dict[str, object]:
    return _build_backup_index_entry(
        source,
        label=label,
        backup_type=backup_type,
        backup_type_code=backup_type_code,
        interrupted=interrupted,
        lead_in_seconds=lead_in_seconds,
        start_frame=start_frame,
        end_frame=end_frame,
        index_metadata=index_metadata,
        display_backup_label=display_backup_label,
    )


def _write_backup_index(
    input_path: Path,
    source: FrameSource,
    entries: Sequence[dict[str, object]],
    *,
    dry_run: bool,
    output_root: Path | None = None,
    total_wall: float | None = None,
    video_suffixes: Sequence[str],
    build_backup_index_payload,
) -> Path | None:
    if input_path.suffix.lower() not in video_suffixes:
        return None

    index_dir = output_root if output_root is not None else _split_output_dir(input_path)
    index_path = index_dir / "index.json"
    if not entries:
        if not dry_run:
            for stale_path in (index_path, index_dir / "index.html"):
                if stale_path.exists():
                    stale_path.unlink()
        return None

    if dry_run:
        return index_path

    return _write_index_files(
        index_dir,
        build_backup_index_payload(input_path, source, entries, total_wall=total_wall),
    )


def _write_backup_index_bound(
    input_path: Path,
    source: FrameSource,
    entries: Sequence[dict[str, object]],
    *,
    dry_run: bool,
    output_root: Path | None = None,
    total_wall: float | None = None,
    video_suffixes: Sequence[str],
    build_backup_index_payload,
) -> Path | None:
    return _write_backup_index(
        input_path,
        source,
        entries,
        dry_run=dry_run,
        output_root=output_root,
        total_wall=total_wall,
        video_suffixes=video_suffixes,
        build_backup_index_payload=build_backup_index_payload,
    )
