from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from .console_colors import _fmt_elapsed, _paint
from .header_decode import AMIGA_EPOCH

ERRF_COMMENT = 0x04
DIR_RECORD_SIZE = 40
FILE_RECORD_SIZE = 32


@dataclass(frozen=True)
class FileBackupFile:
    name: str
    size: int
    protection: int
    flags: int
    comment: str | None
    timestamp: datetime | None


@dataclass(frozen=True)
class FileBackupDirectory:
    name: str
    protection: int
    flags: int
    comment: str | None
    timestamp: datetime | None
    files: tuple[FileBackupFile, ...] = field(default_factory=tuple)
    directories: tuple[FileBackupDirectory, ...] = field(default_factory=tuple)


def _fmt_frame_prefix(
    frame_number: int | None,
    *,
    show_timestamps: bool,
    show_wall_time: bool = False,
    wall_elapsed: float = 0.0,
) -> str:
    if frame_number is None:
        return ""
    if show_timestamps:
        prefix = f"[{frame_number}, +{_fmt_elapsed(wall_elapsed)} wall]" if show_wall_time else ""
    elif show_wall_time:
        prefix = f"[{frame_number}, +{_fmt_elapsed(wall_elapsed)} wall]"
    else:
        prefix = f"[{frame_number}]"
    return _paint(prefix, "timestamp")


def _fmt_frame_span(start_frame: int, end_frame: int) -> str:
    return _paint(f"(frames {start_frame}-{end_frame})", "timestamp")


def _decode_datestamp(record: bytes, offset: int) -> datetime | None:
    days = int.from_bytes(record[offset : offset + 4], "big", signed=False)
    minutes = int.from_bytes(record[offset + 4 : offset + 8], "big", signed=False)
    ticks = int.from_bytes(record[offset + 8 : offset + 12], "big", signed=False)
    if days >= 100000 or minutes >= 24 * 60 or ticks >= 50 * 60:
        return None
    return AMIGA_EPOCH + timedelta(days=days, minutes=minutes, seconds=ticks / 50.0)


def _decode_text(record: bytes, name_offset: int, name_len: int) -> tuple[str, str | None]:
    raw_name = record[name_offset : name_offset + name_len]
    name = raw_name.decode("latin-1", errors="replace")

    comment: str | None = None
    comment_start = name_offset + name_len + 1
    if comment_start < len(record):
        raw_comment = record[comment_start:].rstrip(b"\x00")
        if raw_comment:
            comment = raw_comment.decode("latin-1", errors="replace")
    return name, comment


class _TreeChunkCursor:
    def __init__(self, chunks: tuple[bytes, ...]) -> None:
        self._chunks = chunks
        self._chunk_index = 0
        self._offset = 0

    def read_record(self) -> bytes:
        while self._chunk_index < len(self._chunks):
            chunk = self._chunks[self._chunk_index]
            if self._offset >= len(chunk):
                self._chunk_index += 1
                self._offset = 0
                continue
            if chunk[self._offset] == 0:
                self._chunk_index += 1
                self._offset = 0
                continue

            record_length = chunk[self._offset]
            end = self._offset + record_length
            if record_length <= 0 or end > len(chunk):
                raise ValueError("invalid serialized tree record length")

            record = chunk[self._offset : end]
            self._offset = end
            return record

        raise ValueError("unexpected end of serialized tree data")


def _parse_directory_record(record: bytes) -> tuple[int, int, FileBackupDirectory]:
    if len(record) < DIR_RECORD_SIZE:
        raise ValueError("directory record is too short")

    dir_count = int.from_bytes(record[8:12], "big", signed=False)
    file_count = int.from_bytes(record[12:16], "big", signed=False)
    protection = int.from_bytes(record[16:20], "big", signed=True)
    flags = record[36]
    name_len = record[37]
    name, comment = _decode_text(record, 38, name_len)
    return (
        dir_count,
        file_count,
        FileBackupDirectory(
            name=name,
            protection=protection,
            flags=flags,
            comment=comment,
            timestamp=_decode_datestamp(record, 20),
        ),
    )


def _parse_file_record(record: bytes) -> FileBackupFile:
    if len(record) < FILE_RECORD_SIZE:
        raise ValueError("file record is too short")

    size = int.from_bytes(record[4:8], "big", signed=False)
    protection = int.from_bytes(record[8:12], "big", signed=True)
    flags = record[28]
    name_len = record[29]
    name, comment = _decode_text(record, 30, name_len)
    return FileBackupFile(
        name=name,
        size=size,
        protection=protection,
        flags=flags,
        comment=comment,
        timestamp=_decode_datestamp(record, 12),
    )


def _parse_directory_entries(cursor: _TreeChunkCursor, count: int) -> tuple[FileBackupDirectory, ...]:
    directories: list[FileBackupDirectory] = []
    for _ in range(count):
        dir_count, file_count, directory = _parse_directory_record(cursor.read_record())
        files = tuple(_parse_file_record(cursor.read_record()) for _ in range(file_count))
        subdirectories = _parse_directory_entries(cursor, dir_count)
        directories.append(
            FileBackupDirectory(
                name=directory.name,
                protection=directory.protection,
                flags=directory.flags,
                comment=directory.comment,
                timestamp=directory.timestamp,
                files=files,
                directories=subdirectories,
            )
        )
    return tuple(directories)


def parse_tree_chunks(chunks: tuple[bytes, ...]) -> FileBackupDirectory:
    cursor = _TreeChunkCursor(chunks)
    roots = _parse_directory_entries(cursor, 1)
    return roots[0]


def _count_tree(directory: FileBackupDirectory) -> tuple[int, int, int]:
    """Subdirectories, files and bytes below ``directory``.

    The directory itself is not counted: the backed-up root (e.g. ``Ram Disk:``) is restored as the output
    directory, not as a directory inside it.
    """
    directory_count = len(directory.directories)
    file_count = len(directory.files)
    total_bytes = sum(file.size for file in directory.files)
    for child in directory.directories:
        child_dirs, child_files, child_bytes = _count_tree(child)
        directory_count += child_dirs
        file_count += child_files
        total_bytes += child_bytes
    return directory_count, file_count, total_bytes


def _count_recovered_tree(directory: FileBackupDirectory, payload_length: int, *, complete: bool) -> tuple[int, int]:
    """Directories and files fully restored from the first ``payload_length`` payload bytes.

    A directory counts only once every file below it is complete. Empty files and directories past the end of a
    partial payload were never reached, so they count only when the payload is ``complete``. Like ``_count_tree``,
    ``directory`` itself is not counted.
    """
    recovered_directories, recovered_files, whole, _offset = _count_recovered_subtree(
        directory, payload_length, 0, complete=complete
    )
    return recovered_directories - int(whole), recovered_files


def _count_recovered_subtree(
    directory: FileBackupDirectory,
    payload_length: int,
    offset: int,
    *,
    complete: bool,
) -> tuple[int, int, bool, int]:
    recovered_directories = 0
    recovered_files = 0
    whole = complete or offset < payload_length
    for file_entry in directory.files:
        end = offset + file_entry.size
        if end <= payload_length and (complete or offset < payload_length):
            recovered_files += 1
        else:
            whole = False
        offset = end
    for child in directory.directories:
        child_directories, child_files, child_whole, offset = _count_recovered_subtree(
            child, payload_length, offset, complete=complete
        )
        recovered_directories += child_directories
        recovered_files += child_files
        whole = whole and child_whole
    if whole:
        recovered_directories += 1
    return recovered_directories, recovered_files, whole, offset


def _sanitize_fs_name(name: str) -> str:
    cleaned = []
    for char in name:
        if char in '<>:"/\\|?*' or ord(char) < 32:
            cleaned.append("_")
        else:
            cleaned.append(char)
    text = "".join(cleaned).strip(" .")
    return text or "unnamed"


def _join_display_path(parent: str, child: str) -> str:
    left = parent.rstrip("/")
    right = child.strip("/")
    if not left:
        return right
    if not right:
        return left
    return f"{left}/{right}"


def _format_tree_metadata_lines(directory: FileBackupDirectory, prefix: str = "") -> tuple[str, ...]:
    path = _join_display_path(prefix, directory.name)
    timestamp = (
        directory.timestamp.isoformat(sep=" ", timespec="seconds") if directory.timestamp is not None else "unknown"
    )
    comment = directory.comment if directory.comment else "-"
    lines = [
        f"DIR  path={path} protection={directory.protection} flags=0x{directory.flags:02X} "
        f"timestamp={timestamp} comment={comment}"
    ]
    for file_entry in directory.files:
        file_path = _join_display_path(path, file_entry.name)
        file_timestamp = (
            file_entry.timestamp.isoformat(sep=" ", timespec="seconds")
            if file_entry.timestamp is not None
            else "unknown"
        )
        file_comment = file_entry.comment if file_entry.comment else "-"
        lines.append(
            f"FILE path={file_path} size={file_entry.size} protection={file_entry.protection} "
            f"flags=0x{file_entry.flags:02X} timestamp={file_timestamp} comment={file_comment}"
        )
    for child in directory.directories:
        lines.extend(_format_tree_metadata_lines(child, path))
    return tuple(lines)


def _unique_child_path(parent: Path, original_name: str, used_names: set[str]) -> Path:
    base_name = _sanitize_fs_name(original_name)
    candidate = base_name
    suffix = 2
    lowered = candidate.casefold()
    while lowered in used_names:
        candidate = f"{base_name} ({suffix})"
        lowered = candidate.casefold()
        suffix += 1
    used_names.add(lowered)
    return parent / candidate


def _apply_timestamp(path: Path, timestamp: datetime | None) -> None:
    if timestamp is None:
        return
    try:
        ts = timestamp.timestamp()
        os.utime(path, (ts, ts))
    except OSError:
        return


def _emit_restore_status(
    *,
    start_time: float,
    show_timestamps: bool,
    subject: str,
    recovered_bytes: int,
    total_bytes: int,
    metric_label: str,
    metric_value: int,
) -> None:
    prefix = _fmt_frame_prefix(None, show_timestamps=show_timestamps)
    message = f"{subject}: recovered {recovered_bytes}/{total_bytes} bytes, {metric_label}={metric_value}"
    print(f"{prefix} {message}" if prefix else message)


def _write_tree_contents(
    directory: FileBackupDirectory,
    output_path: Path,
    payload: bytes,
    offset: int,
    *,
    dry_run: bool = False,
    allow_partial: bool = False,
) -> int:
    if not dry_run:
        output_path.mkdir(parents=True, exist_ok=True)
    used_names: set[str] = set()

    for file_entry in directory.files:
        child_path = _unique_child_path(output_path, file_entry.name, used_names)
        end = offset + file_entry.size
        if end > len(payload):
            if not allow_partial:
                raise ValueError(f"payload ended early while restoring {file_entry.name}")
            if offset >= len(payload):
                return len(payload)
            end = len(payload)
        if not dry_run:
            child_path.write_bytes(payload[offset:end])
            _apply_timestamp(child_path, file_entry.timestamp)
        offset = end
        if allow_partial and offset >= len(payload):
            return offset

    for child_dir in directory.directories:
        child_path = _unique_child_path(output_path, child_dir.name, used_names)
        if not dry_run:
            child_path.mkdir(parents=True, exist_ok=True)
            _apply_timestamp(child_path, child_dir.timestamp)
        offset = _write_tree_contents(
            child_dir,
            child_path,
            payload,
            offset,
            dry_run=dry_run,
            allow_partial=allow_partial,
        )
        if allow_partial and offset >= len(payload):
            return offset

    if not dry_run:
        _apply_timestamp(output_path, directory.timestamp)
    return offset


def _print_interrupted_backup_notice() -> None:
    print("Backup has been interrupted, stopping.")


def _collect_file_recovery_stats(
    directory: FileBackupDirectory,
    payload_length: int,
    base_path: str = "",
    offset: int = 0,
) -> tuple[dict[str, tuple[int, int]], int]:
    path = _join_display_path(base_path, directory.name)
    stats: dict[str, tuple[int, int]] = {}
    for file_entry in directory.files:
        file_path = _join_display_path(path, file_entry.name)
        written = max(0, min(file_entry.size, payload_length - offset))
        stats[file_path] = (written, file_entry.size)
        offset += file_entry.size
    for child_dir in directory.directories:
        child_stats, offset = _collect_file_recovery_stats(child_dir, payload_length, path, offset)
        stats.update(child_stats)
    return stats, offset


def _collect_table_rows(
    directory: FileBackupDirectory,
    file_stats: dict[str, tuple[int, int]],
    root_prefix: str,
    base_path: str = "",
    file_errors: dict[str, int] | None = None,
) -> list[tuple[str, int, str, str]]:
    """Collect (rel_path, size_bytes, status_text, paint_role) for every file."""
    path = _join_display_path(base_path, directory.name)
    rows: list[tuple[str, int, str, str]] = []
    for file_entry in directory.files:
        file_path = _join_display_path(path, file_entry.name)
        written, total = file_stats.get(file_path, (0, file_entry.size))
        rel = file_path[len(root_prefix) :].lstrip("/")
        if total == 0:
            status, role = "EMPTY", "duplicate"
        elif written == total:
            status, role = "100% OK", "ok"
        elif written == 0:
            status, role = "MISSING", "bad"
        else:
            pct = written * 100 // total
            status, role = f"{pct}% partial", "track"
        if file_errors and file_errors.get(file_path):
            status = f"{written * 100 // total}% bytes, {file_errors[file_path]} checksum error(s)"
            role = "bad"
        rows.append((rel, total, status, role))
    for child_dir in directory.directories:
        rows.extend(_collect_table_rows(child_dir, file_stats, root_prefix, path, file_errors))
    return rows


def _display_root_path(name: str) -> str:
    if not name or name == "/":
        return "/"
    return name if name.endswith("/") else f"{name}/"


def _print_restore_table(
    directory: FileBackupDirectory,
    file_stats: dict[str, tuple[int, int]],
    *,
    prefix: str = "",
    file_errors: dict[str, int] | None = None,
) -> None:
    root_prefix = directory.name
    # Row paths start at the root's display path, which is empty for a "/" root.
    rows = _collect_table_rows(directory, file_stats, _join_display_path("", root_prefix), file_errors=file_errors)

    path_header = _display_root_path(root_prefix)
    size_col = "Size"
    status_col = "Recovered"

    path_w = max(len(path_header), max((len(r[0]) for r in rows), default=0))
    size_w = max(len(size_col), max((len(str(r[1])) for r in rows), default=0))

    header_path_part = f" {_paint(path_header, 'track')}"
    header_path_pad = " " * (path_w - len(path_header))
    header_line = f"{header_path_part}{header_path_pad} | {size_col:>{size_w}} | {status_col}"
    print(f"{prefix} {header_line}" if prefix else header_line)
    print(f" {'-' * path_w}-+-{'-' * size_w}-+-{'-' * len(status_col)}")
    for rel, size, status, role in rows:
        print(f" {rel:<{path_w}} | {size:>{size_w}} | {_paint(status, role)}")


def _covered_prefix_length(coverage: bytes | bytearray) -> int:
    for index, value in enumerate(coverage):
        if value == 0:
            return index
    return len(coverage)


def _report_decoded_tree(tree: FileBackupDirectory, *, verbose: bool, prefix: str = "") -> tuple[int, int, int]:
    directory_count, file_count, total_bytes = _count_tree(tree)
    message = _paint("File backup tree decoded!", "ok")
    print(f"{prefix} {message}" if prefix else message)
    print(f"  Root: {tree.name}")
    print(f"  Directories: {directory_count}")
    print(f"  Files: {file_count}")
    print(f"  Total size: {total_bytes} bytes")
    if verbose:
        for line in _format_tree_metadata_lines(tree):
            print(f"  {line}")
    return directory_count, file_count, total_bytes


def _should_log_restore_details(*, verbose: bool, log_errors: bool, error_count: int) -> bool:
    return verbose or (log_errors and error_count > 0)
