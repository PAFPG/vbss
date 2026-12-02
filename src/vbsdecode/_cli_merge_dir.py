from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ._vbs_file_dump import is_vbs_file_dump

_MERGE_DIR_INDEX_RE = re.compile(r"^\s*(\d+)\s*-\s*")


@dataclass(frozen=True)
class _MergeDirRequest:
    disk_index: int
    input_paths: tuple[Path, ...]


@dataclass(frozen=True)
class _ResolveMergeDirRequestsResult:
    requests: tuple[_MergeDirRequest, ...]
    unmatched_requests: tuple[_MergeDirRequest, ...]
    ignored_paths: tuple[Path, ...]


def _collect_merge_dir_vbss_paths(directory_path: Path) -> tuple[Path, ...]:
    direct_paths = sorted(directory_path.glob("*.vbss"), key=lambda path: path.name.lower())
    nested_dir = directory_path / "vbss"
    nested_paths: list[Path] = []
    if nested_dir.is_dir():
        nested_paths = sorted(nested_dir.glob("*.vbss"), key=lambda path: path.name.lower())
    ordered_paths: list[Path] = []
    seen_paths: set[Path] = set()
    for path in (*direct_paths, *nested_paths):
        resolved_path = path.resolve()
        if resolved_path in seen_paths:
            continue
        seen_paths.add(resolved_path)
        ordered_paths.append(resolved_path)
    return tuple(ordered_paths)


def _disk_index_from_vbss_path(path: Path) -> int | None:
    match = _MERGE_DIR_INDEX_RE.match(path.name)
    if match is None:
        return None
    return int(match.group(1))


def _index_merge_dir_vbss_paths(directory_path: Path) -> tuple[dict[int, Path], tuple[Path, ...]]:
    indexed_paths: dict[int, Path] = {}
    ignored_paths: list[Path] = []
    for path in _collect_merge_dir_vbss_paths(directory_path):
        disk_index = _disk_index_from_vbss_path(path)
        if disk_index is None or is_vbs_file_dump(path):
            ignored_paths.append(path)
            continue
        existing_path = indexed_paths.get(disk_index)
        if existing_path is not None:
            raise ValueError(
                f"duplicate --merge-dir disk index {disk_index:03d} in {directory_path}: "
                f"{existing_path.name}, {path.name}"
            )
        indexed_paths[disk_index] = path
    return indexed_paths, tuple(ignored_paths)


def _resolve_merge_dir_requests(raw_directory_paths: Sequence[str | Path]) -> _ResolveMergeDirRequestsResult:
    directory_paths = tuple(Path(path).resolve() for path in raw_directory_paths)
    missing_paths = [path for path in directory_paths if not path.exists()]
    if missing_paths:
        raise ValueError("--merge-dir path(s) do not exist: " + ", ".join(str(path) for path in missing_paths))
    non_directory_paths = [path for path in directory_paths if not path.is_dir()]
    if non_directory_paths:
        raise ValueError(
            "--merge-dir path(s) must be directories: " + ", ".join(str(path) for path in non_directory_paths)
        )

    per_directory_indexed_paths: list[dict[int, Path]] = []
    ignored_paths: list[Path] = []
    empty_directories: list[Path] = []
    for directory_path in directory_paths:
        vbss_paths = _collect_merge_dir_vbss_paths(directory_path)
        if not vbss_paths:
            empty_directories.append(directory_path)
            per_directory_indexed_paths.append({})
            continue
        indexed_paths, directory_ignored_paths = _index_merge_dir_vbss_paths(directory_path)
        per_directory_indexed_paths.append(indexed_paths)
        ignored_paths.extend(directory_ignored_paths)
    if empty_directories:
        raise ValueError(
            "no .vbss files found in --merge-dir path(s): " + ", ".join(str(path) for path in empty_directories)
        )

    all_indexes = sorted({disk_index for indexed_paths in per_directory_indexed_paths for disk_index in indexed_paths})
    requests: list[_MergeDirRequest] = []
    unmatched_requests: list[_MergeDirRequest] = []
    for disk_index in all_indexes:
        input_paths = tuple(
            indexed_paths[disk_index] for indexed_paths in per_directory_indexed_paths if disk_index in indexed_paths
        )
        request = _MergeDirRequest(disk_index=disk_index, input_paths=input_paths)
        if len(input_paths) >= 2:
            requests.append(request)
        elif input_paths:
            unmatched_requests.append(request)

    return _ResolveMergeDirRequestsResult(
        requests=tuple(requests),
        unmatched_requests=tuple(unmatched_requests),
        ignored_paths=tuple(ignored_paths),
    )
