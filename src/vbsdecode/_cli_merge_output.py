from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class _MergeOutputDeps:
    output_path_for_format: Callable[[Path, str], Path]
    auto_merged_vbs_output_path: Callable[[Iterable[Path], str | None], Path]
    set_active_checksum_mode: Callable[[str], None]
    make_merge_result: Callable[..., Any]


@dataclass(frozen=True)
class _MergeOutputState:
    merge_result: Any | None
    formatted_output_path: Path | None
    final_output_path: Path | None
    adf_data: bytearray | None
    raw_tracks_by_track_nr: dict[int, bytes]


def _prepare_merge_output_state(
    merged_tracks,
    *,
    output_path: Path | None,
    input_paths: Iterable[Path],
    label: str | None,
    output_format: str,
    vbs_track_dumps,
    adf_track_count: int,
    sectors_per_track: int,
    adf_sector_size: int,
    deps: _MergeOutputDeps,
) -> _MergeOutputState:
    if not merged_tracks:
        if vbs_track_dumps is not None:
            # In-memory path from Phase 1 — no tracks decoded (e.g. incomplete window)
            empty_path = deps.output_path_for_format(output_path or Path("empty.adf"), output_format)
            deps.set_active_checksum_mode("auto")
            return _MergeOutputState(
                merge_result=deps.make_merge_result(
                    output_path=empty_path,
                    label=label,
                    correct_tracks=0,
                    bad_tracks=0,
                    correct_sectors=0,
                    bad_sectors=0,
                ),
                formatted_output_path=None,
                final_output_path=None,
                adf_data=None,
                raw_tracks_by_track_nr={},
            )
        deps.set_active_checksum_mode("auto")
        raise ValueError("no track data found in .vbss dumps")

    formatted_output_path = deps.output_path_for_format(
        output_path or deps.auto_merged_vbs_output_path(input_paths, label),
        output_format,
    )
    return _MergeOutputState(
        merge_result=None,
        formatted_output_path=formatted_output_path,
        final_output_path=formatted_output_path,
        adf_data=bytearray(adf_track_count * sectors_per_track * adf_sector_size),
        raw_tracks_by_track_nr={},
    )
