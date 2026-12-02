from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ._cli_output_helpers import _print_legacy_vbss_warning
from .vbs_dump import VbsDiskDump, VbsTrackDump


@dataclass(frozen=True)
class _MergePreludeDeps:
    load_vbs_dump: Callable[[Any], VbsDiskDump]
    normalize_disk_label: Callable[[str | None], str]
    resolve_auto_checksum_mode_for_blocks: Callable[..., str]
    set_active_checksum_mode: Callable[[str], None]
    repaired_block_entries_from_dump: Callable[[VbsDiskDump], tuple[Any, ...] | list[Any]]


@dataclass(frozen=True)
class _MergePreludeResult:
    dumps: tuple[VbsDiskDump, ...]
    effective_vbs_mode: str
    label: str
    output_label: str
    repaired_block_entries: tuple[Any, ...]


def _stored_vbs_mode_from_dump(dump: VbsDiskDump) -> str | None:
    invocation = dump.invocation
    if not isinstance(invocation, dict):
        return None
    mode = invocation.get("vbs_mode")
    if mode in {"crc8", "sum"}:
        return str(mode)
    return None


def _prepare_merge_vbs_inputs(
    input_paths,
    *,
    vbs_mode: str,
    vbs_track_dumps: tuple[VbsTrackDump, ...] | None,
    vbs_disk_dumps: tuple[VbsDiskDump, ...] | None,
    disk_label: str | None,
    include_repaired_block_entries: bool = False,
    deps: _MergePreludeDeps,
) -> _MergePreludeResult:
    if vbs_disk_dumps is not None:
        dumps = vbs_disk_dumps
    elif vbs_track_dumps is not None:
        dumps = (
            VbsDiskDump(
                label=deps.normalize_disk_label(disk_label),
                source_path="",
                first_data_frame=None,
                detected_vbs_version="unknown",
                invocation=None,
                disk_identification=None,
                tracks=vbs_track_dumps,
            ),
        )
    else:
        dumps = tuple(deps.load_vbs_dump(path) for path in input_paths)
        for input_path, dump in zip(input_paths, dumps, strict=True):
            _print_legacy_vbss_warning(input_path, dump)

    if not dumps:
        raise ValueError("no .vbss dumps provided")

    effective_vbs_mode = vbs_mode
    if vbs_mode == "auto":
        stored_modes = {mode for dump in dumps for mode in (_stored_vbs_mode_from_dump(dump),) if mode is not None}
        if len(stored_modes) == 1:
            effective_vbs_mode = next(iter(stored_modes))
        else:
            first_track = None
            first_track_version = None
            for dump in dumps:
                for track in sorted(dump.tracks, key=lambda item: (item.source_track_index, item.start_frame)):
                    if track.blocks:
                        first_track = track
                        first_track_version = dump.detected_vbs_version
                        break
                if first_track is not None:
                    break
            effective_vbs_mode = deps.resolve_auto_checksum_mode_for_blocks(
                () if first_track is None else first_track.blocks,
                top_white_marker_detected=any(dump.detected_vbs_version == "3.0+" for dump in dumps),
                detected_vbs_version=first_track_version,
            )

    deps.set_active_checksum_mode(effective_vbs_mode)

    label = deps.normalize_disk_label(disk_label if vbs_track_dumps is not None else None)
    repaired_block_entries = ()
    if include_repaired_block_entries:
        repaired_block_entries = tuple(
            dict.fromkeys(entry for dump in dumps for entry in deps.repaired_block_entries_from_dump(dump))
        )
    return _MergePreludeResult(
        dumps=dumps,
        effective_vbs_mode=effective_vbs_mode,
        label=label,
        output_label=label,
        repaired_block_entries=repaired_block_entries,
    )
