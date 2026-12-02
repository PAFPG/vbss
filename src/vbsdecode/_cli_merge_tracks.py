from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class _MergeTrackCollectionDeps:
    merge_vbs_dumps: Callable[..., tuple[Any, ...]]
    repair_merged_tracks_dos_crc: Callable[..., tuple[Any, ...]]
    summarize_amigados_checks: Callable[[dict[int, dict[int, bytes]]], Any]


def _collect_merged_tracks(  # noqa: PLR0913
    dumps,
    *,
    verify_amiga_dos: bool,
    repair: bool,
    desperate_repair: bool,
    repair_blocks=None,
    block_selection,
    repair_budget,
    on_track_done: Callable[[int, int], None],
    on_dos_repair_done: Callable[[int, int], None] | None,
    adf_track_count: int,
    sectors_per_track: int,
    deps: _MergeTrackCollectionDeps,
) -> tuple[tuple[Any, ...], bool]:
    def _run_merge_pass(*, verify_amiga_dos: bool) -> tuple[Any, ...]:
        on_track_done(0, adf_track_count)
        return deps.merge_vbs_dumps(
            dumps,
            repair=repair,
            desperate_repair=desperate_repair,
            repair_blocks=repair_blocks,
            block_selection=block_selection,
            verify_amiga_dos=verify_amiga_dos,
            repair_budget=repair_budget,
            on_track_done=on_track_done,
        )

    dos_repair_enabled = False
    if verify_amiga_dos:
        preview_tracks = _run_merge_pass(verify_amiga_dos=False)
        preview_sector_payloads_by_track = {
            merged_track.group_key: {
                sector.sector_nr: sector.payload
                for sector in merged_track.sectors
                if 0 <= sector.sector_nr < sectors_per_track
            }
            for merged_track in preview_tracks
            if 0 <= merged_track.group_key < adf_track_count
        }
        dos_repair_enabled = deps.summarize_amigados_checks(preview_sector_payloads_by_track).disk_detected
        if dos_repair_enabled:
            if on_dos_repair_done is not None:
                on_dos_repair_done(0, len(preview_tracks))
            merged_tracks = deps.repair_merged_tracks_dos_crc(
                preview_tracks,
                repair_budget=repair_budget,
                on_track_done=on_dos_repair_done,
                quiet_repair=on_dos_repair_done is not None,
            )
        else:
            merged_tracks = preview_tracks
    else:
        merged_tracks = _run_merge_pass(verify_amiga_dos=False)
    return merged_tracks, dos_repair_enabled
