from __future__ import annotations

from dataclasses import dataclass

from . import console_colors as _console_colors
from ._summary_formatting import (
    _format_repaired_block_summary_entry,
    _format_track_position,
    _format_track_ranges,
)


@dataclass(frozen=True)
class _MergeFooterContext:
    very_verbose: bool
    repaired_block_entries: object
    missing_track_nrs: list[int]
    verify_amiga_dos: bool
    dos_disk_detected: bool | None
    dos_checks_total: int
    dos_checks_failed: int
    total_sectors: int
    dos_summary: object
    verbose: bool
    all_bad_sectors: list[tuple[int, int]]
    adf_track_count: int
    paint: object


def _print_repaired_blocks(repaired_block_entries, paint) -> None:
    repaired_by_track: dict[int | None, list] = {}
    for repaired_entry in repaired_block_entries:
        repaired_by_track.setdefault(repaired_entry.track_nr, []).append(repaired_entry)
    print(f"  Repaired blocks ({len(repaired_block_entries)}):")
    for track_nr in sorted(repaired_by_track, key=lambda value: (value is None, value if value is not None else -1)):
        entries_for_track = sorted(
            repaired_by_track[track_nr],
            key=lambda entry: (
                entry.frame_number is None,
                entry.frame_number if entry.frame_number is not None else -1,
                entry.slot_index is None,
                entry.slot_index if entry.slot_index is not None else -1,
                entry.block_number,
                entry.repair_actions,
            ),
        )
        if track_nr is None:
            print(f"    {paint('Unknown track', 'track')}:")
        else:
            print(f"    {paint(_format_track_position(track_nr), 'track')} (track {track_nr:03d}):")
        for repaired_entry in entries_for_track:
            line = _format_repaired_block_summary_entry(
                repaired_entry.frame_number,
                repaired_entry.slot_index,
                repaired_entry.block_number,
                repaired_entry.repair_actions,
                selected=repaired_entry.selected,
            )
            role = "ok" if repaired_entry.selected else "track"
            print(f"      {paint(line, role)}")


def _print_amigados_summary(context: _MergeFooterContext) -> None:
    if not context.verify_amiga_dos:
        return
    if not context.dos_disk_detected:
        print(f"  AmigaDOS Sectors CRC: {context.paint('skipped (not DOS disk)', 'track')}")
        return

    dos_checked_ok = context.dos_checks_total - context.dos_checks_failed
    dos_used_non_checksummed = sum(
        len(sector_nrs) for sector_nrs in context.dos_summary.used_non_checksummed_sector_nrs_by_track.values()
    )
    dos_not_checked = max(0, context.total_sectors - context.dos_checks_total - dos_used_non_checksummed)
    bad_suffix = ""
    if context.dos_summary.bad_unused_sectors:
        bad_suffix = f" ({context.paint(str(context.dos_summary.bad_unused_sectors), 'track')} unused)"
    summary_parts = [
        "  AmigaDOS Sectors CRC: "
        f"{context.paint(str(dos_checked_ok), 'ok' if context.dos_checks_failed == 0 else 'track')} correct, "
        f"{context.paint(str(context.dos_checks_failed), 'bad' if context.dos_checks_failed else 'ok')} bad{bad_suffix}"
    ]
    if dos_used_non_checksummed:
        summary_parts.append(f", {context.paint(str(dos_used_non_checksummed), 'track')} used without checksum")
    summary_parts.append(f", {context.paint(str(dos_not_checked), 'track' if dos_not_checked else 'ok')} not checked")
    print("".join(summary_parts))


def _print_track_status_grid(
    missing_track_nrs: list[int], all_bad_sectors: list[tuple[int, int]], adf_track_count: int
) -> None:
    missing_set = set(missing_track_nrs)
    bad_count_by_track: dict[int, int] = {}
    for track_nr, _ in all_bad_sectors:
        bad_count_by_track[track_nr] = bad_count_by_track.get(track_nr, 0) + 1
    half = adf_track_count // 2
    rst = _console_colors._ANSI_RESET
    for row_idx, (row_start, row_end) in enumerate(((0, half), (half, adf_track_count))):
        cells: list[str] = []
        for track_nr in range(row_start, row_end):
            if track_nr in missing_set:
                cells.append(f"\x1b[100;30mX{rst}")
            elif track_nr in bad_count_by_track:
                bad_count = bad_count_by_track[track_nr]
                cell = str(bad_count) if bad_count <= 9 else "X"
                cells.append(f"\x1b[41;30m{cell}{rst}")
            else:
                cells.append(f"\x1b[42;30m {rst}")
        prefix = "|-" if row_idx == 0 else "`-"
        label_start = f"T{row_start // 2:02d}.{row_start % 2}"
        label_end = f"T{(row_end - 1) // 2:02d}.{(row_end - 1) % 2}"
        print(f"  {prefix} {label_start} - {label_end} [{''.join(cells)}]")


def _print_merge_footer(*, context: _MergeFooterContext) -> None:
    if context.very_verbose and context.repaired_block_entries:
        _print_repaired_blocks(context.repaired_block_entries, context.paint)

    if context.missing_track_nrs:
        print(f"  Tracks missing: {context.paint(_format_track_ranges(context.missing_track_nrs), 'bad')}")

    _print_amigados_summary(context)

    if context.verbose or context.very_verbose:
        _print_track_status_grid(context.missing_track_nrs, context.all_bad_sectors, context.adf_track_count)
