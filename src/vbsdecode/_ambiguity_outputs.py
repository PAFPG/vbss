from __future__ import annotations

from collections.abc import Sequence

from .constants import SECTORS_PER_TRACK
from .floppy_restore import ChecksumTrackVariant


def _variant_changed_sector_nrs(variant: ChecksumTrackVariant) -> tuple[int, ...]:
    """Header sector numbers of the slots a variant changes; the slot index is a track position, not a number."""
    return tuple(
        sorted(
            {
                sector.sector_nr
                for slot_index in variant.changed_slot_indices
                for sector in (variant.sectors[slot_index],)
                if 0 <= sector.sector_nr < SECTORS_PER_TRACK
            }
        )
    )


def _ambiguity_sector_map(
    track_variants_by_track: dict[int, tuple[ChecksumTrackVariant, ...]],
) -> dict[int, tuple[int, ...]]:
    sector_map: dict[int, tuple[int, ...]] = {}
    for track_nr, variants in sorted(track_variants_by_track.items()):
        abs_sectors = sorted(
            {
                track_nr * SECTORS_PER_TRACK + sector_nr
                for variant in variants
                for sector_nr in _variant_changed_sector_nrs(variant)
            }
        )
        sector_map[track_nr] = tuple(abs_sectors)
    return sector_map


def _problem_sector_suffix_tag(
    *,
    all_bad_sectors: Sequence[tuple[int, int]],
    missing_track_nrs: Sequence[int],
    interrupted: bool,
    compact_suffix: bool,
    bad_unused_sectors: Sequence[tuple[int, int]] = (),
) -> str:
    problem_sectors = sorted(
        set(all_bad_sectors)
        | {(track_nr, sector_nr) for track_nr in missing_track_nrs for sector_nr in range(SECTORS_PER_TRACK)}
    )
    if not problem_sectors:
        return ""

    unused = sorted(set(problem_sectors) & set(bad_unused_sectors))
    used = sorted(set(problem_sectors) - set(unused))
    tag = _sector_list_tag("b", used, prefer_ranges=True) if used else ""
    if unused:
        tag += _sector_list_tag("bu", unused, prefer_ranges=True)
    return tag if (interrupted or compact_suffix) else f" {tag}"


def _format_abs_sector_ranges(abs_sectors: Sequence[int]) -> str:
    """Comma-separated absolute sector numbers with consecutive runs as ``start-end``."""
    ranges: list[str] = []
    ordered = sorted(abs_sectors)
    range_start = range_end = ordered[0]
    for sector_nr in ordered[1:]:
        if sector_nr == range_end + 1:
            range_end = sector_nr
            continue
        ranges.append(str(range_start) if range_start == range_end else f"{range_start}-{range_end}")
        range_start = range_end = sector_nr
    ranges.append(str(range_start) if range_start == range_end else f"{range_start}-{range_end}")
    return ",".join(ranges)


def _sector_list_tag(prefix: str, sectors: Sequence[tuple[int, int]], *, prefer_ranges: bool = False) -> str:
    """List up to 15 sectors (or ranges when preferred), otherwise report the count."""
    abs_sectors = [track_nr * SECTORS_PER_TRACK + sector_nr for track_nr, sector_nr in sectors]
    ranges = _format_abs_sector_ranges(abs_sectors)
    if len(abs_sectors) <= 15 or (prefer_ranges and ranges.count(",") < 15):
        return f"[{prefix} {ranges}]"
    return f"[{prefix} {len(abs_sectors)} sectors]"


def _unconfirmed_sector_suffix_tag(
    unconfirmed_sectors: Sequence[tuple[int, int]],
    *,
    compact_suffix: bool,
) -> str:
    if not unconfirmed_sectors:
        return ""
    tag = _sector_list_tag("nc", unconfirmed_sectors)
    return tag if compact_suffix else f" {tag}"
