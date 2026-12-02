from __future__ import annotations

from dataclasses import dataclass, field

from .amigados_verify import (
    DOS_ROOT_BLOCK_INDEX,
    UNKNOWN_DISK_LABEL,
    build_dos_block_usage_map,
    get_root_bitmap_block_index,
    get_root_disk_name,
    is_valid_dos_root_block,
    normalize_disk_label,
    should_verify_bootblock_checksum,
    verify_bootblock_checksum,
    verify_dos_sector,
    verify_normal_block_checksum,
)
from .constants import SECTORS_PER_TRACK


@dataclass(frozen=True)
class _DosVerificationSummary:
    disk_detected: bool
    checks_total: int
    checks_failed: int
    bad_sector_nrs_by_track: dict[int, frozenset[int]]
    bitmap_block_index: int | None = None
    used_block_nrs: frozenset[int] = frozenset()
    sector_usage_known: bool = False
    bad_unused_sectors: int = 0
    used_non_checksummed_sector_nrs_by_track: dict[int, frozenset[int]] = field(default_factory=dict)


def _dos_sector_usage(summary: _DosVerificationSummary, track_nr: int, sector_nr: int) -> bool | None:
    if not summary.sector_usage_known:
        return None

    block_index = track_nr * SECTORS_PER_TRACK + sector_nr
    if block_index < 2:
        return None
    return block_index in summary.used_block_nrs


def _format_bad_sector_entry(track_nr: int, sector_nr: int, dos_summary: _DosVerificationSummary) -> str:
    block_index = track_nr * SECTORS_PER_TRACK + sector_nr
    usage = _dos_sector_usage(dos_summary, track_nr, sector_nr)
    if usage is True:
        return f"{block_index} (used!)"
    if usage is False:
        return f"{block_index} (unused)"
    return str(block_index)


def _build_sector_usage_summary(
    decoded_sector_payloads_by_track: dict[int, dict[int, bytes]], root_payload: bytes
) -> tuple[int | None, frozenset[int], bool]:
    used_block_nrs = frozenset[int]()
    sector_usage_known = False
    bitmap_block_index = get_root_bitmap_block_index(root_payload)
    if bitmap_block_index is None:
        return None, used_block_nrs, sector_usage_known

    bitmap_track_nr = bitmap_block_index // SECTORS_PER_TRACK
    bitmap_sector_nr = bitmap_block_index % SECTORS_PER_TRACK
    bitmap_payload = decoded_sector_payloads_by_track.get(bitmap_track_nr, {}).get(bitmap_sector_nr)
    if bitmap_payload is None:
        return bitmap_block_index, used_block_nrs, sector_usage_known

    block_usage_map = build_dos_block_usage_map(bitmap_payload)
    if block_usage_map is None:
        return bitmap_block_index, used_block_nrs, sector_usage_known

    used_block_nrs = frozenset(block_index for block_index, is_used in block_usage_map.items() if is_used)
    return bitmap_block_index, used_block_nrs, True


def _scan_dos_sector_checks(
    decoded_sector_payloads_by_track: dict[int, dict[int, bytes]],
    *,
    bitmap_block_index: int | None,
    used_block_nrs: frozenset[int],
    sector_usage_known: bool,
) -> tuple[int, int, dict[int, set[int]], dict[int, set[int]]]:
    checks_total = 0
    checks_failed = 0
    bad_sector_nrs_by_track: dict[int, set[int]] = {}
    used_non_checksummed_sector_nrs_by_track: dict[int, set[int]] = {}

    for track_nr, sector_payloads in sorted(decoded_sector_payloads_by_track.items()):
        for sector_nr, payload in sorted(sector_payloads.items()):
            block_index = track_nr * SECTORS_PER_TRACK + sector_nr
            if bitmap_block_index is not None and block_index == bitmap_block_index:
                checks_total += 1
                if not verify_normal_block_checksum(payload, checksum_offset=0):
                    checks_failed += 1
                    bad_sector_nrs_by_track.setdefault(track_nr, set()).add(sector_nr)
                continue

            verification = verify_dos_sector(block_index, payload)
            if not verification.checked:
                if sector_usage_known and block_index in used_block_nrs:
                    used_non_checksummed_sector_nrs_by_track.setdefault(track_nr, set()).add(sector_nr)
                continue

            checks_total += 1
            if verification.checksum_ok:
                continue
            checks_failed += 1
            bad_sector_nrs_by_track.setdefault(track_nr, set()).add(sector_nr)

    return (
        checks_total,
        checks_failed,
        bad_sector_nrs_by_track,
        used_non_checksummed_sector_nrs_by_track,
    )


def _verify_bootblock_pair(
    decoded_sector_payloads_by_track: dict[int, dict[int, bytes]],
) -> tuple[int, int, dict[int, set[int]]]:
    checks_total = 0
    checks_failed = 0
    bad_sector_nrs_by_track: dict[int, set[int]] = {}
    bootblock_payloads = decoded_sector_payloads_by_track.get(0, {})
    block0 = bootblock_payloads.get(0)
    block1 = bootblock_payloads.get(1)
    if block0 is None or block1 is None or not should_verify_bootblock_checksum(block0):
        return checks_total, checks_failed, bad_sector_nrs_by_track

    checks_total += 1
    if not verify_bootblock_checksum(block0, block1):
        checks_failed += 1
        bad_sector_nrs_by_track.setdefault(0, set()).add(0)
    return checks_total, checks_failed, bad_sector_nrs_by_track


def _count_bad_unused_sectors(bad_sector_nrs_by_track: dict[int, set[int]], used_block_nrs: frozenset[int]) -> int:
    bad_unused_sectors = 0
    for track_nr, sector_nrs in bad_sector_nrs_by_track.items():
        for sector_nr in sector_nrs:
            block_index = track_nr * SECTORS_PER_TRACK + sector_nr
            if block_index >= 2 and block_index not in used_block_nrs:
                bad_unused_sectors += 1
    return bad_unused_sectors


def _merge_bad_sector_maps(*sector_maps: dict[int, set[int]]) -> dict[int, set[int]]:
    merged: dict[int, set[int]] = {}
    for sector_map in sector_maps:
        for track_nr, sector_nrs in sector_map.items():
            merged.setdefault(track_nr, set()).update(sector_nrs)
    return merged


def _summarize_amigados_checks(
    decoded_sector_payloads_by_track: dict[int, dict[int, bytes]],
) -> _DosVerificationSummary:
    root_track_nr = DOS_ROOT_BLOCK_INDEX // SECTORS_PER_TRACK
    root_sector_nr = DOS_ROOT_BLOCK_INDEX % SECTORS_PER_TRACK
    root_payload = decoded_sector_payloads_by_track.get(root_track_nr, {}).get(root_sector_nr)
    if root_payload is None or not is_valid_dos_root_block(DOS_ROOT_BLOCK_INDEX, root_payload):
        return _DosVerificationSummary(
            disk_detected=False,
            checks_total=0,
            checks_failed=0,
            bad_sector_nrs_by_track={},
        )

    bitmap_block_index, used_block_nrs, sector_usage_known = _build_sector_usage_summary(
        decoded_sector_payloads_by_track,
        root_payload,
    )
    checks_total, checks_failed, bad_sector_nrs_by_track, used_non_checksummed_sector_nrs_by_track = (
        _scan_dos_sector_checks(
            decoded_sector_payloads_by_track,
            bitmap_block_index=bitmap_block_index,
            used_block_nrs=used_block_nrs,
            sector_usage_known=sector_usage_known,
        )
    )
    boot_checks_total, boot_checks_failed, boot_bad_sector_nrs_by_track = _verify_bootblock_pair(
        decoded_sector_payloads_by_track
    )
    checks_total += boot_checks_total
    checks_failed += boot_checks_failed
    bad_sector_nrs_by_track = _merge_bad_sector_maps(bad_sector_nrs_by_track, boot_bad_sector_nrs_by_track)

    bad_unused_sectors = 0
    if sector_usage_known:
        bad_unused_sectors = _count_bad_unused_sectors(bad_sector_nrs_by_track, used_block_nrs)

    return _DosVerificationSummary(
        disk_detected=True,
        checks_total=checks_total,
        checks_failed=checks_failed,
        bad_sector_nrs_by_track={
            track_nr: frozenset(sorted(sector_nrs)) for track_nr, sector_nrs in bad_sector_nrs_by_track.items()
        },
        bitmap_block_index=bitmap_block_index,
        used_block_nrs=used_block_nrs,
        sector_usage_known=sector_usage_known,
        bad_unused_sectors=bad_unused_sectors,
        used_non_checksummed_sector_nrs_by_track={
            track_nr: frozenset(sorted(sector_nrs))
            for track_nr, sector_nrs in used_non_checksummed_sector_nrs_by_track.items()
        },
    )


def _root_payload_from_decoded_sectors(decoded_sector_payloads_by_track: dict[int, dict[int, bytes]]) -> bytes | None:
    root_track_nr = DOS_ROOT_BLOCK_INDEX // SECTORS_PER_TRACK
    root_sector_nr = DOS_ROOT_BLOCK_INDEX % SECTORS_PER_TRACK
    return decoded_sector_payloads_by_track.get(root_track_nr, {}).get(root_sector_nr)


def _resolve_floppy_disk_label(
    header_label: str | None,
    *,
    decoded_sector_payloads_by_track: dict[int, dict[int, bytes]] | None = None,
) -> str:
    label = normalize_disk_label(header_label)
    if label != UNKNOWN_DISK_LABEL or decoded_sector_payloads_by_track is None:
        return label

    root_payload = _root_payload_from_decoded_sectors(decoded_sector_payloads_by_track)
    if root_payload is None:
        return label

    root_label = get_root_disk_name(root_payload)
    if root_label is None:
        return label
    return root_label
