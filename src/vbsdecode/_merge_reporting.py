from __future__ import annotations

from .amigados_verify import (
    should_verify_bootblock_checksum,
    verify_bootblock_checksum,
    verify_dos_sector,
    verify_normal_block_checksum,
)
from .constants import SECTORS_PER_TRACK
from .floppy_restore import SelectionRepairReport


def _count_repaired_blocks(repair_report: SelectionRepairReport | None) -> int:
    if repair_report is None:
        return 0
    return len({block_nr for repair_pass in repair_report.applied_passes for block_nr, _ in repair_pass.changed_blocks})


def _format_vbs_issue_summary(
    *,
    missing_block_count: int,
    selected_bad_checksum: int,
    repair_report: SelectionRepairReport | None,
) -> tuple[str | None, int]:
    repaired_blocks = _count_repaired_blocks(repair_report)
    remaining_bad = max(0, selected_bad_checksum - repaired_blocks)
    parts: list[str] = []
    if missing_block_count:
        parts.append(f"missing {missing_block_count}")
    if selected_bad_checksum:
        parts.append(f"checksum {selected_bad_checksum}->{remaining_bad}")
    return (", ".join(parts) if parts else None), remaining_bad


def _format_sector_issue_summary(*, mfm_bad_count: int, dos_bad_count: int) -> str | None:
    parts: list[str] = []
    if mfm_bad_count:
        parts.append(f"MFM {mfm_bad_count}")
    if dos_bad_count:
        parts.append(f"DOS {dos_bad_count}")
    return ", ".join(parts) if parts else None


def _phase2_track_crc_stats(
    *,
    present_block_count: int,
    remaining_bad_count: int,
) -> tuple[int, int]:
    crc_bad_count = max(0, remaining_bad_count)
    crc_ok_count = max(0, present_block_count - crc_bad_count)
    return crc_ok_count, crc_bad_count


def _phase2_track_decoded_count(
    *,
    candidate_count: int,
    candidate_blocks,
) -> int:
    if candidate_blocks is None:
        return candidate_count
    return sum(len(entries) for entries in candidate_blocks.values())


def _summarize_track_amigados_checks(
    track_nr: int,
    sector_payloads: dict[int, bytes],
    dos_summary,
    *,
    dos_sector_usage,
) -> tuple[int, int, int]:
    checks_total = 0
    checks_failed = 0
    used_non_checksummed = 0

    for sector_nr, payload in sorted(sector_payloads.items()):
        block_index = track_nr * SECTORS_PER_TRACK + sector_nr
        if dos_summary.bitmap_block_index is not None and block_index == dos_summary.bitmap_block_index:
            checks_total += 1
            if not verify_normal_block_checksum(payload, checksum_offset=0):
                checks_failed += 1
            continue
        verification = verify_dos_sector(block_index, payload)
        if not verification.checked:
            if dos_sector_usage(dos_summary, track_nr, sector_nr) is True:
                used_non_checksummed += 1
            continue
        checks_total += 1
        if not verification.checksum_ok:
            checks_failed += 1

    if track_nr == 0:
        block0 = sector_payloads.get(0)
        block1 = sector_payloads.get(1)
        if block0 is not None and block1 is not None and should_verify_bootblock_checksum(block0):
            checks_total += 1
            if not verify_bootblock_checksum(block0, block1):
                checks_failed += 1

    return checks_total, checks_failed, used_non_checksummed
