from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from . import constants as _constants
from ._amigados_summary import (
    _DosVerificationSummary,
    _format_bad_sector_entry,
    _resolve_floppy_disk_label,
)
from ._decode_types import _FrameDecodeBlocks, _HybridWindowReport
from ._merge_footer import _MergeFooterContext, _print_merge_footer
from ._phase2_merge import _MergedTrackFinalizeStats, _missing_track_nrs
from ._summary_formatting import (
    _format_track_label,
    _format_track_position,
    _percent,
    _score_basis_points,
)
from ._track_reporting import _format_block_repair_counts
from .block_decode import DecodedBlock
from .console_colors import _paint
from .constants import BLOCKS_PER_TRACK, SECTORS_PER_TRACK
from .floppy_restore import _slot_overlapping_block_numbers


@dataclass(frozen=True)
class _MergeSummaryState:
    total_tracks: int
    total_sectors: int
    missing_track_nrs: tuple[int, ...]
    total_expected_sectors: int
    total_missing_sectors: int
    is_partial: bool
    label: str
    output_label: str
    detected_vbs_version: str
    total_selected_bad_checksum: int
    total_vbs_bad_remaining: int
    total_vbs_ok: int
    total_sampled_vbs_slots: int
    total_sampled_vbs_crc_ok: int
    total_sampled_vbs_crc_bad: int
    block_repair_counts_text: str | None
    unknown_only_frame_ranges: str | None
    missing_full_data_frame_ranges: str | None
    sampling_processing_time: str | None
    video_position_text: str | None
    checksum_alternatives_summary: str | None
    hybrid_windows: tuple[_HybridWindowReport, ...]
    pct_backup_quality: int
    quality_score_bp: int
    quality_is_perfect: bool


@dataclass(frozen=True)
class _MergeSummaryBuildRequest:
    finalized: _MergedTrackFinalizeStats
    adf_track_count: int
    decoded_sector_payloads_by_track: dict[int, dict[int, bytes]]
    label: str
    merged_tracks: Sequence[object]
    dumps: Sequence[object]
    total_selected_sum_checksum: int
    total_selected_crc8_checksum: int
    effective_vbs_mode: str
    sampling_processing_time: str | None
    video_position_text: str | None
    checksum_alternatives_summary: str | None
    hybrid_windows: tuple[_HybridWindowReport, ...]


@dataclass(frozen=True)
class _MergeSummaryBuildDeps:
    track_crc_stats: Callable[[tuple[DecodedBlock, ...]], tuple[int, int, int, int]]
    detect_vbs_version: Callable[..., str]


def _vbs_dump_track_group_key(track: object, *, multi_file_merge: bool) -> int:
    if multi_file_merge:
        return track.source_track_index
    return track.track_nr if track.track_nr is not None else track.source_track_index


def _frame_report_is_unknown_only(frame_report: _FrameDecodeBlocks) -> bool:
    blocks = getattr(frame_report, "blocks", None)
    if blocks is None:
        slot_blocks = getattr(frame_report, "slot_blocks", ())
        has_blocks = any(block is not None for block in slot_blocks)
    else:
        has_blocks = bool(blocks)

    if has_blocks or frame_report.empty_slot_indices or not frame_report.slot_errors:
        return False

    categories_by_slot: dict[int, set[str]] = {}
    for error in frame_report.slot_errors:
        categories_by_slot.setdefault(error.slot_index, set()).add(error.category)

    expected_slot_count = getattr(frame_report, "block_count", 0) or _constants.BLOCKS_PER_FRAME
    return len(categories_by_slot) == expected_slot_count and all(
        categories == {"Unknown"} for categories in categories_by_slot.values()
    )


def _format_interlaced_frame_number(frame_number: int) -> str:
    return f"{frame_number // 2}{'A' if frame_number % 2 == 0 else 'B'}"


def _format_contiguous_frame_ranges(
    frame_numbers: Sequence[int],
    *,
    interlaced: bool = False,
) -> str | None:
    if not frame_numbers:
        return None

    def frame_label(frame_number: int) -> str:
        return _format_interlaced_frame_number(frame_number) if interlaced else str(frame_number)

    ranges: list[str] = []
    start = frame_numbers[0]
    previous = start
    for frame_number in frame_numbers[1:]:
        if frame_number == previous + 1:
            previous = frame_number
            continue
        ranges.append(f"{frame_label(start)}-{frame_label(previous)}" if start != previous else frame_label(start))
        start = frame_number
        previous = frame_number
    ranges.append(f"{frame_label(start)}-{frame_label(previous)}" if start != previous else frame_label(start))
    return ", ".join(ranges)


def _dump_scan_mode(dump: object) -> str | None:
    invocation = getattr(dump, "invocation", None)
    if not isinstance(invocation, dict):
        return None
    scan = invocation.get("scan")
    return scan if isinstance(scan, str) else None


def _dump_uses_paired_frame_numbers(dump: object) -> bool:
    invocation = getattr(dump, "invocation", None)
    return _dump_scan_mode(dump) == "i" and not (
        isinstance(invocation, dict) and invocation.get("repeated_field_parity") in (0, 1)
    )


def _collect_unknown_only_frame_ranges_text(
    dumps: Sequence[object],
    *,
    valid_group_keys: set[int],
    multi_file_merge: bool,
) -> str | None:
    frame_numbers = sorted(
        {
            frame_report.frame_number
            for dump in dumps
            for track in dump.tracks
            if _vbs_dump_track_group_key(track, multi_file_merge=multi_file_merge) in valid_group_keys
            for frame_report in track.frame_reports
            if _frame_report_is_unknown_only(frame_report)
        }
    )
    return _format_contiguous_frame_ranges(
        frame_numbers,
        interlaced=any(_dump_uses_paired_frame_numbers(dump) for dump in dumps),
    )


def _frame_report_has_decoded_data(frame_report: object) -> bool:
    return getattr(frame_report, "block_count", 0) > 0


def _collect_missing_full_data_frame_ranges_text(
    dumps: Sequence[object],
    *,
    valid_group_keys: set[int],
    multi_file_merge: bool,
    unrecovered_group_keys: set[int] | None = None,
) -> str | None:
    missing_field_numbers: set[int] = set()
    paired_frame_numbers = False
    for dump in dumps:
        if _dump_scan_mode(dump) != "i":
            continue
        paired_frame_numbers = paired_frame_numbers or _dump_uses_paired_frame_numbers(dump)
        expected_field_numbers: set[int] = set()
        data_field_numbers: set[int] = set()
        seen_source_track_indices: set[int] = set()
        for track in dump.tracks:
            group_key = _vbs_dump_track_group_key(track, multi_file_merge=multi_file_merge)
            if group_key not in valid_group_keys:
                continue
            if unrecovered_group_keys is not None and group_key not in unrecovered_group_keys:
                continue
            source_track_index = getattr(track, "source_track_index", None)
            if isinstance(source_track_index, int) and not isinstance(source_track_index, bool):
                if source_track_index in seen_source_track_indices:
                    continue
                seen_source_track_indices.add(source_track_index)
            track_start = getattr(track, "start_frame", None)
            if isinstance(track_start, int) and not isinstance(track_start, bool):
                expected_field_numbers.update(
                    range(track_start, track_start + _constants.FRAMES_PER_TRACK * _constants.TRACK_REPEAT_COUNT)
                )
            for frame_report in track.frame_reports:
                if _frame_report_has_decoded_data(frame_report):
                    data_field_numbers.add(frame_report.frame_number)
        missing_field_numbers.update(expected_field_numbers - data_field_numbers)
    return _format_contiguous_frame_ranges(sorted(missing_field_numbers), interlaced=paired_frame_numbers)


def _build_merge_summary_state(
    request: _MergeSummaryBuildRequest,
    *,
    deps: _MergeSummaryBuildDeps,
) -> _MergeSummaryState:
    total_tracks = request.finalized.correct_tracks + request.finalized.bad_tracks
    missing_track_nrs = _missing_track_nrs(request.adf_track_count, request.decoded_sector_payloads_by_track.keys())
    total_expected_sectors = request.adf_track_count * SECTORS_PER_TRACK
    total_missing_sectors = len(missing_track_nrs) * SECTORS_PER_TRACK
    label_text = _resolve_floppy_disk_label(
        request.label,
        decoded_sector_payloads_by_track=request.decoded_sector_payloads_by_track,
    )
    total_selected_bad_checksum = sum(
        track.selected_bad_checksum for track in request.merged_tracks if 0 <= track.track_nr < request.adf_track_count
    )
    total_vbs_bad_remaining = max(0, total_selected_bad_checksum - request.finalized.total_repaired_blocks)
    valid_group_keys = {
        track.group_key for track in request.merged_tracks if 0 <= track.group_key < request.adf_track_count
    }
    unrecovered_group_keys = {
        track.group_key
        for track in request.merged_tracks
        if track.missing_block_count > 0 or any(not sector.checksum_ok for sector in track.sectors)
    }
    multi_file_merge = len(request.dumps) > 1
    total_sampled_vbs_slots = 0
    total_sampled_vbs_crc_ok = 0
    total_sampled_vbs_crc_bad = 0
    selected_blocks_for_repair_counts: list[DecodedBlock] = []
    for merged_track in request.merged_tracks:
        selected_blocks = getattr(merged_track, "selected_blocks", None)
        if isinstance(selected_blocks, dict):
            selected_blocks_for_repair_counts.extend(selected_blocks.values())
    for dump in request.dumps:
        for track in dump.tracks:
            if _vbs_dump_track_group_key(track, multi_file_merge=multi_file_merge) not in valid_group_keys:
                continue
            decoded_count, crc_ok_count, crc_bad_count, _ = deps.track_crc_stats(track.blocks)
            total_sampled_vbs_slots += decoded_count
            total_sampled_vbs_crc_ok += crc_ok_count
            total_sampled_vbs_crc_bad += crc_bad_count
    unknown_only_frame_ranges = _collect_unknown_only_frame_ranges_text(
        request.dumps,
        valid_group_keys=valid_group_keys,
        multi_file_merge=multi_file_merge,
    )
    missing_full_data_frame_ranges = _collect_missing_full_data_frame_ranges_text(
        request.dumps,
        valid_group_keys=valid_group_keys,
        multi_file_merge=multi_file_merge,
        unrecovered_group_keys=unrecovered_group_keys,
    )
    is_partial = total_missing_sectors > 0
    quality_is_perfect = (
        request.finalized.total_vbs_missing == 0 and total_selected_bad_checksum == 0 and not is_partial
    )
    sampled_quality_denominator = total_sampled_vbs_crc_ok + total_sampled_vbs_crc_bad
    pct_backup_quality = (
        total_sampled_vbs_crc_ok * 100 // sampled_quality_denominator
        if sampled_quality_denominator
        else (request.finalized.total_good_sectors * 100 // total_expected_sectors if total_expected_sectors else 0)
    )
    quality_score_bp = _score_basis_points(request.finalized.total_good_sectors, total_expected_sectors)
    return _MergeSummaryState(
        total_tracks=total_tracks,
        total_sectors=total_tracks * SECTORS_PER_TRACK,
        missing_track_nrs=missing_track_nrs,
        total_expected_sectors=total_expected_sectors,
        total_missing_sectors=total_missing_sectors,
        is_partial=is_partial,
        label=label_text,
        output_label=label_text,
        detected_vbs_version=deps.detect_vbs_version(
            request.total_selected_sum_checksum,
            request.total_selected_crc8_checksum,
            request.effective_vbs_mode,
            top_white_marker_detected=any(dump.detected_vbs_version == "3.0+" for dump in request.dumps),
        ),
        total_selected_bad_checksum=total_selected_bad_checksum,
        total_vbs_bad_remaining=total_vbs_bad_remaining,
        total_vbs_ok=max(0, request.finalized.total_vbs_present - total_vbs_bad_remaining),
        total_sampled_vbs_slots=total_sampled_vbs_slots,
        total_sampled_vbs_crc_ok=total_sampled_vbs_crc_ok,
        total_sampled_vbs_crc_bad=total_sampled_vbs_crc_bad,
        block_repair_counts_text=_format_block_repair_counts(selected_blocks_for_repair_counts),
        unknown_only_frame_ranges=unknown_only_frame_ranges,
        missing_full_data_frame_ranges=missing_full_data_frame_ranges,
        sampling_processing_time=request.sampling_processing_time,
        video_position_text=request.video_position_text,
        checksum_alternatives_summary=request.checksum_alternatives_summary,
        hybrid_windows=request.hybrid_windows,
        pct_backup_quality=pct_backup_quality,
        quality_score_bp=quality_score_bp,
        quality_is_perfect=quality_is_perfect,
    )


@dataclass(frozen=True)
class _MergeSummaryPrintRequest:
    summary_state: _MergeSummaryState
    finalized: _MergedTrackFinalizeStats
    dos_summary: _DosVerificationSummary
    frame_reports_by_group_key: dict[int, tuple[_FrameDecodeBlocks, ...]]
    dos_disk_detected: bool | None
    dos_checks_total: int
    dos_checks_failed: int
    repaired_block_entries: Sequence[tuple[int, int, int] | object]
    verify_amiga_dos: bool
    very_verbose: bool
    verbose: bool
    adf_track_count: int


def _paint_count_percent(value: int, total: int, ok_role: str, bad_value: int, *, stream=None) -> str:
    role = ok_role if bad_value == 0 else "track"
    return _paint(f"{value} ({_percent(value, total)}%)", role, stream=stream)


def _paint_bad_count_percent(value: int, total: int, *, stream=None) -> str:
    role = "bad" if value else "ok"
    return _paint(f"{value} ({_percent(value, total)}%)", role, stream=stream)


def _format_frame_slot_ref(frame_report: _FrameDecodeBlocks, slot_index: int) -> str:
    return f"{frame_report.frame_number}.{slot_index:02d}"


def _track_problem_frame_slot_refs(
    frame_reports: Sequence[_FrameDecodeBlocks],
    block_numbers: set[int],
    *,
    limit: int = 12,
) -> tuple[list[str], int]:
    refs: list[str] = []
    total = 0
    for frame_report in frame_reports:
        for slot_index, block in enumerate(frame_report.blocks):
            if block.normalized_block_number not in block_numbers:
                continue
            total += 1
            if len(refs) < limit:
                refs.append(_format_frame_slot_ref(frame_report, slot_index))
    return refs, total


def _print_bad_sector_frame_slot_summary(
    request: _MergeSummaryPrintRequest,
    *,
    track_nr: int,
    sector_numbers: Sequence[int],
) -> None:
    if not request.verbose or not sector_numbers:
        return
    print("  Problem sector frame/slot map:")
    for sector_nr in sorted(sector_numbers):
        block_numbers = set(_slot_overlapping_block_numbers(sector_nr))
        refs, total = _track_problem_frame_slot_refs(
            request.frame_reports_by_group_key.get(track_nr, ()),
            block_numbers,
        )
        abs_sector = track_nr * SECTORS_PER_TRACK + sector_nr
        block_text = ",".join(f"b{block_nr:03d}" for block_nr in sorted(block_numbers))
        if refs:
            more_text = f" (+{total - len(refs)} more)" if total > len(refs) else ""
            location_text = f"slots {', '.join(refs)}{more_text}"
        else:
            location_text = "slots unknown (no frame reports in dump)"
        print(
            f"    {_paint(_format_track_position(track_nr), 'track')} sector {abs_sector} "
            f"(local {sector_nr}, {block_text}): {_paint(location_text, 'track')}"
        )


def _print_merge_summary_alternatives(summary_state: _MergeSummaryState) -> None:
    if summary_state.checksum_alternatives_summary is not None:
        print(f"  Checksum-valid alternatives: {_paint(summary_state.checksum_alternatives_summary, 'track')}")


def _print_merge_summary_hybrid_windows(summary_state: _MergeSummaryState) -> None:
    if not summary_state.hybrid_windows:
        return
    print(f"  Hybrid track windows: {_paint(str(len(summary_state.hybrid_windows)), 'track')}")
    for report in summary_state.hybrid_windows:
        mixed_tracks = ", ".join(
            f"T{track_nr // 2:02d}.{track_nr % 2}={count}" for track_nr, count in report.mix_counts
        )
        selected_suffix = " selected" if report.candidate_start == report.selected_start else " rejected"
        detected_text = "unknown" if report.detected_track_nr is None else _format_track_label(report.detected_track_nr)
        print(
            "    "
            f"src={report.track_index:03d} req={report.requested_start} cand={report.candidate_start}"
            f" -> {report.selected_start}{selected_suffix} detected={detected_text} mixed {mixed_tracks}"
        )


def _print_merge_summary_verbose_sections(request: _MergeSummaryPrintRequest) -> None:
    if not (request.verbose or request.very_verbose):
        return
    _print_merge_summary_alternatives(request.summary_state)
    _print_merge_summary_hybrid_windows(request.summary_state)


def _print_merge_summary_sampled_vbs(summary_state: _MergeSummaryState) -> None:
    sampled_slots_role = "ok" if summary_state.total_sampled_vbs_crc_bad == 0 else "track"
    sampled_crc_ok_text = _paint(
        str(summary_state.total_sampled_vbs_crc_ok),
        "ok" if summary_state.total_sampled_vbs_crc_bad == 0 else "track",
    )
    sampled_vbs_parts = [
        f"{_paint(str(summary_state.total_sampled_vbs_slots), sampled_slots_role)} decoded",
        f"{sampled_crc_ok_text} OK",
    ]
    if summary_state.total_sampled_vbs_crc_bad:
        sampled_vbs_parts.append(f"{_paint(str(summary_state.total_sampled_vbs_crc_bad), 'bad')} bad CRC")
    print(f"  VBS Slots sampled: {', '.join(sampled_vbs_parts)}")
    if summary_state.block_repair_counts_text is not None:
        print(f"  VBS block repairs: {summary_state.block_repair_counts_text}")
    if summary_state.missing_full_data_frame_ranges is not None:
        print(f"  Missing full data frames: {summary_state.missing_full_data_frame_ranges}")
    if summary_state.unknown_only_frame_ranges is not None:
        print(f"  UNKNOWN-only data frames: {summary_state.unknown_only_frame_ranges}")


def _print_merge_summary(request: _MergeSummaryPrintRequest) -> None:
    summary_state = request.summary_state
    finalized = request.finalized
    if summary_state.is_partial:
        print(f"\n{_paint('Backup partially restored:', 'track')} {_paint(summary_state.label, 'bad')}")
    else:
        print(f"\n{_paint('Backup restored:', 'track')} {_paint(summary_state.label, 'ok')}")
    detected_vbs_role = "ok" if summary_state.detected_vbs_version != "unknown" else "track"
    print(f"  VBS version detected: {_paint(summary_state.detected_vbs_version, detected_vbs_role)}")
    quality_role = "ok" if summary_state.quality_is_perfect else "bad" if summary_state.is_partial else "track"
    print(f"  Backup quality: {_paint(f'{summary_state.pct_backup_quality}%', quality_role)}")
    if (request.verbose or request.very_verbose) and summary_state.video_position_text is not None:
        print(f"  Video position: {summary_state.video_position_text}")

    total_vbs_expected = summary_state.total_tracks * BLOCKS_PER_TRACK
    _print_merge_summary_sampled_vbs(summary_state)
    _print_merge_summary_verbose_sections(request)

    if summary_state.sampling_processing_time is not None:
        print(f"  Sampling Processing Time: {summary_state.sampling_processing_time}")

    detected_blocks_role = "ok" if finalized.total_vbs_missing == 0 else "track"
    vbs_blocks_parts = [
        f"{_paint(f'{finalized.total_vbs_present}/{total_vbs_expected} ', detected_blocks_role)}"
        f"({_percent(finalized.total_vbs_present, total_vbs_expected)}%) detected"
    ]
    if finalized.total_vbs_missing:
        vbs_blocks_parts.append(f"{_paint_bad_count_percent(finalized.total_vbs_missing, total_vbs_expected)} missed")
    print(f"  VBS Blocks: {', '.join(vbs_blocks_parts)}")

    vbs_ok_text = _paint_count_percent(
        summary_state.total_vbs_ok,
        total_vbs_expected,
        "ok",
        summary_state.total_selected_bad_checksum,
    )
    vbs_checksum_parts = [f"{vbs_ok_text} OK"]
    if summary_state.total_vbs_bad_remaining:
        vbs_checksum_parts.append(
            f"{_paint_bad_count_percent(summary_state.total_vbs_bad_remaining, total_vbs_expected)} bad"
        )
    if finalized.total_repaired_blocks:
        repaired_block_text = (
            f"{finalized.total_repaired_blocks} ({_percent(finalized.total_repaired_blocks, total_vbs_expected)}%)"
        )
        vbs_checksum_parts.append(f"{_paint(repaired_block_text, 'track')} repaired")
    print(f"  VBS Block Checksums: {', '.join(vbs_checksum_parts)}")

    total_mfm_good_sectors = max(0, summary_state.total_sectors - finalized.total_mfm_bad_sectors)
    mfm_good_text = _paint_count_percent(
        total_mfm_good_sectors,
        summary_state.total_expected_sectors,
        "ok",
        finalized.total_mfm_bad_sectors + summary_state.total_missing_sectors,
    )
    mfm_crc_parts = [f"{mfm_good_text} correct"]
    if finalized.total_mfm_bad_sectors:
        mfm_crc_parts.append(
            f"{_paint_bad_count_percent(finalized.total_mfm_bad_sectors, summary_state.total_expected_sectors)} bad"
        )
    if summary_state.total_missing_sectors:
        missing_sector_text = (
            f"{summary_state.total_missing_sectors} "
            f"({_percent(summary_state.total_missing_sectors, summary_state.total_expected_sectors)}%)"
        )
        mfm_crc_parts.append(f"{_paint(missing_sector_text, 'bad')} missing")
    print(f"  MFM Sectors CRC: {', '.join(mfm_crc_parts)}")
    if finalized.total_known_repaired_sectors:
        print(f"  Sector repairs: known={finalized.total_known_repaired_sectors}")

    disk_good_text = _paint_count_percent(
        finalized.total_good_sectors,
        summary_state.total_expected_sectors,
        "ok",
        finalized.total_bad_sectors + summary_state.total_missing_sectors,
    )
    disk_sector_parts = [f"{disk_good_text} correct"]
    if finalized.total_bad_sectors:
        disk_sector_parts.append(
            f"{_paint_bad_count_percent(finalized.total_bad_sectors, summary_state.total_expected_sectors)} bad"
        )
    if summary_state.total_missing_sectors:
        missing_disk_sector_text = (
            f"{summary_state.total_missing_sectors} "
            f"({_percent(summary_state.total_missing_sectors, summary_state.total_expected_sectors)}%)"
        )
        disk_sector_parts.append(f"{_paint(missing_disk_sector_text, 'bad')} missing")
    print(f"  Disk Sectors: {', '.join(disk_sector_parts)}")

    if finalized.all_bad_sectors:
        by_track: dict[int, list[int]] = {}
        for track_nr, sector_nr in finalized.all_bad_sectors:
            by_track.setdefault(track_nr, []).append(sector_nr)
        print("  Bad sector list:")
        for track_nr, sector_numbers in sorted(by_track.items()):
            bad_sector_entries = [
                _format_bad_sector_entry(track_nr, sector_nr, request.dos_summary)
                for sector_nr in sorted(sector_numbers)
            ]
            print(
                f"    {_paint(_format_track_position(track_nr), 'track')} "
                f"(track {track_nr:03d}): {_paint(', '.join(bad_sector_entries), 'bad')}"
            )
            _print_bad_sector_frame_slot_summary(request, track_nr=track_nr, sector_numbers=sector_numbers)

    _print_merge_footer(
        context=_MergeFooterContext(
            very_verbose=request.very_verbose,
            repaired_block_entries=request.repaired_block_entries,
            missing_track_nrs=list(summary_state.missing_track_nrs),
            verify_amiga_dos=request.verify_amiga_dos,
            dos_disk_detected=request.dos_disk_detected,
            dos_checks_total=request.dos_checks_total,
            dos_checks_failed=request.dos_checks_failed,
            total_sectors=summary_state.total_sectors,
            dos_summary=request.dos_summary,
            verbose=request.verbose,
            all_bad_sectors=finalized.all_bad_sectors,
            adf_track_count=request.adf_track_count,
            paint=_paint,
        ),
    )
