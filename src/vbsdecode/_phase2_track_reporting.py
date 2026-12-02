from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from ._amigados_summary import _dos_sector_usage, _DosVerificationSummary
from ._decode_types import _FrameDecodeBlocks
from ._merge_reporting import (
    _format_sector_issue_summary,
    _format_vbs_issue_summary,
    _phase2_track_crc_stats,
    _phase2_track_decoded_count,
    _summarize_track_amigados_checks,
)
from ._phase2_merge import (
    _finalize_merged_tracks as _finalize_merged_tracks_impl,
)
from ._phase2_merge import (
    _MergedTrackFinalizeStats,
)
from ._phase2_merge import (
    _MergeTrackFinalizeRequest as _MergeTrackFinalizeRequestImpl,
)
from ._summary_formatting import _format_track_label
from ._track_reporting import (
    _format_block_repair_counts,
    _report_track_frame_blocks_very_verbose,
    _TrackFrameVerboseReportOptions,
)
from .block_decode import DecodedBlock
from .console_colors import _paint
from .constants import BLOCKS_PER_TRACK, SECTORS_PER_TRACK
from .floppy_restore import ChecksumTrackVariant, RepairBudget
from .png_input import FrameSource


@dataclass(frozen=True)
class _MergedTrackSummaryRequest:
    merged_track: object
    track_nr: int
    good_sectors: int
    combined_bad_sector_nrs: set[int]
    remaining_vbs_bad: int
    vbs_issue_text: str | None
    sector_issue_text: str | None
    sector_payloads: dict[int, bytes]
    dos_track_checks_total: int
    dos_track_checks_failed: int
    dos_track_used_non_checksummed: int
    ambiguity_variants_by_track: dict[int, tuple[ChecksumTrackVariant, ...]]
    verify_amiga_dos: bool
    dos_disk_detected: bool | None
    verbose: bool
    very_verbose: bool
    brief: bool


def _print_merged_track_summary(request: _MergedTrackSummaryRequest) -> None:
    if request.brief:
        return
    decoded_count = _phase2_track_decoded_count(
        candidate_count=request.merged_track.candidate_count,
        candidate_blocks=getattr(request.merged_track, "candidate_blocks", None),
    )
    vbs_decoded_value = _paint(str(decoded_count), "ok")
    coverage_value = _paint(
        f"{request.merged_track.present_block_count}/{BLOCKS_PER_TRACK}",
        "ok" if request.merged_track.missing_block_count == 0 else "track",
    )
    selected_crc_ok_count, selected_crc_bad_count = _phase2_track_crc_stats(
        present_block_count=request.merged_track.present_block_count,
        remaining_bad_count=request.remaining_vbs_bad,
    )
    track_parts = [
        f"{_paint(_format_track_label(request.track_nr), 'track')}: "
        f"Blocks {coverage_value} | "
        f"CRC {_paint(str(selected_crc_ok_count), 'ok' if selected_crc_bad_count == 0 else 'track')}/"
        f"{_paint(str(request.merged_track.present_block_count), 'ok' if selected_crc_bad_count == 0 else 'bad')}"
    ]
    sectors_ok_value = _paint(
        f"{request.good_sectors}/{SECTORS_PER_TRACK}",
        "ok" if not request.combined_bad_sector_nrs else "bad",
    )
    sector_summary = f"Sectors {sectors_ok_value}"
    if request.sector_issue_text is not None:
        sector_summary += f" ({_paint(request.sector_issue_text, 'bad')})"
    track_parts.append(sector_summary)
    print(" | ".join(track_parts))

    selected_blocks = getattr(request.merged_track, "selected_blocks", None)
    repair_counts_text = _format_block_repair_counts(
        () if not isinstance(selected_blocks, dict) else tuple(selected_blocks.values())
    )
    if repair_counts_text is not None:
        detail_indent = " " * len(f"{_format_track_label(request.track_nr)}: ")
        print(f"{detail_indent}VBS block repairs: {repair_counts_text}")
    known_repaired_sector_nrs = getattr(request.merged_track, "known_repaired_sector_nrs", ())
    if known_repaired_sector_nrs:
        detail_indent = " " * len(f"{_format_track_label(request.track_nr)}: ")
        print(f"{detail_indent}Sector repairs: known={len(known_repaired_sector_nrs)}")

    if not (request.verbose or request.very_verbose):
        return

    detail_parts = [f"VBS Slots: {vbs_decoded_value} decoded"]
    alternative_count = len(request.ambiguity_variants_by_track.get(request.track_nr, ()))
    if alternative_count:
        detail_parts.append(f"Alternatives: {_paint(str(alternative_count), 'track')}")
    if request.vbs_issue_text is not None:
        vbs_issue_role = "bad" if request.remaining_vbs_bad > 0 else "track"
        detail_parts.append(f"VBS issues: {_paint(request.vbs_issue_text, vbs_issue_role)}")
    if request.verify_amiga_dos and request.dos_disk_detected:
        dos_checked_ok = request.dos_track_checks_total - request.dos_track_checks_failed
        dos_not_checked = max(
            0,
            len(request.sector_payloads) - request.dos_track_checks_total - request.dos_track_used_non_checksummed,
        )
        dos_bad_text = _paint(
            str(request.dos_track_checks_failed),
            "bad" if request.dos_track_checks_failed else "ok",
        )
        track_crc_parts = [
            "AmigaDOS CRC: "
            f"{_paint(str(dos_checked_ok), 'ok' if request.dos_track_checks_failed == 0 else 'track')} correct, "
            f"{dos_bad_text} bad"
        ]
        if request.dos_track_used_non_checksummed:
            track_crc_parts.append(
                f", {_paint(str(request.dos_track_used_non_checksummed), 'track')} used without checksum"
            )
        track_crc_parts.append(f", {_paint(str(dos_not_checked), 'track' if dos_not_checked else 'ok')} not checked")
        detail_parts.append("".join(track_crc_parts))

    detail_indent = " " * len(f"{_format_track_label(request.track_nr)}: ")
    print(f"{detail_indent}" + " | ".join(detail_parts))


@dataclass(frozen=True)
class _MergedTrackVerboseDetailsRequest:
    merged_track: object
    track_nr: int
    track_has_errors: bool
    blocks_by_group_key: dict[int, tuple[DecodedBlock, ...]]
    frame_reports_by_group_key: dict[int, tuple[_FrameDecodeBlocks, ...]]
    source: FrameSource | None
    repair_budget: RepairBudget | None
    verify_amiga_dos: bool
    dos_disk_detected: bool | None
    wall_start_time: float
    show_timestamps: bool
    show_wall_time: bool
    log_errors: bool
    very_verbose: bool
    checksum_mode: str


def _report_merged_track_verbose_details(request: _MergedTrackVerboseDetailsRequest) -> None:
    if not (request.very_verbose or (request.log_errors and request.track_has_errors)):
        return
    group_key = request.merged_track.group_key
    _report_track_frame_blocks_very_verbose(
        source=request.source,
        frame_reports=request.frame_reports_by_group_key.get(group_key, ()),
        blocks=request.blocks_by_group_key.get(group_key, ()),
        sectors=request.merged_track.sectors,
        raw_track=request.merged_track.raw_track,
        options=_TrackFrameVerboseReportOptions(
            repair_report=request.merged_track.repair_report,
            repair_budget=request.repair_budget,
            verify_amiga_dos=request.verify_amiga_dos,
            dos_track_nr=request.track_nr,
            dos_disk_detected=request.dos_disk_detected,
            start_time=request.wall_start_time,
            show_timestamps=request.show_timestamps,
            show_wall_time=request.show_wall_time,
            errors_only=request.log_errors and not request.very_verbose,
            checksum_mode=request.checksum_mode,
        ),
    )


@dataclass(frozen=True)
class _MergeTrackFinalizeRequest:
    merged_tracks: Sequence[object]
    adf_track_count: int
    expected_track_count: int
    adf_sector_size: int
    adf_data: bytearray
    raw_tracks_by_track_nr: dict[int, bytes]
    dos_summary: _DosVerificationSummary
    dos_disk_detected: bool | None
    ambiguity_variants_by_track: dict[int, tuple[ChecksumTrackVariant, ...]]
    blocks_by_group_key: dict[int, tuple[DecodedBlock, ...]]
    frame_reports_by_group_key: dict[int, tuple[_FrameDecodeBlocks, ...]]
    decoded_sector_payloads_by_track: dict[int, dict[int, bytes]]
    mfm_bad_sector_nrs_by_track: dict[int, set[int]]
    verbose: bool
    brief: bool
    very_verbose: bool
    log_errors: bool
    source: FrameSource | None
    repair_budget: RepairBudget | None
    verify_amiga_dos: bool
    wall_start_time: float
    show_timestamps: bool
    show_wall_time: bool
    effective_vbs_mode: str
    show_progress: Callable[[str, int, int], None]
    clear_progress: Callable[[], None]


def _finalize_merged_tracks(request: _MergeTrackFinalizeRequest) -> _MergedTrackFinalizeStats:
    def report_invalid_track(track_nr: int) -> None:
        print(f"{_paint('Skipping merged track with invalid track number:', 'bad')} {track_nr}")

    def report_assembled_track(merged_track, assembly, dos_bad_sector_nrs: set[int]) -> None:
        track_nr = merged_track.group_key
        sector_payloads = assembly.sector_payloads
        mfm_bad_sector_nrs = assembly.mfm_bad_sector_nrs
        combined_bad_sector_nrs = assembly.combined_bad_sector_nrs
        good_sectors = assembly.good_sectors

        vbs_issue_text, remaining_vbs_bad = _format_vbs_issue_summary(
            missing_block_count=merged_track.missing_block_count,
            selected_bad_checksum=merged_track.selected_bad_checksum,
            repair_report=merged_track.repair_report,
        )
        dos_track_checks_total = 0
        dos_track_checks_failed = 0
        dos_track_used_non_checksummed = 0
        if request.verify_amiga_dos and request.dos_disk_detected:
            (
                dos_track_checks_total,
                dos_track_checks_failed,
                dos_track_used_non_checksummed,
            ) = _summarize_track_amigados_checks(
                track_nr,
                sector_payloads,
                request.dos_summary,
                dos_sector_usage=_dos_sector_usage,
            )
        sector_issue_text = _format_sector_issue_summary(
            mfm_bad_count=len(mfm_bad_sector_nrs),
            dos_bad_count=len(dos_bad_sector_nrs),
        )
        _print_merged_track_summary(
            _MergedTrackSummaryRequest(
                merged_track=merged_track,
                track_nr=track_nr,
                good_sectors=good_sectors,
                combined_bad_sector_nrs=combined_bad_sector_nrs,
                remaining_vbs_bad=remaining_vbs_bad,
                vbs_issue_text=vbs_issue_text,
                sector_issue_text=sector_issue_text,
                sector_payloads=sector_payloads,
                dos_track_checks_total=dos_track_checks_total,
                dos_track_checks_failed=dos_track_checks_failed,
                dos_track_used_non_checksummed=dos_track_used_non_checksummed,
                ambiguity_variants_by_track=request.ambiguity_variants_by_track,
                verify_amiga_dos=request.verify_amiga_dos,
                dos_disk_detected=request.dos_disk_detected,
                verbose=request.verbose,
                very_verbose=request.very_verbose,
                brief=request.brief,
            )
        )
        _report_merged_track_verbose_details(
            _MergedTrackVerboseDetailsRequest(
                merged_track=merged_track,
                track_nr=track_nr,
                track_has_errors=(
                    merged_track.missing_block_count > 0 or remaining_vbs_bad > 0 or bool(combined_bad_sector_nrs)
                ),
                blocks_by_group_key=request.blocks_by_group_key,
                frame_reports_by_group_key=request.frame_reports_by_group_key,
                source=request.source,
                repair_budget=request.repair_budget,
                verify_amiga_dos=request.verify_amiga_dos,
                dos_disk_detected=request.dos_disk_detected,
                wall_start_time=request.wall_start_time,
                show_timestamps=request.show_timestamps,
                show_wall_time=request.show_wall_time,
                log_errors=request.log_errors,
                very_verbose=request.very_verbose,
                checksum_mode=request.effective_vbs_mode,
            )
        )

    return _finalize_merged_tracks_impl(
        _MergeTrackFinalizeRequestImpl(
            merged_tracks=request.merged_tracks,
            adf_track_count=request.adf_track_count,
            expected_track_count=request.expected_track_count,
            adf_sector_size=request.adf_sector_size,
            adf_data=request.adf_data,
            raw_tracks_by_track_nr=request.raw_tracks_by_track_nr,
            dos_summary=request.dos_summary,
            decoded_sector_payloads_by_track=request.decoded_sector_payloads_by_track,
            mfm_bad_sector_nrs_by_track=request.mfm_bad_sector_nrs_by_track,
            brief=request.brief,
            show_progress=request.show_progress,
            clear_progress=request.clear_progress,
            report_invalid_track=report_invalid_track,
            report_assembled_track=report_assembled_track,
        )
    )
