from __future__ import annotations

import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ._adfw_track_oracle import format_adfw_oracle_lines, resolve_bad_tracks_with_adfw
from ._backup_index import _format_backup_index_type
from ._cli_merge_output import _MergeOutputDeps, _prepare_merge_output_state
from ._cli_merge_prelude import _MergePreludeDeps, _prepare_merge_vbs_inputs
from ._cli_merge_tracks import _collect_merged_tracks, _MergeTrackCollectionDeps
from ._decode_types import _HybridWindowReport, _MergeResult
from ._merge_disk_identification import _ADFW_LABEL_OVERRIDE_SIMILARITY_THRESHOLD
from ._phase2_merge import (
    _collect_merge_diagnostics,
    _MergeAmbiguityScanRequest,
    _MergeDiagnosticsRequest,
    _scan_ambiguity_variants,
)
from ._phase2_output import (
    _finalize_merge_result,
    _MergeFinalizeOutputRequest,
    _Phase2OutputDeps,
)
from ._phase2_summary import (
    _build_merge_summary_state,
    _MergeSummaryBuildDeps,
    _MergeSummaryBuildRequest,
    _MergeSummaryPrintRequest,
    _print_merge_summary,
)
from ._phase2_track_reporting import (
    _finalize_merged_tracks,
    _MergeTrackFinalizeRequest,
)
from .adfw_identification import AdfwIndex
from .console_colors import _paint, _progress_message
from .constants import SECTORS_PER_TRACK
from .disk_identification import TosecIndex
from .floppy_restore import REPAIR_BLOCK_ADFW, BlockSelectionMode, RepairBudget, normalize_repair_block_options
from .png_input import FrameSource
from .vbs_dump import VbsDiskDump, VbsTrackDump


@dataclass(frozen=True)
class _MergeToAdfOptions:
    output_path: Path | None
    verify_amiga_dos: bool
    repair: bool
    desperate_repair: bool
    dry_run: bool
    vbs_mode: str
    _output_root: Path | None = None
    repair_blocks: tuple[str, ...] | None = None
    block_selection: BlockSelectionMode = "vbss"
    output_format: str = "adf"
    verbose: bool = False
    very_verbose: bool = False
    log_errors: bool = False
    brief: bool = False
    source: FrameSource | None = None
    start_time: float = 0.0
    sampling_processing_time: str | None = None
    video_position_text: str | None = None
    wall_start_time: float | None = None
    show_timestamps: bool = False
    show_wall_time: bool = False
    repair_budget: RepairBudget | None = None
    identify_disk: bool = False
    id_threshold: float = _ADFW_LABEL_OVERRIDE_SIMILARITY_THRESHOLD
    _preloaded_tosec_index: TosecIndex | None = None
    _preloaded_adfw_index: AdfwIndex | None = None
    _vbs_track_dumps: tuple[VbsTrackDump, ...] | None = None
    _vbs_disk_dumps: tuple[VbsDiskDump, ...] | None = None
    _disk_label: str | None = None
    _expected_track_count: int | None = None
    _allow_output_label_override: bool = False
    _interrupted: bool = False
    _defer_hints: bool = False
    _phase1_hybrid_windows: tuple[_HybridWindowReport, ...] = ()
    previous_backup_label: str | None = None


@dataclass(frozen=True)
class _Phase2PipelineDeps:
    merge_prelude: _MergePreludeDeps
    merge_tracks: _MergeTrackCollectionDeps
    merge_output: _MergeOutputDeps
    merge_summary: _MergeSummaryBuildDeps
    final_output: _Phase2OutputDeps
    load_adfw_index: Callable[[], AdfwIndex] | None = None


def _run_adfw_track_oracle(
    merged_tracks: tuple[object, ...],
    *,
    options: _MergeToAdfOptions,
    check_dos: bool,
    load_adfw_index: Callable[[], AdfwIndex] | None,
    show_progress: Callable[[str, int, int], None],
    clear_progress: Callable[[], None],
) -> tuple[tuple[object, ...], AdfwIndex | None, dict[str, object] | None]:
    adfw_index = options._preloaded_adfw_index
    oracle_enabled = (
        options.identify_disk
        and options.repair
        and REPAIR_BLOCK_ADFW in normalize_repair_block_options(options.repair_blocks)
    )
    if not oracle_enabled:
        return merged_tracks, adfw_index, None
    if adfw_index is None and load_adfw_index is not None:
        adfw_index = load_adfw_index()
    if adfw_index is None:
        return merged_tracks, adfw_index, None
    outcome = resolve_bad_tracks_with_adfw(
        merged_tracks,
        index=adfw_index,
        check_dos=check_dos,
        on_track_done=lambda completed, total: show_progress("ADF-W track oracle", completed, total),
    )
    clear_progress()
    if not options.brief:
        for line in format_adfw_oracle_lines(outcome):
            print(f"  {_paint(line, 'track')}")
    return outcome.merged_tracks, adfw_index, outcome.payload()


def _merge_vbs_to_adf(
    input_paths: tuple[Path, ...],
    *,
    options: _MergeToAdfOptions | None = None,
    deps: _Phase2PipelineDeps,
) -> _MergeResult:
    if options is None:
        raise ValueError("_merge_vbs_to_adf requires explicit options")
    merge_options = options
    assembling_started = time.perf_counter()
    wall_start_time = merge_options.wall_start_time
    if wall_start_time is None:
        wall_start_time = merge_options.start_time
    merge_prelude = _prepare_merge_vbs_inputs(
        input_paths,
        vbs_mode=merge_options.vbs_mode,
        vbs_track_dumps=merge_options._vbs_track_dumps,
        vbs_disk_dumps=merge_options._vbs_disk_dumps,
        disk_label=merge_options._disk_label,
        include_repaired_block_entries=merge_options.very_verbose,
        deps=deps.merge_prelude,
    )
    dumps = merge_prelude.dumps
    effective_vbs_mode = merge_prelude.effective_vbs_mode
    label = merge_prelude.label
    repaired_block_entries = list(merge_prelude.repaired_block_entries)
    if not merge_options.brief:
        print(_paint(f"Assembling floppy tracks from {len(dumps)} VBS dump(s) for {label}...", "track"))

    interactive = bool(getattr(sys.stdout, "isatty", lambda: False)())
    progress_line_len = 0

    def show_progress(label: str, completed: int, total: int) -> None:
        nonlocal progress_line_len
        if not interactive or total <= 0:
            return
        message = _progress_message(label, completed, total, stream=sys.stdout)
        padded = message.ljust(progress_line_len)
        sys.stdout.write(f"\r{padded}")
        sys.stdout.flush()
        progress_line_len = max(progress_line_len, len(message))

    def clear_progress() -> None:
        nonlocal progress_line_len
        if not interactive or progress_line_len == 0:
            return
        sys.stdout.write("\r" + " " * progress_line_len + "\r")
        sys.stdout.flush()
        progress_line_len = 0

    def merge_progress(completed: int, total: int) -> None:
        show_progress("Assembling and repairing tracks", completed, total)

    def dos_repair_progress(completed: int, total: int) -> None:
        show_progress("Repairing track sectors", completed, total)

    adf_track_count = 160
    merged_tracks, dos_checks_enabled = _collect_merged_tracks(
        dumps,
        verify_amiga_dos=merge_options.verify_amiga_dos,
        repair=merge_options.repair,
        desperate_repair=merge_options.desperate_repair,
        repair_blocks=merge_options.repair_blocks,
        block_selection=merge_options.block_selection,
        repair_budget=merge_options.repair_budget,
        on_track_done=merge_progress,
        on_dos_repair_done=dos_repair_progress,
        adf_track_count=adf_track_count,
        sectors_per_track=SECTORS_PER_TRACK,
        deps=deps.merge_tracks,
    )

    clear_progress()

    merged_tracks, adfw_index, adfw_oracle_payload = _run_adfw_track_oracle(
        merged_tracks,
        options=merge_options,
        check_dos=dos_checks_enabled,
        load_adfw_index=deps.load_adfw_index,
        show_progress=show_progress,
        clear_progress=clear_progress,
    )

    adf_sector_size = 512
    merge_output = _prepare_merge_output_state(
        merged_tracks,
        output_path=merge_options.output_path,
        input_paths=input_paths,
        label=label,
        output_format=merge_options.output_format,
        vbs_track_dumps=merge_options._vbs_track_dumps,
        adf_track_count=adf_track_count,
        sectors_per_track=SECTORS_PER_TRACK,
        adf_sector_size=adf_sector_size,
        deps=deps.merge_output,
    )
    if merge_output.merge_result is not None:
        return merge_output.merge_result

    final_output_path = merge_output.final_output_path
    adf_data = merge_output.adf_data
    raw_tracks_by_track_nr = merge_output.raw_tracks_by_track_nr
    total_selected_sum_checksum = sum(track.selected_sum_checksum for track in merged_tracks)
    total_selected_crc8_checksum = sum(track.selected_crc8_checksum for track in merged_tracks)

    diagnostics = _collect_merge_diagnostics(
        _MergeDiagnosticsRequest(
            dumps=dumps,
            merged_tracks=merged_tracks,
            verify_amiga_dos=merge_options.verify_amiga_dos,
            verbose=merge_options.verbose,
            very_verbose=merge_options.very_verbose,
            log_errors=merge_options.log_errors,
            adf_track_count=adf_track_count,
        )
    )
    blocks_by_group_key = diagnostics.blocks_by_group_key
    frame_reports_by_group_key = diagnostics.frame_reports_by_group_key
    dos_summary = diagnostics.dos_summary
    dos_disk_detected = diagnostics.dos_disk_detected
    dos_checks_total = diagnostics.dos_checks_total
    dos_checks_failed = diagnostics.dos_checks_failed
    decoded_sector_payloads_by_track = diagnostics.decoded_sector_payloads_by_track
    mfm_bad_sector_nrs_by_track = diagnostics.mfm_bad_sector_nrs_by_track
    ambiguity_scan = _scan_ambiguity_variants(
        _MergeAmbiguityScanRequest(
            dumps=dumps,
            merged_tracks=merged_tracks,
            identify_disk=merge_options.identify_disk,
            verify_amiga_dos=merge_options.verify_amiga_dos,
            dos_disk_detected=dos_disk_detected,
            repair_budget=merge_options.repair_budget,
            show_progress=show_progress,
            clear_progress=clear_progress,
        )
    )
    ambiguity_variants_by_track = ambiguity_scan.ambiguity_variants_by_track
    finalized = _finalize_merged_tracks(
        _MergeTrackFinalizeRequest(
            merged_tracks=merged_tracks,
            adf_track_count=adf_track_count,
            expected_track_count=merge_options._expected_track_count or adf_track_count,
            adf_sector_size=adf_sector_size,
            adf_data=adf_data,
            raw_tracks_by_track_nr=raw_tracks_by_track_nr,
            dos_summary=dos_summary,
            dos_disk_detected=dos_disk_detected,
            ambiguity_variants_by_track=ambiguity_variants_by_track,
            blocks_by_group_key=blocks_by_group_key,
            frame_reports_by_group_key=frame_reports_by_group_key,
            decoded_sector_payloads_by_track=decoded_sector_payloads_by_track,
            mfm_bad_sector_nrs_by_track=mfm_bad_sector_nrs_by_track,
            verbose=merge_options.verbose,
            brief=merge_options.brief,
            very_verbose=merge_options.very_verbose,
            log_errors=merge_options.log_errors,
            source=merge_options.source,
            repair_budget=merge_options.repair_budget,
            verify_amiga_dos=merge_options.verify_amiga_dos,
            wall_start_time=wall_start_time,
            show_timestamps=merge_options.show_timestamps,
            show_wall_time=merge_options.show_wall_time,
            effective_vbs_mode=effective_vbs_mode,
            show_progress=show_progress,
            clear_progress=clear_progress,
        )
    )
    summary_state = _build_merge_summary_state(
        _MergeSummaryBuildRequest(
            finalized=finalized,
            adf_track_count=adf_track_count,
            decoded_sector_payloads_by_track=decoded_sector_payloads_by_track,
            label=label,
            merged_tracks=merged_tracks,
            dumps=dumps,
            total_selected_sum_checksum=total_selected_sum_checksum,
            total_selected_crc8_checksum=total_selected_crc8_checksum,
            effective_vbs_mode=effective_vbs_mode,
            sampling_processing_time=merge_options.sampling_processing_time,
            video_position_text=merge_options.video_position_text,
            checksum_alternatives_summary=ambiguity_scan.checksum_alternatives_summary,
            hybrid_windows=merge_options._phase1_hybrid_windows,
        ),
        deps=deps.merge_summary,
    )
    _print_merge_summary(
        _MergeSummaryPrintRequest(
            summary_state=summary_state,
            finalized=finalized,
            dos_summary=dos_summary,
            frame_reports_by_group_key=frame_reports_by_group_key,
            dos_disk_detected=dos_disk_detected,
            dos_checks_total=dos_checks_total,
            dos_checks_failed=dos_checks_failed,
            repaired_block_entries=repaired_block_entries,
            verify_amiga_dos=merge_options.verify_amiga_dos,
            very_verbose=merge_options.very_verbose,
            verbose=merge_options.verbose,
            adf_track_count=adf_track_count,
        )
    )
    result = _finalize_merge_result(
        _MergeFinalizeOutputRequest(
            summary_state=summary_state,
            finalized=finalized,
            ambiguity_variants_by_track=ambiguity_variants_by_track,
            frame_reports_by_group_key=frame_reports_by_group_key,
            preloaded_adfw_index=adfw_index,
            adfw_track_oracle_payload=adfw_oracle_payload,
            preloaded_tosec_index=merge_options._preloaded_tosec_index,
            identify_disk=merge_options.identify_disk,
            brief=merge_options.brief,
            verbose=merge_options.verbose,
            very_verbose=merge_options.very_verbose,
            adf_data=adf_data,
            raw_tracks_by_track_nr=raw_tracks_by_track_nr,
            merged_tracks=merged_tracks,
            total_selected_sum_checksum=total_selected_sum_checksum,
            total_selected_crc8_checksum=total_selected_crc8_checksum,
            output_format=merge_options.output_format,
            start_time=merge_options.start_time,
            output_path=merge_options.output_path,
            final_output_path=final_output_path,
            allow_output_label_override=merge_options._allow_output_label_override,
            interrupted=merge_options._interrupted,
            repair=merge_options.repair,
            desperate_repair=merge_options.desperate_repair,
            verify_amiga_dos=merge_options.verify_amiga_dos,
            defer_hints=merge_options._defer_hints,
            dry_run=merge_options.dry_run,
            id_threshold=merge_options.id_threshold,
            previous_backup_label=merge_options.previous_backup_label,
        ),
        deps=deps.final_output,
    )
    report_metadata = dict(getattr(dumps[0], "report_metadata", None) or {}) if len(dumps) == 1 else {}
    if len(dumps) == 1 and "backup_type" not in report_metadata:
        geometry = getattr(dumps[0], "video_geometry", None) or {}
        report_metadata["backup_type"] = _format_backup_index_type(None, geometry.get("header_type_code"))
    assembling_time = time.perf_counter() - assembling_started
    sampling_time = report_metadata.get("sampling_time_seconds")
    report_metadata["assembling_time_seconds"] = assembling_time
    report_metadata["restore_time_seconds"] = (
        sampling_time + assembling_time if isinstance(sampling_time, int | float) else None
    )
    result.report_metadata = report_metadata
    return result
