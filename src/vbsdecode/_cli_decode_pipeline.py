from __future__ import annotations

import re
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from . import _identification_preload as _identification_preload
from . import _output_paths as _output_paths
from . import _phase1_disk_sampling as _phase1_disk_sampling
from . import _track_decode, _vbs_merge
from . import adfw_identification as _adfw_identification
from . import disk_identification as _disk_identification
from . import file_restore as _file_restore
from . import floppy_restore as _floppy_restore
from . import vbs_dump as _vbs_dump
from ._amigados_summary import _summarize_amigados_checks
from ._auto_scan_mode import (
    _AutoScanModeDetectionContext,
    _AutoScanModePrecheckResult,
    repeated_fields_message,
)
from ._auto_scan_mode import (
    _detect_auto_scan_mode_from_sampled_data_frames as _auto_scan_mode_detect,
)
from ._backup_index import (
    _backup_index_summary_tag_parts,
    _build_backup_index_entry_bound,
    _build_backup_index_payload_bound,
    _format_backup_index_video_summary_bound,
    _write_backup_index_bound,
)
from ._cancellation import DecodeCancelled, raise_if_cancelled
from ._cli_merge_output import (
    _MergeOutputDeps,
)
from ._cli_merge_prelude import (
    _MergePreludeDeps,
)
from ._cli_merge_tracks import (
    _MergeTrackCollectionDeps,
)
from ._cli_output_helpers import (
    _capture_split_backup_output,
    _log_invocation_header,
)
from ._cli_output_helpers import (
    _display_backup_label as _display_backup_label_impl,
)
from ._cli_output_helpers import (
    _file_backup_restore_handler as _file_backup_restore_handler_impl,
)
from ._cli_output_helpers import (
    _unique_output_path_with_companion_suffixes as _unique_output_path_with_companion_suffixes_impl,
)
from ._cli_output_helpers import (
    _write_split_backup_log as _write_split_backup_log_impl,
)
from ._cli_phase1_sampling import (
    _iter_phase1_track_results,
)
from ._cli_presentation import _PROGRAM_VERSION
from ._decode_types import (
    _DiskDecodeSummary,
    _DiskPhaseTimings,  # noqa: F401
    _FrameDecodeBlocks,
    _FrameErrorSummary,
    _HybridWindowReport,  # noqa: F401
    _MergeResult,
    _RunTimings,
    _TrackDecodeResult,
)
from ._disk_identification_helpers import (
    _disk_identification_label,
    _disk_identification_output_label,
    _disk_identification_payload,
    _effective_adfw_similarity_threshold,
    _format_disk_identification_summary,
    _top_adfw_similarity_group,
)
from ._disk_identification_helpers import (
    _print_adfw_top_candidates as _print_adfw_top_candidates_impl,
)
from ._disk_identification_helpers import (
    _resolve_ambiguity_tracks_with_adfw as _resolve_ambiguity_tracks_with_adfw_impl,
)
from ._disk_summary import (
    _print_total_disk_summary as _print_total_disk_summary_impl,
)
from ._disk_summary import (
    _total_disk_summary_payload as _total_disk_summary_payload_impl,
)
from ._disk_summary_output import (
    _print_disk_summary_hints as _print_disk_summary_hints_impl,
)
from ._file_backup_dump import build_file_backup_dump, write_file_backup_dump
from ._identification_preload import (
    _AdfwIndexBuildProgressReporter,
    _TosecIndexBuildProgressReporter,
)
from ._merge_disk_identification import (
    _AdfwAmbiguityResolutionRequest,
    _build_reliable_adfw_query_data,
    _identify_merged_disk,
    _MergedDiskIdentificationRequest,
    _resolve_adfw_ambiguity,
)
from ._output_paths import (
    _VIDEO_SUFFIXES,
    _auto_merged_vbs_output_path,
    _auto_output_dir,
    _auto_output_path,
    _output_path_for_format,
    _output_path_with_label,
    _output_stem,
    _output_suffix,
    _split_start_frame,
    _split_visual_header_lead_in_seconds,
)
from ._phase1_disk_pipeline import (
    _decode_analyzed_disk as _decode_analyzed_disk_impl,
)
from ._phase1_disk_pipeline import (
    _DecodeAnalyzedDiskOptions,
    _Phase1DiskFinalizeDeps,
    _Phase1DiskPipelineDeps,
    _Phase1DiskPrepareDeps,
)
from ._phase1_disk_sampling import (
    _Phase1DiskSamplingDeps,
    _Phase1TrackReportDeps,
)
from ._phase2_output import (
    _Phase2OutputAmbiguityRequest,
    _Phase2OutputDeps,
    _Phase2OutputIdentificationRequest,
)
from ._phase2_pipeline import (
    _merge_vbs_to_adf as _merge_vbs_to_adf_impl,
)
from ._phase2_pipeline import (
    _MergeToAdfOptions,
    _Phase2PipelineDeps,
)
from ._phase2_summary import (
    _MergeSummaryBuildDeps,
)
from ._sequence_pipeline import (
    _analyze_sequence_for_pipeline as _analyze_sequence_for_pipeline_impl,
)
from ._sequence_pipeline import (
    _DecodePipelineFinishRequest,
    _DiskDecodeSequenceRequest,
    _FileBackupSequenceRequest,
    _RunDecodeBranchDeps,
    _RunDecodeBranchRequest,
    _RunDecodePipelineDeps,
    _RunDecodePipelineOptions,
    _SequenceAnalysisDeps,
    _SequenceAnalysisRequest,
)
from ._sequence_pipeline import (
    _dispatch_decode_pipeline_branch as _dispatch_decode_pipeline_branch_impl,
)
from ._sequence_pipeline import _run_decode_pipeline as _run_decode_pipeline_impl
from ._sequence_reporters import ConsoleSequenceReporter, _BriefRecoveryProgressReporter  # noqa: F401
from ._summary_formatting import (
    _disk_recovery_status_text,
    _disk_summary_has_errors,
    _format_track_label,
    _percent,
)
from ._track_decode import (
    _decode_phase1_track as _decode_phase1_track_impl,
)
from ._track_decode import (
    _is_non_data_sync_marker as _is_non_data_sync_marker_impl,
)
from ._track_decode import (
    _maybe_repair_unexpected_header_block as _maybe_repair_unexpected_header_block_impl,
)
from ._track_decode import (
    _phase1_track_stride,
)
from ._track_decode import (
    _repair_track_frame_blocks as _repair_track_frame_blocks_impl,
)
from ._track_reporting import (
    _augment_blocks_with_out_of_range_repair_candidates,
    _checksum_match_kind,
    _expected_block_number_for_frame_slot,
    _frame_prefix,
    _infer_track_block_layout,
)
from ._track_reporting import (
    _expected_track_slot_block_number as _report_expected_track_slot_block_number,
)
from ._video_system import (
    _detect_video_system_from_video_info,
    _format_opened_video_info,
)
from .adfw_identification import (
    AdfwIndex,
    AdfwMatch,
    build_adf_identification_metadata,
)
from .amigados_verify import normalize_disk_label
from .block_decode import (
    DecodedBlock,
    preferred_repair_checksum,
    repair_block_header,
    set_active_checksum_mode,
)
from .console_colors import _fmt_time_taken, _paint
from .constants import BLOCKS_PER_TRACK
from .file_restore import FileBackupResumeSignal
from .floppy_restore import (
    REPAIR_BLOCK_CHOICES,
    ChecksumTrackVariant,
)
from .frame_classifier import FrameKind, classify_grid_sample, make_classifier_grid, sample_binary_frame
from .header_decode import BACKUP_TYPE_NAMES
from .png_input import (
    FrameSource,
    InterlacedVideoFileSource,
    detect_progressive_raw_frame,
    refine_bbox_top_to_first_white_row,
)
from .sequence_analysis import _analysis_bbox_from_content_bbox, _content_bbox_from_gray
from .sequence_classifier import _SequenceScanStartOptions, scan_sequence_start
from .sync_scan import detect_fast_sync_from_array, detect_fast_sync_from_mask
from .vbs_dump import (
    VbsFrameSlotError,
)

_ADFW_BASE_SIMILARITY_THRESHOLD = 0.8
_ADFW_TOP_CANDIDATE_LIMIT = 10
_ADFW_AMBIGUITY_TOP_MATCH_LIMIT = 10
_UNKNOWN_BACKUP_TYPE_CODE = 0
_AMIGADOS_FLOPPY_TYPE_CODE = 2

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*m")


def analyze_sequence(
    source: FrameSource,
    *,
    start: int | None = None,
    stop: int | None = None,
    logger=None,
    analysis_bbox_override: tuple[int, int, int, int] | None = None,
    detect_vbs3_marker: bool = False,
    allow_start_without_sync: bool = True,
    allow_weak_data_only_without_sync: bool = True,
):
    return scan_sequence_start(
        source,
        options=_SequenceScanStartOptions(
            start=start,
            stop=stop,
            logger=logger,
            analysis_bbox_override=analysis_bbox_override,
            detect_vbs3_marker=detect_vbs3_marker,
            allow_start_without_sync=allow_start_without_sync,
            allow_weak_data_only_without_sync=allow_weak_data_only_without_sync,
        ),
    )


def _unique_output_path_with_companion_suffixes(output_path: Path, companion_suffixes: Sequence[str] = ()) -> Path:
    return _unique_output_path_with_companion_suffixes_impl(
        output_path,
        companion_suffixes,
        output_stem=_output_stem,
        output_suffix=_output_suffix,
    )


def _write_split_backup_log(log_path: Path, log_text: str) -> None:
    _write_split_backup_log_impl(log_path, log_text, log_invocation_header=_log_invocation_header)


def _plain_frame_prefix(source: FrameSource, frame_nr: int, *, show_timestamps: bool) -> str:
    return _ANSI_ESCAPE_RE.sub(
        "",
        _frame_prefix(
            source,
            frame_nr,
            show_timestamps=show_timestamps,
            wall_elapsed=0.0,
            show_wall_time=False,
        ),
    )


def _format_video_position_text(
    source: FrameSource,
    first_frame: int,
    last_frame: int,
    *,
    show_timestamps: bool,
) -> str | None:
    first_prefix = _plain_frame_prefix(source, first_frame, show_timestamps=show_timestamps)
    last_prefix = _plain_frame_prefix(source, last_frame, show_timestamps=show_timestamps)
    if not first_prefix or not last_prefix:
        return None
    return f"{first_prefix} - {last_prefix}"


def _format_split_backup_header_log_text(source: FrameSource, result, *, show_timestamps: bool) -> str:
    header = getattr(result, "header", None)
    parsed = getattr(header, "parsed", None)
    frame_nr = getattr(header, "header_frame", None)
    prefix = _plain_frame_prefix(source, frame_nr, show_timestamps=show_timestamps) if isinstance(frame_nr, int) else ""
    type_name = str(getattr(parsed, "type_name", "Unknown") or "Unknown")
    label = normalize_disk_label(getattr(parsed, "name", None))
    prefix_text = f"{prefix} " if prefix else ""
    lines = []
    if getattr(source, "repeated_field_parity", None) in (0, 1):
        detection_frame = getattr(source, "repeated_field_detection_frame", None)
        detection_prefix = (
            _plain_frame_prefix(source, detection_frame, show_timestamps=True)
            if isinstance(detection_frame, int) and not isinstance(detection_frame, bool)
            else ""
        )
        lines.append(f"{detection_prefix} {repeated_fields_message}".lstrip())
    lines.append(f"{prefix_text}Backup header found ({type_name}): {label}")
    date_text = getattr(parsed, "date_text", None)
    type_code = getattr(parsed, "type_code", None)
    if type_code not in (2, 3) and date_text:
        lines.append(f"\tBackup date: {date_text}")
    return "\n".join(lines) + "\n"


def _file_backup_restore_handler(type_code: int):
    return _file_backup_restore_handler_impl(
        type_code,
        restore_standard_filesystem_backup=_file_restore.restore_standard_filesystem_backup,
        restore_fast_filesystem_backup=_file_restore.restore_fast_filesystem_backup,
        restore_fast_compressed_filesystem_backup=_file_restore.restore_fast_compressed_filesystem_backup,
    )


_FILE_BACKUP_IGNORED_CLI_OPTIONS = frozenset(
    (
        "--use-python-mfm",
        "--verify-amiga-dos",
        "--id",
        "--block-selection",
        "--no-repair",
        "--repair-blocks",
        "--scan-track-neighbors",
        "--skip-redundant-repeats",
        "--slot-phase-jitter",
        "--y0-jitter",
        "--col-jitter",
        "--repair-max-candidates-per-block",
        "--repair-max-combinations",
        "--repair-max-passes",
        "--dos-crc-repair-max-passes",
        "--output-format",
    )
)


def _warn_ignored_file_backup_options(
    result,
    supplied_cli_options: tuple[str, ...],
    warning_state: set[str],
) -> None:
    warning_key = f"file-backup-{result.header.parsed.type_code}"
    if warning_key in warning_state:
        return
    warning_state.add(warning_key)
    supported_options = (
        {
            "--no-repair",
            "--repair-blocks",
            "--repair-max-candidates-per-block",
            "--repair-max-combinations",
            "--slot-phase-jitter",
            "--y0-jitter",
            "--col-jitter",
        }
        if result.header.parsed.type_code == 1
        else set()
    )
    ignored_options = tuple(
        option
        for option in supplied_cli_options
        if option in _FILE_BACKUP_IGNORED_CLI_OPTIONS and option not in supported_options
    )
    if not ignored_options:
        return
    type_name = getattr(result.header.parsed, "type_name", "FileSystem backup")
    print(
        _paint(
            f"Warning: {type_name} ignores floppy-only options: {', '.join(ignored_options)}",
            "track",
            stream=sys.stderr,
        ),
        file=sys.stderr,
    )


def _display_backup_label(label: str | None, *, interrupted: bool = False) -> str:
    return _display_backup_label_impl(label, interrupted=interrupted, normalize_disk_label=normalize_disk_label)


def _print_adfw_top_candidates(matches, *, limit: int = 100) -> None:
    _print_adfw_top_candidates_impl(matches, limit=limit, paint=_paint)


def _resolve_ambiguity_tracks_with_adfw(
    *,
    adf_data: bytearray,
    raw_tracks_by_track_nr: dict[int, bytes],
    ambiguity_variants_by_track: dict[int, tuple[ChecksumTrackVariant, ...]],
    adfw_top_matches: Sequence[AdfwMatch],
    adfw_index: AdfwIndex | None = None,
) -> tuple[dict[int, tuple[ChecksumTrackVariant, ...]], tuple[str, ...]]:
    return _resolve_ambiguity_tracks_with_adfw_impl(
        adf_data=adf_data,
        raw_tracks_by_track_nr=raw_tracks_by_track_nr,
        ambiguity_variants_by_track=ambiguity_variants_by_track,
        adfw_top_matches=adfw_top_matches,
        adfw_index=adfw_index,
        compute_track_signatures=_adfw_identification.compute_adfw_track_signatures,
        load_adfw_index=_adfw_identification.load_or_build_adfw_index,
    )


def _is_non_data_sync_marker(block: DecodedBlock) -> bool:
    return _is_non_data_sync_marker_impl(block)


def _maybe_repair_unexpected_header_block(
    report: _FrameDecodeBlocks,
    report_index: int,
    slot_index: int,
    block: DecodedBlock,
    *,
    repair_blocks: tuple[str, ...] = REPAIR_BLOCK_CHOICES,
) -> DecodedBlock | None:
    return _maybe_repair_unexpected_header_block_impl(
        report,
        report_index,
        slot_index,
        block,
        expected_block_number_for_frame_slot=_expected_block_number_for_frame_slot,
        is_non_data_sync_marker=_is_non_data_sync_marker,
        repair_block_header=repair_block_header,
        preferred_repair_checksum=preferred_repair_checksum,
        repair_blocks=repair_blocks,
    )


def _repair_track_frame_blocks(
    decoded_blocks: tuple[DecodedBlock, ...],
    frame_reports: tuple[_FrameDecodeBlocks, ...],
    *,
    repair_blocks: tuple[str, ...] = REPAIR_BLOCK_CHOICES,
) -> tuple[tuple[DecodedBlock, ...], tuple[_FrameDecodeBlocks, ...], tuple[_FrameErrorSummary, ...]]:
    return _repair_track_frame_blocks_impl(
        decoded_blocks,
        frame_reports,
        maybe_repair_unexpected_header_block=lambda report, report_index, slot_index, block: (
            _maybe_repair_unexpected_header_block(
                report,
                report_index,
                slot_index,
                block,
                repair_blocks=repair_blocks,
            )
        ),
    )


def _canonicalize_vbs_slot_errors(
    report: _FrameDecodeBlocks,
    report_index: int,
    track_block_layout: dict[int, tuple[int, int]] | None = None,
) -> tuple[VbsFrameSlotError, ...]:
    slot_errors = report.slot_errors
    categories_by_slot: dict[int, set[str]] = {}
    for err in slot_errors:
        categories_by_slot.setdefault(err.slot_index, set()).add(err.category)

    result: list[VbsFrameSlotError] = []
    for err in slot_errors:
        if err.category == "Bad checksum" and "Out of range" in categories_by_slot.get(err.slot_index, set()):
            continue

        block_number = err.block_number
        if err.category == "Out of range":
            # Reconstruct the expected block number from the track's learned layout
            # (variant- and phase-agnostic), falling back to this frame's own clean
            # blocks. Works for every VBS 1.x layout without a version branch.
            inferred_block_number = _expected_block_number_for_frame_slot(
                report,
                err.slot_index,
                report_index,
                track_block_layout,
            )
            if inferred_block_number is not None:
                block_number = inferred_block_number
        result.append(VbsFrameSlotError(err.category, err.slot_index, block_number))
    return tuple(result)


def _expected_track_slot_block_number(
    report_index: int,
    slot_index: int,
    layout: dict[int, tuple[int, int]] | None = None,
) -> int | None:
    return _report_expected_track_slot_block_number(report_index, slot_index, layout)


_TRAILING_NON_DATA_SLOT_CATEGORIES = frozenset(("Empty", "Tracksync", "Non-data"))


def _frame_report_carries_data(frame_report: _FrameDecodeBlocks) -> bool:
    for block in frame_report.blocks:
        block_number = block.normalized_block_number
        if block.normalized_header_is_expected and 0 <= block_number < BLOCKS_PER_TRACK:
            return True
    return any(err.category not in _TRAILING_NON_DATA_SLOT_CATEGORIES for err in frame_report.slot_errors)


def _trim_trailing_non_data_frame_reports(
    frame_reports: tuple[_FrameDecodeBlocks, ...],
) -> tuple[_FrameDecodeBlocks, ...]:
    for index in range(len(frame_reports) - 1, -1, -1):
        if _frame_report_carries_data(frame_reports[index]):
            return frame_reports[: index + 1]
    return ()


def _detect_vbs_version(
    sum_count: int,
    crc8_count: int,
    forced_mode: str,
    *,
    top_white_marker_detected: bool = False,
) -> str:
    if top_white_marker_detected:
        return "3.0+"
    if forced_mode == "sum":
        return "2.0"
    if forced_mode == "crc8":
        return "1.0"
    if sum_count > crc8_count:
        return "2.0"
    if crc8_count > sum_count:
        return "1.0"
    return "unknown"


def _preferred_auto_checksum_mode_for_version(detected_vbs_version: str | None) -> str | None:
    if not detected_vbs_version:
        return None
    if detected_vbs_version.startswith(("2", "3")):
        return "sum"
    if detected_vbs_version.startswith("1"):
        return "crc8"
    return None


def _count_candidate_checksum_matches(blocks: tuple[DecodedBlock, ...]) -> tuple[int, int]:
    sum_count = 0
    crc8_count = 0
    for block in blocks:
        block_number = block.normalized_block_number
        if not block.normalized_header_is_expected or not (0 <= block_number < BLOCKS_PER_TRACK):
            continue
        if block.checksum_match_kind(normalized=True, mode="sum") == "sum":
            sum_count += 1
        if block.checksum_match_kind(normalized=True, mode="crc8") == "crc8":
            crc8_count += 1
    return sum_count, crc8_count


def _resolve_auto_checksum_mode_for_blocks(
    blocks: tuple[DecodedBlock, ...],
    *,
    top_white_marker_detected: bool = False,
    detected_vbs_version: str | None = None,
) -> str:
    sum_count, crc8_count = _count_candidate_checksum_matches(blocks)
    if sum_count > crc8_count:
        return "sum"
    if crc8_count > sum_count:
        return "crc8"
    if top_white_marker_detected:
        return "sum"
    return _preferred_auto_checksum_mode_for_version(detected_vbs_version) or "crc8"


def _sync_kind_from_gray(source: FrameSource, gray: np.ndarray) -> str | None:
    detection = (
        detect_fast_sync_from_mask(gray > 0)
        if bool(getattr(source, "supports_time_range", False))
        else detect_fast_sync_from_array(gray)
    )
    return None if detection is None else getattr(detection, "kind", None)


def _find_error_sync_frame_in_window(
    source: FrameSource,
    start_frame: int,
    frame_count: int,
    cache: dict[int, str | None],
) -> int | None:
    for frame_number in range(start_frame, start_frame + frame_count):
        sync_kind = cache.get(frame_number)
        if sync_kind is None and frame_number not in cache:
            try:
                sync_kind = _sync_kind_from_gray(source, source.load_gray(frame_number))
            except (ValueError, OSError):
                sync_kind = None
            cache[frame_number] = sync_kind
        if sync_kind == "error":
            return frame_number
    return None


def _sync_kind_for_frame(
    source: FrameSource,
    frame_number: int,
    cache: dict[int, str | None],
) -> str | None:
    sync_kind = cache.get(frame_number)
    if sync_kind is None and frame_number not in cache:
        try:
            sync_kind = _sync_kind_from_gray(source, source.load_gray(frame_number))
        except (NotImplementedError, ValueError, OSError):
            sync_kind = None
        cache[frame_number] = sync_kind
    return sync_kind


def _resolve_next_phase1_track_start(
    source: FrameSource,
    previous_result: _TrackDecodeResult,
    *,
    fallback_start: int,
    sync_kind_cache: dict[int, str | None],
) -> int | None:
    has_frame = getattr(source, "has_frame", None)
    if not callable(has_frame):
        return fallback_start

    frame_number = fallback_start
    while True:
        try:
            if not has_frame(frame_number):
                return None
        except NotImplementedError:
            return fallback_start

        sync_kind = _sync_kind_for_frame(source, frame_number, sync_kind_cache)
        if sync_kind in {"track", "firstblock", "backup"}:
            frame_number += 1
            continue
        return frame_number


def _skip_error_sync_run(source: FrameSource, start_frame: int) -> int | None:
    has_frame = getattr(source, "has_frame", None)
    if not callable(has_frame):
        return start_frame

    frame_number = start_frame
    candidate_start: int | None = None
    stable_non_error_frames = 0
    while True:
        try:
            if not has_frame(frame_number):
                break
        except NotImplementedError:
            return start_frame
        try:
            sync_kind = _sync_kind_from_gray(source, source.load_gray(frame_number))
        except (ValueError, OSError):
            break
        if sync_kind == "error":
            candidate_start = None
            stable_non_error_frames = 0
            frame_number += 1
            continue
        if candidate_start is None:
            candidate_start = frame_number
        stable_non_error_frames += 1
        if stable_non_error_frames >= 3:
            return candidate_start
        frame_number += 1
    return candidate_start


def _count_raw_bad_selected_blocks(blocks: tuple[DecodedBlock, ...], selected: tuple[DecodedBlock, ...]) -> int:
    selected_block_numbers = {
        block.normalized_block_number for block in selected if 0 <= block.normalized_block_number < BLOCKS_PER_TRACK
    }
    if not selected_block_numbers:
        return 0
    return len(
        {
            block.normalized_block_number
            for block in blocks
            if (
                not block.normalized_checksum_matches
                and 0 <= block.normalized_block_number < BLOCKS_PER_TRACK
                and block.normalized_block_number in selected_block_numbers
            )
        }
    )


def _sampling_processing_time_text(start_time: float | None) -> str | None:
    if start_time is None:
        return None
    return _fmt_time_taken(time.perf_counter() - start_time)


def _maybe_print_decode_summary_hints(
    summary: _DiskDecodeSummary,
    *,
    emit_hints: bool,
    verbose: bool,
    very_verbose: bool,
) -> None:
    if emit_hints and (verbose or very_verbose):
        _print_disk_summary_hints_impl(
            (summary,),
            paint=_paint,
            disk_summary_has_errors=_disk_summary_has_errors,
        )


def _handle_file_backup_sequence(*, request: _FileBackupSequenceRequest) -> tuple[int | None, bool, int | None]:
    source = request.source
    result = request.result
    input_path = request.input_path
    disk_index = request.disk_index
    output_root = request.output_root
    file_backup_restore = request.file_backup_restore
    verbose = request.verbose
    log_errors = request.log_errors
    start_time = request.start_time
    show_timestamps = request.show_timestamps
    show_wall_time = request.show_wall_time
    dry_run = request.dry_run
    split = request.split
    run_timings = request.run_timings
    decoded_summaries = request.decoded_summaries
    backup_index_entries = request.backup_index_entries
    split_log_prelude = (
        _format_split_backup_header_log_text(source, result, show_timestamps=show_timestamps)
        if request.split_log
        else ""
    )
    output_path = _auto_output_dir(
        input_path,
        disk_index,
        normalize_disk_label(result.header.parsed.name),
        output_root,
    )
    restore_started = time.perf_counter()
    try:
        with _capture_split_backup_output(request.split_log) as split_log_buffer:
            restore_options = {}
            if result.header.parsed.type_code == 1:
                restore_options["options"] = _file_restore.StandardRestoreOptions(
                    repair_options=request.repair_options,
                    jitter_options=request.jitter_options,
                )
                if request.ignored_repair_methods:
                    print(
                        _paint(
                            "Warning: FileSystem Standard ignores repair methods: "
                            + ", ".join(request.ignored_repair_methods),
                            "track",
                            stream=sys.stderr,
                        ),
                        file=sys.stderr,
                    )
            summary = file_backup_restore(
                source=source,
                result=result,
                output_path=output_path,
                verbose=verbose,
                log_errors=log_errors,
                start_time=start_time,
                show_timestamps=show_timestamps,
                show_wall_time=show_wall_time,
                dry_run=dry_run,
                **restore_options,
            )
            dump_path = _save_file_backup_dump(request, summary)
    except DecodeCancelled as exc:
        print(_paint(exc.message, "track"))
        return None, False, 0
    except FileBackupResumeSignal as exc:
        message = f"Could not decode file backup {exc.label}: {exc.reason}"
        print(_paint(message, "bad"))
        failed_path = output_path.with_name(f"{output_path.name} [interrupted]")
        if not dry_run:
            failed_path.mkdir(parents=True, exist_ok=True)
            (failed_path / "decode-error.txt").write_text(f"{message}\n", encoding="utf-8")
        if split_log_buffer is not None:
            split_log_buffer.write(f"{message}\n")
        log_result = _maybe_write_backup_log(
            failed_path.parent / "vbss" / f"{failed_path.name}.vbss",
            split_log_buffer=split_log_buffer,
            split_log_prelude=split_log_prelude,
            dry_run=dry_run,
        )
        if log_result is not None:
            return None, True, log_result
        header_frame = getattr(result.header, "header_frame", None)
        start_frame = header_frame if isinstance(header_frame, int) else result.first_data_frame
        entry = _build_backup_index_entry_bound(
            source,
            label=normalize_disk_label(exc.label),
            backup_type=getattr(result.header.parsed, "type_name", None),
            backup_type_code=getattr(result.header.parsed, "type_code", None),
            interrupted=True,
            lead_in_seconds=_split_visual_header_lead_in_seconds(result),
            start_frame=start_frame,
            end_frame=max(start_frame, exc.last_frame),
            index_metadata={
                "decoded": False,
                "output_path": failed_path.name,
                "restore_time_seconds": time.perf_counter() - restore_started,
            },
            display_backup_label=_display_backup_label,
        )
        entry["quality_score_bp"] = None
        entry["error"] = exc.reason
        backup_index_entries.append(entry)
        return exc.resume_frame, True, None

    run_timings.file_restore += max(0.0, summary.total_time - summary.write_output_time)
    run_timings.output_write += summary.write_output_time
    run_timings.file_restores += 1
    decoded_summaries.append(summary)
    finish_rc = _maybe_write_backup_log(
        dump_path,
        split_log_buffer=split_log_buffer,
        split_log_prelude=split_log_prelude,
        dry_run=dry_run,
    )
    if finish_rc is not None:
        return None, True, finish_rc
    summary_label = normalize_disk_label(getattr(summary, "label", result.header.parsed.name))
    backup_index_entries.append(
        _build_backup_index_entry_bound(
            source,
            label=summary_label,
            backup_type=getattr(result.header.parsed, "type_name", None),
            backup_type_code=getattr(result.header.parsed, "type_code", None),
            interrupted=bool(getattr(summary, "interrupted", False)),
            lead_in_seconds=_split_visual_header_lead_in_seconds(result),
            start_frame=_split_start_frame(result, summary),
            end_frame=summary.last_frame,
            index_metadata={
                "decoded": True,
                "restore_time_seconds": getattr(summary, "total_time", None),
                "quality_score_bp": int(getattr(summary, "quality_score_bp", 10_000)),
                "recovery_score_bp": getattr(summary, "recovery_score_bp", None),
                "total_vbs_blocks_detected": int(getattr(summary, "total_vbs_blocks_detected", 0) or 0),
                "total_vbs_blocks_missed": int(getattr(summary, "total_vbs_blocks_missed", 0) or 0),
                "sum_checksum_matches": int(getattr(summary, "sum_checksum_matches", 0) or 0),
                "crc8_checksum_matches": int(getattr(summary, "crc8_checksum_matches", 0) or 0),
                "detected_vbs_version": str(getattr(summary, "detected_vbs_version", "unknown") or "unknown"),
                "file_backup": _file_backup_index_counts(
                    summary, backup_type_code=getattr(result.header.parsed, "type_code", None)
                ),
            },
            display_backup_label=_display_backup_label,
        )
    )
    finish_rc = _maybe_split_output_video(
        source=source,
        input_path=input_path,
        result=result,
        summary=summary,
        disk_index=disk_index,
        disk_label=summary_label,
        output_root=output_root,
        split=split,
        dry_run=dry_run,
    )
    if finish_rc is not None:
        return None, True, finish_rc

    next_start = _next_start_for_file_backup_summary(summary)
    if getattr(summary, "cancelled_by_user", False):
        return next_start, True, 0
    return next_start, True, None


def _file_backup_index_counts(summary, *, backup_type_code: int | None = None) -> dict[str, int | None] | None:
    counts = {
        "directories": getattr(summary, "directory_count", None),
        "recovered_directories": getattr(summary, "recovered_directory_count", None),
        "files": getattr(summary, "file_count", None),
        "recovered_files": getattr(summary, "recovered_file_count", None),
    }
    if not all(isinstance(value, int) for value in counts.values()):
        return None
    counts["uncorrected_errors"] = getattr(summary, "uncorrected_errors", 0)
    counts["damaged_files"] = len(getattr(summary, "damaged_files", ()))
    if backup_type_code in (5, 6):
        counts["rs_corrections"] = getattr(summary, "error_count", None)
        if getattr(summary, "interrupted", False):
            counts["uncorrected_errors"] = None
    elif backup_type_code == 1:
        chunks = getattr(summary, "dump_chunks", None)
        frames = getattr(summary, "dump_frames", None)
        counts["repaired_blocks"] = sum(len(chunk.repairs) for chunk in chunks) if chunks is not None else None
        if frames is not None:
            for method in ("sync", "number"):
                counts[f"repaired_header_{method}"] = sum(
                    method in repair.methods for frame in frames for repair in frame.header_repairs
                )
    return counts


def _save_file_backup_dump(request: _FileBackupSequenceRequest, summary) -> Path:
    """Dump next to the restored directory; ``summary.output_path`` carries the ``[interrupted]`` tag."""
    dump = build_file_backup_dump(
        result=request.result,
        summary=summary,
        input_path=request.input_path,
        invocation_options=request.invocation_options,
    )
    dump_path = write_file_backup_dump(dump, summary.output_path, dry_run=request.dry_run)
    if request.dry_run:
        print(f"  Dry run: would save VBS dump to {_paint(str(dump_path), 'track')}")
    else:
        print(f"  Saved VBS dump: {_paint(str(dump_path), 'track')}")
    return dump_path


def _maybe_write_backup_log(
    dump_path: Path,
    *,
    split_log_buffer,
    split_log_prelude: str,
    dry_run: bool,
) -> int | None:
    """Write the captured per-backup output to ``logs/<dump stem>.log`` next to the ``vbss`` directory."""
    if split_log_buffer is None:
        return None
    split_log_path = dump_path.parent.parent / "logs" / f"{dump_path.stem}.log"
    if dry_run:
        print(f"  Dry run: would save backup log to {_paint(str(split_log_path), 'track')}")
        return None
    try:
        _write_split_backup_log(split_log_path, f"{split_log_prelude}{split_log_buffer.getvalue()}")
    except OSError as exc:
        print(_paint(f"Error: {exc}", "bad", stream=sys.stderr), file=sys.stderr)
        return 1
    print(f"  Saved backup log: {_paint(str(split_log_path), 'track')}")
    return None


def _maybe_split_output_video(
    *,
    source: FrameSource,
    input_path: Path,
    result,
    summary,
    disk_index: int,
    disk_label: str,
    output_root: Path | None,
    split: bool,
    dry_run: bool,
) -> int | None:
    if not split:
        return None
    if dry_run:
        print(f"  {_paint('Dry run:', 'track')} skipping split video export")
        return None
    try:
        split_path = _output_paths._split_video_for_disk(
            source,
            input_path,
            disk_index=disk_index,
            disk_label=disk_label,
            first_frame=_split_start_frame(result, summary),
            last_frame=summary.last_frame,
            lead_in_seconds=_split_visual_header_lead_in_seconds(result),
            output_root=output_root,
        )
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(_paint(f"Error: {exc}", "bad", stream=sys.stderr), file=sys.stderr)
        return 1
    print(f"  Saved split video to {_paint(str(split_path), 'track')}")
    return None


def _next_start_for_file_backup_summary(summary) -> int | None:
    if getattr(summary, "interrupted", False):
        next_start = getattr(summary, "resume_frame", None)
        if next_start is None:
            next_start = getattr(summary, "interrupted_frame", None)
            if next_start is None:
                next_start = summary.last_frame
            next_start += 1
        return next_start
    return getattr(summary, "resume_frame", None)


def _previous_disk_backup_label(decoded_summaries: list[object]) -> str | None:
    for summary in reversed(decoded_summaries):
        if isinstance(summary, _DiskDecodeSummary):
            return normalize_disk_label(summary.label)
    return None


def _handle_disk_decode_sequence(*, request: _DiskDecodeSequenceRequest) -> tuple[int | None, bool, int | None]:
    source = request.source
    result = request.result
    input_path = request.input_path
    disk_index = request.disk_index
    output_root = request.output_root
    tracks = request.tracks
    verbose = request.verbose
    very_verbose = request.very_verbose
    verify_amiga_dos = request.verify_amiga_dos
    vbs_mode = request.vbs_mode
    block_selection = request.block_selection
    repair = request.repair
    desperate_repair = request.desperate_repair
    repair_blocks = request.repair_blocks
    row_jitter = request.row_jitter
    y0_jitter = request.y0_jitter
    col_jitter = request.col_jitter
    log_errors = request.log_errors
    dry_run = request.dry_run
    brief = request.brief
    invocation_options = request.invocation_options
    output_format = request.output_format
    window_scan = request.window_scan
    skip_redundant_repeats = request.skip_redundant_repeats
    repair_budget = request.repair_budget
    split_log = request.split_log
    split = request.split
    identify_disk = request.identify_disk
    id_threshold = request.id_threshold
    preloaded_tosec_index = request.preloaded_tosec_index
    preloaded_adfw_index = request.preloaded_adfw_index
    start_time = request.start_time
    show_timestamps = request.show_timestamps
    show_wall_time = request.show_wall_time
    run_timings = request.run_timings
    decoded_summaries = request.decoded_summaries
    backup_index_entries = request.backup_index_entries
    split_log_prelude = (
        _format_split_backup_header_log_text(source, result, show_timestamps=show_timestamps) if split_log else ""
    )
    if result.data_decode is None:
        if getattr(result, "interrupted", False) and getattr(result, "interrupted_frame", None) is not None:
            backup_label = normalize_disk_label(result.header.parsed.name)
            if not dry_run:
                output_path = _auto_output_path(input_path, disk_index, backup_label, output_root)
                output_path = _output_paths._unique_output_path(
                    output_path.with_name(f"{output_path.stem} [interrupted].txt")
                )
                try:
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    output_path.write_text(
                        f"Backup {backup_label} has been interrupted before any data was stored on tape",
                        encoding="utf-8",
                    )
                except OSError as exc:
                    print(_paint(f"Error: {exc}", "bad", stream=sys.stderr), file=sys.stderr)
                    return None, False, 1
            print(
                _paint(
                    f"Skipping interrupted backup {backup_label}: no data frames detected before ERRORSYNC",
                    "bad",
                )
            )
            return _skip_error_sync_run(source, result.interrupted_frame + 1), True, None
        print(
            _paint(
                f"Error: could not determine data decode alignment for {source.video_dir}",
                "bad",
                stream=sys.stderr,
            ),
            file=sys.stderr,
        )
        return None, False, 1

    output_path = _auto_output_path(
        input_path,
        disk_index,
        normalize_disk_label(result.header.parsed.name),
        output_root,
    )
    backup_start_time = time.perf_counter()
    try:
        with _capture_split_backup_output(split_log) as split_log_buffer:
            summary = _decode_analyzed_disk(
                source=source,
                result=result,
                output_path=output_path,
                options=_DecodeAnalyzedDiskOptions(
                    tracks=tracks,
                    verbose=verbose,
                    very_verbose=very_verbose,
                    verify_amiga_dos=verify_amiga_dos,
                    vbs_mode=vbs_mode,
                    block_selection=block_selection,
                    scan_start=request.scan_start,
                    scan_stop=request.scan_stop,
                    repair=repair,
                    desperate_repair=desperate_repair,
                    repair_blocks=repair_blocks,
                    row_jitter=row_jitter,
                    y0_jitter=y0_jitter,
                    col_jitter=col_jitter,
                    log_errors=log_errors,
                    start_time=backup_start_time,
                    wall_start_time=start_time,
                    show_timestamps=show_timestamps,
                    show_wall_time=show_wall_time,
                    dry_run=dry_run,
                    output_format=output_format,
                    brief=brief,
                    input_path=input_path,
                    invocation_options=invocation_options,
                    window_scan=window_scan,
                    skip_redundant_repeats=skip_redundant_repeats,
                    repair_budget=repair_budget,
                    split_log=split_log,
                    identify_disk=identify_disk,
                    id_threshold=id_threshold,
                    _preloaded_tosec_index=preloaded_tosec_index,
                    _preloaded_adfw_index=preloaded_adfw_index,
                    _allow_output_label_override=True,
                    previous_backup_label=_previous_disk_backup_label(decoded_summaries),
                    _emit_hints=False,
                ),
            )
    except DecodeCancelled as exc:
        print(_paint(exc.message, "track"))
        return None, False, 0

    finish_rc = _maybe_write_split_backup_log(
        summary=summary,
        split_log=split_log,
        split_log_buffer=split_log_buffer,
        split_log_prelude=split_log_prelude,
        dry_run=dry_run,
    )
    if finish_rc is not None:
        return None, True, finish_rc

    _record_disk_decode_summary(
        source=source,
        result=result,
        summary=summary,
        run_timings=run_timings,
        decoded_summaries=decoded_summaries,
        backup_index_entries=backup_index_entries,
    )
    summary_label = normalize_disk_label(getattr(summary, "label", result.header.parsed.name))
    finish_rc = _maybe_split_output_video(
        source=source,
        input_path=input_path,
        result=result,
        summary=summary,
        disk_index=disk_index,
        disk_label=summary_label,
        output_root=output_root,
        split=split,
        dry_run=dry_run,
    )
    if finish_rc is not None:
        return None, True, finish_rc

    next_start = _next_start_for_disk_decode_summary(source, summary)
    if getattr(summary, "cancelled_by_user", False):
        return next_start, True, 0
    return next_start, True, None


def _maybe_write_split_backup_log(
    *,
    summary: _DiskDecodeSummary,
    split_log: bool,
    split_log_buffer,
    split_log_prelude: str,
    dry_run: bool,
) -> int | None:
    if not split_log or summary.vbs_dump_path is None:
        return None
    return _maybe_write_backup_log(
        summary.vbs_dump_path,
        split_log_buffer=split_log_buffer,
        split_log_prelude=split_log_prelude,
        dry_run=dry_run,
    )


def _record_disk_decode_summary(
    *,
    source: FrameSource,
    result,
    summary: _DiskDecodeSummary,
    run_timings: _RunTimings,
    decoded_summaries: list[object],
    backup_index_entries: list[dict[str, object]],
) -> None:
    run_timings.disk_decode += max(0.0, summary.total_time - summary.phase_timings.write_output)
    run_timings.output_write += summary.phase_timings.write_output
    run_timings.disk_decodes += 1
    run_timings.disk_phase.load_frame += summary.phase_timings.load_frame
    run_timings.disk_phase.decode_frame_blocks += summary.phase_timings.decode_frame_blocks
    run_timings.disk_phase.assemble_track += summary.phase_timings.assemble_track
    run_timings.disk_phase.decode_track_sectors += summary.phase_timings.decode_track_sectors
    run_timings.disk_phase.merge_track_results += summary.phase_timings.merge_track_results
    run_timings.disk_phase.write_output += summary.phase_timings.write_output
    run_timings.disk_phase.track_count += summary.phase_timings.track_count
    decoded_summaries.append(summary)
    summary_label = normalize_disk_label(getattr(summary, "label", result.header.parsed.name))
    backup_type_name, backup_type_code = _disk_backup_index_type(result, summary)
    backup_index_entries.append(
        _build_backup_index_entry_bound(
            source,
            label=summary_label,
            backup_type=backup_type_name,
            backup_type_code=backup_type_code,
            interrupted=summary.interrupted,
            lead_in_seconds=_split_visual_header_lead_in_seconds(result),
            start_frame=_split_start_frame(result, summary),
            end_frame=summary.last_frame,
            index_metadata={
                **(getattr(summary, "report_metadata", None) or {}),
                "bad_sectors": summary.bad_sectors,
                "dump_path": (
                    str(summary.vbs_dump_path.relative_to(summary.output_path.parent))
                    if summary.vbs_dump_path is not None
                    else None
                ),
                "output_path": summary.output_path.name,
                "missing_sectors": summary.missing_sectors,
                "unconfirmed_sectors": summary.unconfirmed_sectors,
                "bad_unused_sectors": len(summary.bad_unused_sector_list),
                "missing_unused_sectors": summary.missing_unused_sectors,
                "sector_status_tooltip": summary.sector_status_tooltip,
                "disk_identification": summary.disk_identification,
                "decoded": True,
                "quality_score_bp": summary.quality_score_bp,
                "recovery_score_bp": summary.recovery_score_bp,
                "total_vbs_blocks_detected": summary.total_vbs_blocks_detected,
                "total_vbs_blocks_missed": summary.total_vbs_blocks_missed,
                "sum_checksum_matches": summary.sum_checksum_matches,
                "crc8_checksum_matches": summary.crc8_checksum_matches,
                "detected_vbs_version": summary.detected_vbs_version,
            },
            display_backup_label=_display_backup_label,
        )
    )


def _disk_backup_index_type(result, summary: _DiskDecodeSummary) -> tuple[str | None, int | None]:
    """Header backup type; without one (data-only start, interrupted header), AmigaDOS Floppy once checksum-valid
    Amiga MFM sectors were decoded, since that track format is the only one the floppy decode reads."""
    parsed = result.header.parsed
    type_name = getattr(parsed, "type_name", None)
    type_code = getattr(parsed, "type_code", None)
    if type_code in (None, _UNKNOWN_BACKUP_TYPE_CODE) and summary.correct_sectors > 0:
        return BACKUP_TYPE_NAMES[_AMIGADOS_FLOPPY_TYPE_CODE], _AMIGADOS_FLOPPY_TYPE_CODE
    return type_name, type_code


def _next_start_for_disk_decode_summary(source: FrameSource, summary: _DiskDecodeSummary) -> int | None:
    if summary.interrupted:
        next_start = summary.interrupted_frame if summary.interrupted_frame is not None else summary.last_frame
        next_start += 1
        if summary.interrupted_frame is not None:
            next_start = _skip_error_sync_run(source, next_start)
        return next_start
    return summary.last_frame + 1


def _finish_decode_pipeline(*, request: _DecodePipelineFinishRequest) -> int:
    from ._restore_report import print_restore_comparison

    rc = request.rc
    input_path = request.input_path
    source = request.source
    backup_index_entries = request.backup_index_entries
    decoded_summaries = request.decoded_summaries
    dry_run = request.dry_run
    output_root = request.output_root
    vbs_mode = request.vbs_mode
    start_time = request.start_time
    brief = request.brief
    verbose = request.verbose
    very_verbose = request.very_verbose
    run_timings = request.run_timings
    disk_summaries = [summary for summary in decoded_summaries if isinstance(summary, _DiskDecodeSummary)]
    run_summary = _total_disk_summary_payload(disk_summaries, vbs_mode) if len(disk_summaries) > 1 else None
    total_wall = time.perf_counter() - start_time
    try:
        index_path = _write_backup_index_bound(
            input_path,
            source,
            backup_index_entries,
            dry_run=dry_run,
            output_root=output_root,
            total_wall=total_wall,
            video_suffixes=_VIDEO_SUFFIXES,
            build_backup_index_payload=(
                lambda path, source_obj, index_entries, total_wall=None: _build_backup_index_payload_bound(
                    path,
                    source_obj,
                    index_entries,
                    format_backup_index_video_summary=(
                        lambda input_path_obj, source_bound: _format_backup_index_video_summary_bound(
                            input_path_obj,
                            source_bound,
                            strip_scan_type_from_opened_video_info=_strip_scan_type_from_opened_video_info,
                            detect_video_system_from_video_info=_detect_video_system_from_video_info,
                            format_opened_video_info=_format_opened_video_info,
                        )
                    ),
                    program_version=_PROGRAM_VERSION,
                    total_wall=total_wall,
                    invocation=request.index_invocation,
                )
            ),
        )
    except OSError as exc:
        print(_paint(f"Error: {exc}", "bad", stream=sys.stderr), file=sys.stderr)
        return 1
    if request.on_summary_tags is not None:
        request.on_summary_tags(
            _backup_index_summary_tag_parts(
                backup_index_entries,
                total_wall=total_wall,
                identify_disk=request.identify_disk,
            )
        )

    if run_summary is not None:
        print()
        _print_total_disk_summary(
            disk_summaries,
            vbs_mode,
            total_wall=total_wall,
            stream=sys.stdout,
            _defer_hints=True,
            backup_numbers=_disk_backup_numbers(decoded_summaries, backup_index_entries),
        )
    if index_path is not None:
        if dry_run:
            print(f"  Dry run: would save backup index to {_paint(str(index_path), 'track')}")
        else:
            print(f"  Saved backup index: {_paint(str(index_path), 'track')}")
    if verbose:
        print()
        run_timings.print_summary(total_wall, stream=sys.stdout)
        print()
    elif run_summary is None and not brief:
        print(f"\nTotal Time Taken: {_fmt_time_taken(total_wall)}")
    if request.restore_baseline is not None:
        print_restore_comparison(request.restore_baseline, backup_index_entries)
    if verbose or very_verbose:
        _print_disk_summary_hints_impl(
            disk_summaries,
            paint=_paint,
            disk_summary_has_errors=_disk_summary_has_errors,
            stream=sys.stdout,
        )
    return rc


def _disk_backup_numbers(
    decoded_summaries: Sequence[object],
    backup_index_entries: Sequence[dict[str, object]],
) -> tuple[int, ...] | None:
    """Backup index numbers of the floppy summaries; every decoded backup appends one summary and one entry."""
    decoded_entries = [entry for entry in backup_index_entries if entry.get("decoded") is not False]
    if len(decoded_summaries) != len(decoded_entries):
        return None
    numbers: list[int] = []
    for summary, entry in zip(decoded_summaries, decoded_entries, strict=True):
        if not isinstance(summary, _DiskDecodeSummary):
            continue
        stored_number = entry.get("backup_number")
        numbers.append(stored_number if isinstance(stored_number, int) else backup_index_entries.index(entry) + 1)
    return tuple(numbers)


def _total_disk_summary_payload(summaries: list[_DiskDecodeSummary], vbs_mode: str) -> dict:
    return _total_disk_summary_payload_impl(
        summaries,
        vbs_mode,
        detect_vbs_version=_detect_vbs_version,
        disk_recovery_status_text=_disk_recovery_status_text,
        percent=_percent,
        blocks_per_track=BLOCKS_PER_TRACK,
    )


def _print_disk_summary_hints(summaries: Sequence[_DiskDecodeSummary], *, stream=None) -> None:
    _print_disk_summary_hints_impl(
        summaries,
        paint=_paint,
        disk_summary_has_errors=_disk_summary_has_errors,
        stream=stream,
    )


def _print_total_disk_summary(
    summaries: list[_DiskDecodeSummary],
    vbs_mode: str,
    *,
    total_wall: float | None = None,
    stream=None,
    _defer_hints: bool = False,
    backup_numbers: Sequence[int] | None = None,
) -> None:
    _print_total_disk_summary_impl(
        summaries,
        vbs_mode,
        total_wall=total_wall,
        stream=stream,
        defer_hints=_defer_hints,
        backup_numbers=backup_numbers,
        total_disk_summary_payload=_total_disk_summary_payload,
        paint=_paint,
        fmt_time_taken=_fmt_time_taken,
        print_disk_summary_hints=lambda summaries_arg, *, stream=None: _print_disk_summary_hints_impl(
            summaries_arg,
            paint=_paint,
            disk_summary_has_errors=_disk_summary_has_errors,
            stream=stream,
        ),
    )


def _detect_auto_scan_mode_from_sampled_data_frames(source: FrameSource) -> _AutoScanModePrecheckResult | None:
    return _auto_scan_mode_detect(
        source,
        context=_AutoScanModeDetectionContext(
            interlaced_video_source_type=InterlacedVideoFileSource,
            content_bbox_from_gray=_content_bbox_from_gray,
            analysis_bbox_from_content_bbox=_analysis_bbox_from_content_bbox,
            refine_bbox_top_to_first_white_row=refine_bbox_top_to_first_white_row,
            make_classifier_grid=make_classifier_grid,
            sample_binary_frame=sample_binary_frame,
            classify_grid_sample=classify_grid_sample,
            detect_progressive_raw_frame=detect_progressive_raw_frame,
            frame_kind_data_3col=FrameKind.DATA_3COL,
            frame_kind_data_4col=FrameKind.DATA_4COL,
        ),
    )


def _strip_scan_type_from_opened_video_info(opened_video_info: str) -> str:
    return re.sub(r", interlaced \([A-Z]+\)$", "", opened_video_info)


def _phase1_track_report_deps() -> _Phase1TrackReportDeps:
    return _Phase1TrackReportDeps(
        perf_counter=time.perf_counter,
        frame_prefix=_frame_prefix,
        paint=_paint,
        format_track_label=_format_track_label,
    )


def _phase1_disk_sampling_deps() -> _Phase1DiskSamplingDeps:
    return _Phase1DiskSamplingDeps(
        iter_phase1_track_results=_iter_phase1_track_results,
        find_error_sync_frame_in_window=_find_error_sync_frame_in_window,
        select_best_track_blocks=_floppy_restore.select_best_track_blocks,
        infer_track_block_layout=_infer_track_block_layout,
        canonicalize_vbs_slot_errors=_canonicalize_vbs_slot_errors,
        describe_track_block_selection=_floppy_restore.describe_track_block_selection,
        report=_phase1_track_report_deps(),
    )


def _phase1_disk_finalize_deps() -> _Phase1DiskFinalizeDeps:
    return _Phase1DiskFinalizeDeps(
        detect_vbs_version=_detect_vbs_version,
        unique_output_path_with_companion_suffixes=_unique_output_path_with_companion_suffixes,
        output_path_with_label=_output_path_with_label,
        write_vbs_dump=_vbs_dump.write_vbs_dump,
        paint=_paint,
        perf_counter=time.perf_counter,
        output_path_for_format=_output_path_for_format,
        merge_vbs_to_adf=_merge_vbs_to_adf,
        sampling_processing_time_text=_sampling_processing_time_text,
        format_video_position_text=_format_video_position_text,
        normalize_disk_label=normalize_disk_label,
        maybe_print_decode_summary_hints=_maybe_print_decode_summary_hints,
        set_active_checksum_mode=set_active_checksum_mode,
    )


def _phase1_disk_prepare_deps() -> _Phase1DiskPrepareDeps:
    return _Phase1DiskPrepareDeps(
        phase1_track_stride=_phase1_track_stride,
        raise_if_cancelled=raise_if_cancelled,
        decode_track_blocks_from_frames=_track_decode._decode_track_blocks_from_frames,
        trim_trailing_non_data_frame_reports=_trim_trailing_non_data_frame_reports,
        repair_track_frame_blocks=_repair_track_frame_blocks,
        augment_blocks_with_out_of_range_repair_candidates=_augment_blocks_with_out_of_range_repair_candidates,
        assemble_track_from_blocks=_floppy_restore.assemble_track_from_blocks,
        select_best_track_blocks=_floppy_restore.select_best_track_blocks,
        count_raw_bad_selected_blocks=_count_raw_bad_selected_blocks,
        checksum_match_kind=_checksum_match_kind,
        decode_track_sectors=_floppy_restore.decode_track_sectors,
        detect_track_nr_from_raw=_floppy_restore.detect_track_nr_from_raw,
        decode_phase1_track=_decode_phase1_track_impl,
        resolve_auto_checksum_mode_for_blocks=_resolve_auto_checksum_mode_for_blocks,
        set_active_checksum_mode=set_active_checksum_mode,
        resolve_next_phase1_track_start=_resolve_next_phase1_track_start,
    )


def _require_sequence_data_decode(source: FrameSource, sequence_result):
    data_decode = sequence_result.data_decode
    if data_decode is not None:
        return data_decode
    set_active_checksum_mode("auto")
    print(
        _paint(
            f"Error: could not determine data decode alignment for {source.video_dir}",
            "bad",
            stream=sys.stderr,
        ),
        file=sys.stderr,
    )
    raise ValueError(f"could not determine data decode alignment for {source.video_dir}")


def _print_phase1_decode_banner(
    source: FrameSource,
    *,
    first_data_frame: int,
    track_stride: int,
    bbox: tuple[int, int, int, int],
    row_offset: int,
    show_timestamps: bool,
    wall_elapsed: float,
    show_wall_time: bool,
) -> None:
    _ = (source, first_data_frame, track_stride, bbox, row_offset, show_timestamps, wall_elapsed, show_wall_time)


def _phase1_disk_pipeline_deps() -> _Phase1DiskPipelineDeps:
    return _Phase1DiskPipelineDeps(
        prepare=_phase1_disk_prepare_deps(),
        sampling=_phase1_disk_sampling_deps(),
        report=_phase1_track_report_deps(),
        finalize=_phase1_disk_finalize_deps(),
        set_active_checksum_mode=set_active_checksum_mode,
        phase1_track_stride=_phase1_track_stride,
        require_sequence_data_decode=_require_sequence_data_decode,
        perf_counter=time.perf_counter,
        normalize_disk_label=normalize_disk_label,
        print_phase1_decode_banner=_print_phase1_decode_banner,
        frame_prefix=_frame_prefix,
        active_mfm_decoder_label=_floppy_restore.active_mfm_decoder_label,
        paint=_paint,
        make_recovery_progress_reporter=lambda: _BriefRecoveryProgressReporter(stream=sys.stdout),
    )


def _decode_analyzed_disk(
    source: FrameSource,
    result,
    output_path: Path,
    *,
    options: _DecodeAnalyzedDiskOptions | None = None,
) -> _DiskDecodeSummary:
    return _decode_analyzed_disk_impl(
        source,
        result,
        output_path,
        options=options,
        deps=_phase1_disk_pipeline_deps(),
    )


def _resolve_phase2_output_ambiguity(request: _Phase2OutputAmbiguityRequest):
    return _resolve_adfw_ambiguity(
        request=_AdfwAmbiguityResolutionRequest(
            identify_disk=request.identify_disk,
            brief=request.brief,
            show_resolution_messages=request.show_resolution_messages,
            stream=sys.stdout,
            adf_data=request.adf_data,
            raw_tracks_by_track_nr=request.raw_tracks_by_track_nr,
            ambiguity_variants_by_track=request.ambiguity_variants_by_track,
            adfw_index=request.adfw_index,
            paint=_paint,
            adfw_reporter_type=_AdfwIndexBuildProgressReporter,
            load_or_build_adfw_index=_adfw_identification.load_or_build_adfw_index,
            identify_adf_with_adfw=_adfw_identification.identify_adf_with_adfw,
            top_adfw_similarity_group=_top_adfw_similarity_group,
            resolve_ambiguity_tracks_with_adfw=_resolve_ambiguity_tracks_with_adfw,
            ambiguity_top_match_limit=_ADFW_AMBIGUITY_TOP_MATCH_LIMIT,
        ),
    )


def _identify_phase2_output_disk(request: _Phase2OutputIdentificationRequest):
    return _identify_merged_disk(
        request=_MergedDiskIdentificationRequest(
            identify_disk=request.identify_disk,
            brief=request.brief,
            verbose=request.verbose,
            stream=sys.stdout,
            label=request.label,
            output_label=request.output_label,
            disk_identification=None,
            adfw_index=request.adfw_index,
            adf_data=bytes(request.adf_data),
            adfw_query_metadata=None,
            build_adfw_query_metadata=lambda: build_adf_identification_metadata(
                _build_reliable_adfw_query_data(
                    adf_data=request.adf_data,
                    present_track_nrs=request.present_track_nrs,
                    bad_sector_list=request.bad_sector_list,
                    adf_sector_size=512,
                )
            ),
            adfw_present_track_nrs=request.present_track_nrs,
            adfw_ignored_track_nrs=request.bad_track_nrs,
            adf_md5=request.adf_md5,
            adf_crc32=request.adf_crc32,
            correct_tracks=request.correct_tracks,
            bad_tracks=request.bad_tracks,
            preloaded_tosec_index=request.preloaded_tosec_index,
            paint=_paint,
            tosec_reporter_type=_TosecIndexBuildProgressReporter,
            adfw_reporter_type=_AdfwIndexBuildProgressReporter,
            identify_adf_by_md5=_disk_identification.identify_adf_by_md5,
            load_or_build_adfw_index=_adfw_identification.load_or_build_adfw_index,
            identify_adf_with_adfw=_adfw_identification.identify_adf_with_adfw,
            effective_adfw_similarity_threshold=_effective_adfw_similarity_threshold,
            disk_identification_payload=_disk_identification_payload,
            disk_identification_label=_disk_identification_label,
            disk_identification_output_label=_disk_identification_output_label,
            format_disk_identification_summary=_format_disk_identification_summary,
            print_adfw_top_candidates=_print_adfw_top_candidates,
            top_candidate_limit=_ADFW_TOP_CANDIDATE_LIMIT,
            label_override_similarity_threshold=request.id_threshold,
        ),
    )


def _merge_vbs_to_adf(
    input_paths: tuple[Path, ...],
    *,
    options: _MergeToAdfOptions | None = None,
) -> _MergeResult:
    if options is None:
        raise ValueError("_merge_vbs_to_adf requires explicit options")
    return _merge_vbs_to_adf_impl(
        input_paths,
        options=options,
        deps=_Phase2PipelineDeps(
            merge_prelude=_MergePreludeDeps(
                load_vbs_dump=_vbs_dump.load_vbs_dump,
                normalize_disk_label=normalize_disk_label,
                resolve_auto_checksum_mode_for_blocks=_resolve_auto_checksum_mode_for_blocks,
                set_active_checksum_mode=set_active_checksum_mode,
                repaired_block_entries_from_dump=_vbs_merge.repaired_block_entries_from_dump,
            ),
            merge_tracks=_MergeTrackCollectionDeps(
                merge_vbs_dumps=_vbs_merge.merge_vbs_dumps,
                repair_merged_tracks_dos_crc=_vbs_merge.repair_merged_tracks_dos_crc,
                summarize_amigados_checks=_summarize_amigados_checks,
            ),
            merge_output=_MergeOutputDeps(
                output_path_for_format=_output_path_for_format,
                auto_merged_vbs_output_path=lambda merge_input_paths, merge_label: _auto_merged_vbs_output_path(
                    tuple(merge_input_paths),
                    merge_label,
                    output_root=options._output_root,
                ),
                set_active_checksum_mode=set_active_checksum_mode,
                make_merge_result=_MergeResult,
            ),
            merge_summary=_MergeSummaryBuildDeps(
                track_crc_stats=_phase1_disk_sampling._phase1_track_crc_stats,
                detect_vbs_version=_detect_vbs_version,
            ),
            final_output=_Phase2OutputDeps(
                resolve_adfw_ambiguity=_resolve_phase2_output_ambiguity,
                identify_merged_disk=_identify_phase2_output_disk,
                unique_output_path=_output_paths._unique_output_path,
                print_disk_summary_hints=_print_disk_summary_hints,
            ),
            load_adfw_index=lambda: _load_phase2_adfw_index(brief=options.brief),
        ),
    )


def _load_phase2_adfw_index(*, brief: bool) -> AdfwIndex:
    reporter = _AdfwIndexBuildProgressReporter(stream=sys.stdout, enabled=not brief)
    try:
        return _adfw_identification.load_or_build_adfw_index(
            progress=reporter,
            on_cache_load=reporter.notify_loading,
        )
    finally:
        reporter.finish()


def _run_decode_pipeline_deps() -> _RunDecodePipelineDeps:
    return _RunDecodePipelineDeps(
        perf_counter=time.perf_counter,
        preload_identification_indexes=_identification_preload._preload_identification_indexes,
        load_tosec_index=_disk_identification.load_or_build_tosec_index,
        load_adfw_index=_adfw_identification.load_or_build_adfw_index,
        finish_decode_pipeline=_finish_decode_pipeline,
        analyze_sequence_for_pipeline=_analyze_sequence_for_pipeline,
        set_active_checksum_mode=set_active_checksum_mode,
        set_force_python_mfm=_floppy_restore.set_force_python_mfm,
        dispatch_decode_pipeline_branch=_dispatch_decode_pipeline_branch,
        paint=_paint,
    )


def _run_decode_pipeline(
    source: FrameSource,
    input_path: Path,
    *,
    options: _RunDecodePipelineOptions | None = None,
) -> int:
    return _run_decode_pipeline_impl(
        source,
        input_path,
        options=options,
        deps=_run_decode_pipeline_deps(),
    )


def _sequence_analysis_deps() -> _SequenceAnalysisDeps:
    return _SequenceAnalysisDeps(
        make_reporter=ConsoleSequenceReporter,
        perf_counter=time.perf_counter,
        set_active_checksum_mode=set_active_checksum_mode,
        analyze_sequence=analyze_sequence,
        paint=_paint,
    )


def _analyze_sequence_for_pipeline(*, request: _SequenceAnalysisRequest):
    return _analyze_sequence_for_pipeline_impl(
        request=request,
        deps=_sequence_analysis_deps(),
    )


def _run_decode_branch_deps() -> _RunDecodeBranchDeps:
    return _RunDecodeBranchDeps(
        file_backup_restore_handler=_file_backup_restore_handler,
        warn_ignored_file_backup_options=_warn_ignored_file_backup_options,
        handle_file_backup_sequence=_handle_file_backup_sequence,
        handle_disk_decode_sequence=_handle_disk_decode_sequence,
    )


def _dispatch_decode_pipeline_branch(*, request: _RunDecodeBranchRequest) -> tuple[int | None, bool, int | None]:
    return _dispatch_decode_pipeline_branch_impl(
        request=request,
        deps=_run_decode_branch_deps(),
    )
