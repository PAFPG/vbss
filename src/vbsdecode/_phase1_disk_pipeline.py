from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from . import constants as _constants
from ._backup_index import _build_backup_index_entry
from ._cli_phase1_sampling import _collect_phase1_track_tasks, _Phase1SamplingDeps
from ._decode_types import (
    _DiskDecodeSummary,
    _DiskPhaseTimings,
    _FrameErrorSummary,
    _HybridWindowReport,
    _MergeResult,
)
from ._merge_disk_identification import _ADFW_LABEL_OVERRIDE_SIMILARITY_THRESHOLD
from ._output_paths import _split_start_frame, _split_visual_header_lead_in_seconds
from ._phase1_disk_sampling import (
    _append_extra_track_candidate_blocks,
    _append_missing_extra_track_candidate_dumps,
    _close_recovery_progress,
    _Phase1DiskSamplingDeps,
    _Phase1SamplingRequest,
    _Phase1SamplingState,
    _Phase1TrackReportDeps,
    _print_phase1_sampling_finished,
    _run_phase1_disk_sampling,
)
from ._phase1_vbs_dump import (
    _apply_phase2_track_selection,
    _build_video_geometry,
    _Phase1VbsDumpContent,
    _Phase1VbsDumpIoContext,
    _rewrite_phase1_vbs_dump,
    _write_phase1_vbs_dump,
)
from ._phase2_pipeline import _MergeToAdfOptions
from ._sequence_reporters import _BriefRecoveryProgressReporter
from ._track_decode import _TrackDecodePhase1Config, _TrackDecodePhase1Deps
from .adfw_identification import AdfwIndex
from .disk_identification import TosecIndex
from .floppy_restore import BlockSelectionMode, RepairBudget
from .png_input import FrameSource
from .vbs_dump import VbsDiskDump, VbsTrackDump


@dataclass(frozen=True)
class _DecodeAnalyzedDiskOptions:
    tracks: int = 160
    verbose: bool = False
    very_verbose: bool = False
    verify_amiga_dos: bool = False
    vbs_mode: str = "auto"
    block_selection: BlockSelectionMode = "vbss"
    scan_start: int | None = None
    scan_stop: int | None = None
    repair: bool = True
    desperate_repair: bool = False
    repair_blocks: tuple[str, ...] | None = None
    row_jitter: int = 0
    y0_jitter: int = 0
    col_jitter: int = 0
    log_errors: bool = False
    start_time: float = 0.0
    wall_start_time: float | None = None
    show_timestamps: bool = False
    show_wall_time: bool = False
    dry_run: bool = False
    output_format: str = "adf"
    brief: bool = False
    input_path: Path | None = None
    invocation_options: dict[str, object] | None = None
    window_scan: bool = False
    skip_redundant_repeats: bool = False
    repair_budget: RepairBudget | None = None
    split_log: bool = False
    identify_disk: bool = False
    id_threshold: float = _ADFW_LABEL_OVERRIDE_SIMILARITY_THRESHOLD
    _preloaded_tosec_index: TosecIndex | None = None
    _preloaded_adfw_index: AdfwIndex | None = None
    _allow_output_label_override: bool = False
    _emit_hints: bool = True
    previous_backup_label: str | None = None


@dataclass(frozen=True)
class _Phase1DiskPrepareDeps:
    phase1_track_stride: Callable[[FrameSource], int]
    raise_if_cancelled: Callable[[], None]
    decode_track_blocks_from_frames: Callable[..., object]
    trim_trailing_non_data_frame_reports: Callable[..., object]
    repair_track_frame_blocks: Callable[..., object]
    augment_blocks_with_out_of_range_repair_candidates: Callable[..., object]
    assemble_track_from_blocks: Callable[..., object]
    select_best_track_blocks: Callable[..., object]
    count_raw_bad_selected_blocks: Callable[..., int]
    checksum_match_kind: Callable[..., str]
    decode_track_sectors: Callable[..., object]
    detect_track_nr_from_raw: Callable[..., int | None]
    decode_phase1_track: Callable[..., object]
    resolve_auto_checksum_mode_for_blocks: Callable[..., str]
    set_active_checksum_mode: Callable[[str], None]
    resolve_next_phase1_track_start: Callable[..., int | None]


def _align_phase1_track_tasks_to_scan_window(
    source: FrameSource,
    track_tasks: list[tuple[int, int]],
    *,
    track_stride: int,
    scan_stop: int | None,
) -> list[tuple[int, int]]:
    if getattr(source, "scan_mode", None) != "i" or not track_tasks:
        return track_tasks

    adjusted = list(track_tasks)
    if scan_stop is None:
        return adjusted

    clamped: list[tuple[int, int]] = []
    for track_index, start in adjusted:
        if start > scan_stop:
            fallback = clamped[-1][1] + 1 if clamped else scan_stop
            start = min(scan_stop, fallback)
        clamped.append((track_index, start))
    adjusted = clamped

    last_track_index, last_start = adjusted[-1]
    remaining_fields = scan_stop - last_start + 1
    min_tail_fields = track_stride - _constants.FRAMES_PER_TRACK
    if remaining_fields <= 0 or remaining_fields >= min_tail_fields:
        return adjusted

    shift = min_tail_fields - remaining_fields
    candidate_start = max(0, last_start - shift)
    if len(adjusted) > 1:
        candidate_start = max(candidate_start, adjusted[-2][1] + 1)
    adjusted[-1] = (last_track_index, candidate_start)
    return adjusted


def _prepare_phase1_disk_decode(
    source: FrameSource,
    *,
    first_data_frame: int,
    scan_stop: int | None,
    bbox: tuple[int, int, int, int],
    row_offset: int,
    sync_kind_cache: dict[int, str | None],
    decode_options: _DecodeAnalyzedDiskOptions,
    deps: _Phase1DiskPrepareDeps,
) -> tuple[
    list[object],
    _TrackDecodePhase1Config,
    _TrackDecodePhase1Deps,
    _Phase1SamplingDeps,
]:
    track_stride = deps.phase1_track_stride(source)
    track_tasks = _collect_phase1_track_tasks(
        source,
        adf_track_count=160,
        first_data_frame=first_data_frame,
        track_stride=track_stride,
    )
    track_tasks = _align_phase1_track_tasks_to_scan_window(
        source,
        track_tasks,
        track_stride=track_stride,
        scan_stop=scan_stop,
    )
    phase1_config = _TrackDecodePhase1Config(
        bbox=bbox,
        row_offset=row_offset,
        row_jitter=decode_options.row_jitter,
        y0_jitter=decode_options.y0_jitter,
        col_jitter=decode_options.col_jitter,
        verbose=decode_options.verbose,
        very_verbose=decode_options.very_verbose,
        skip_redundant_repeats=decode_options.skip_redundant_repeats,
        block_selection=decode_options.block_selection,
        use_raw_bad_window_search=decode_options.desperate_repair,
        force_phase1_window_scan=decode_options.window_scan,
    )
    phase1_deps = _TrackDecodePhase1Deps(
        raise_if_cancelled=deps.raise_if_cancelled,
        decode_track_blocks_from_frames=deps.decode_track_blocks_from_frames,
        trim_trailing_non_data_frame_reports=deps.trim_trailing_non_data_frame_reports,
        repair_track_frame_blocks=lambda decoded_blocks, frame_reports: deps.repair_track_frame_blocks(
            decoded_blocks,
            frame_reports,
            repair_blocks=decode_options.repair_blocks,
        ),
        augment_blocks_with_out_of_range_repair_candidates=lambda decoded_blocks, frame_reports: (
            deps.augment_blocks_with_out_of_range_repair_candidates(
                decoded_blocks,
                frame_reports,
                repair_blocks=decode_options.repair_blocks,
            )
        ),
        assemble_track_from_blocks=deps.assemble_track_from_blocks,
        select_best_track_blocks=deps.select_best_track_blocks,
        count_raw_bad_selected_blocks=deps.count_raw_bad_selected_blocks,
        checksum_match_kind=deps.checksum_match_kind,
        decode_track_sectors=deps.decode_track_sectors,
        detect_track_nr_from_raw=deps.detect_track_nr_from_raw,
    )
    phase1_sampling_deps = _Phase1SamplingDeps(
        decode_phase1_track=deps.decode_phase1_track,
        resolve_auto_checksum_mode_for_blocks=deps.resolve_auto_checksum_mode_for_blocks,
        set_active_checksum_mode=deps.set_active_checksum_mode,
        resolve_next_track_start=lambda track_source, previous_result, *, fallback_start: (
            deps.resolve_next_phase1_track_start(
                track_source,
                previous_result,
                fallback_start=fallback_start,
                sync_kind_cache=sync_kind_cache,
            )
        ),
    )
    return track_tasks, phase1_config, phase1_deps, phase1_sampling_deps


@dataclass(frozen=True)
class _DecodeAnalyzedDiskFinalizeRequest:
    source: FrameSource
    sequence_result: object
    output_path: Path
    input_path: Path | None
    invocation_options: dict[str, object] | None
    split_log: bool
    dry_run: bool
    tracks: int
    repair: bool
    desperate_repair: bool
    repair_blocks: tuple[str, ...] | None
    block_selection: BlockSelectionMode
    verify_amiga_dos: bool
    effective_vbs_mode: str
    output_format: str
    verbose: bool
    very_verbose: bool
    log_errors: bool
    brief: bool
    start_time: float
    wall_start_time: float
    show_timestamps: bool
    show_wall_time: bool
    repair_budget: RepairBudget | None
    identify_disk: bool
    id_threshold: float
    preloaded_tosec_index: TosecIndex | None
    preloaded_adfw_index: AdfwIndex | None
    allow_output_label_override: bool
    disk_label: str
    first_data_frame: int
    bbox: tuple[int, int, int, int]
    row_offset: int
    total_vbs_present: int
    total_vbs_missing: int
    total_selected_sum_checksum: int
    total_selected_crc8_checksum: int
    top_white_marker_detected: bool
    last_frame: int
    interrupted_frame: int | None
    cancelled_by_user: bool
    frame_error_summaries: list[_FrameErrorSummary]
    hybrid_windows: list[_HybridWindowReport]
    vbs_track_dumps: list[VbsTrackDump]
    timings: _DiskPhaseTimings
    emit_hints: bool
    previous_backup_label: str | None = None


@dataclass(frozen=True)
class _Phase1DiskFinalizeDeps:
    detect_vbs_version: Callable[..., str | None]
    unique_output_path_with_companion_suffixes: Callable[..., Path]
    output_path_with_label: Callable[[Path, str], Path]
    write_vbs_dump: Callable[[Path, VbsDiskDump], None]
    paint: Callable[..., str]
    perf_counter: Callable[[], float]
    output_path_for_format: Callable[[Path, str], Path]
    merge_vbs_to_adf: Callable[..., _MergeResult]
    sampling_processing_time_text: Callable[[float | None], str | None]
    format_video_position_text: Callable[..., str | None]
    normalize_disk_label: Callable[[str | None], str]
    maybe_print_decode_summary_hints: Callable[..., None]
    set_active_checksum_mode: Callable[[str], None]


def _phase2_dump_result(phase2_result) -> dict[str, object]:
    """Phase 2 sector verdicts stored in the .vbss dump for viewers."""
    return {
        "bad_sectors": [list(item) for item in getattr(phase2_result, "bad_sector_list", ())],
        "mfm_bad_sectors": [list(item) for item in getattr(phase2_result, "mfm_bad_sector_list", ())],
        "dos_bad_sectors": [list(item) for item in getattr(phase2_result, "dos_bad_sector_list", ())],
        "missing_sectors": [list(item) for item in getattr(phase2_result, "missing_sector_list", ())],
        "bad_unused_sectors": [list(item) for item in getattr(phase2_result, "bad_unused_sector_list", ())],
        "unconfirmed_sectors": [list(item) for item in getattr(phase2_result, "unconfirmed_sector_list", ())],
    }


def _finalize_decoded_disk(
    request: _DecodeAnalyzedDiskFinalizeRequest,
    *,
    deps: _Phase1DiskFinalizeDeps,
) -> _DiskDecodeSummary:
    detected_vbs_version = deps.detect_vbs_version(
        request.total_selected_sum_checksum,
        request.total_selected_crc8_checksum,
        request.effective_vbs_mode,
        top_white_marker_detected=request.top_white_marker_detected,
    )

    video_geometry = _build_video_geometry(
        sequence_result=request.sequence_result,
        first_data_frame=request.first_data_frame,
        bbox=request.bbox,
        row_offset=request.row_offset,
    )
    parsed_header = getattr(getattr(request.sequence_result, "header", None), "parsed", None)
    index_entry = _build_backup_index_entry(
        request.source,
        label=request.disk_label,
        backup_type=getattr(parsed_header, "type_name", None),
        backup_type_code=getattr(parsed_header, "type_code", None),
        interrupted=request.interrupted_frame is not None,
        lead_in_seconds=_split_visual_header_lead_in_seconds(request.sequence_result),
        start_frame=_split_start_frame(request.sequence_result, request),
        end_frame=request.last_frame,
        display_backup_label=lambda label, **kwargs: label,
    )
    report_metadata = {key: index_entry[key] for key in ("backup_type", "start", "end")}
    phase1_vbs_dump_content = _Phase1VbsDumpContent(
        input_path=request.input_path,
        first_data_frame=request.first_data_frame,
        detected_vbs_version=detected_vbs_version,
        invocation_options=request.invocation_options,
        vbs_track_dumps=tuple(request.vbs_track_dumps),
        video_geometry=video_geometry,
        report_metadata=report_metadata,
    )
    phase1_vbs_disk_dump = VbsDiskDump(
        label=request.disk_label,
        source_path=str(request.input_path),
        first_data_frame=request.first_data_frame,
        detected_vbs_version=detected_vbs_version,
        invocation=request.invocation_options,
        disk_identification=None,
        resolved_label=None,
        tracks=tuple(request.vbs_track_dumps),
        video_geometry=video_geometry,
    )
    vbs_dump_dir = request.output_path.parent / "vbss"
    phase1_vbs_dump_io = _Phase1VbsDumpIoContext(
        dry_run=request.dry_run,
        split_log=request.split_log,
        unique_output_path_with_companion_suffixes=deps.unique_output_path_with_companion_suffixes,
        output_path_with_label=deps.output_path_with_label,
        split_backup_log_path_for_dump=lambda dump_path: dump_path.parent.parent / "logs" / f"{dump_path.stem}.log",
        write_vbs_dump=deps.write_vbs_dump,
        paint=deps.paint,
    )
    write_started = deps.perf_counter()
    vbs_dump_path, vbs_dump_companion_suffixes = _write_phase1_vbs_dump(
        output_path=vbs_dump_dir / request.output_path.name,
        disk_label=request.disk_label,
        content=phase1_vbs_dump_content,
        io_context=phase1_vbs_dump_io,
    )
    request.timings.write_output += deps.perf_counter() - write_started

    assembling_started = deps.perf_counter()
    report_metadata["sampling_time_seconds"] = assembling_started - request.start_time
    phase2_result = deps.merge_vbs_to_adf(
        (),
        options=_MergeToAdfOptions(
            output_path=deps.output_path_for_format(request.output_path, request.output_format),
            verify_amiga_dos=request.verify_amiga_dos,
            repair=request.repair,
            desperate_repair=request.desperate_repair,
            repair_blocks=request.repair_blocks,
            block_selection=request.block_selection,
            dry_run=request.dry_run,
            vbs_mode=request.effective_vbs_mode,
            output_format=request.output_format,
            verbose=request.verbose,
            very_verbose=request.very_verbose,
            log_errors=request.log_errors,
            brief=request.brief,
            source=request.source,
            start_time=request.start_time,
            sampling_processing_time=deps.sampling_processing_time_text(request.start_time),
            video_position_text=deps.format_video_position_text(
                request.source,
                request.first_data_frame,
                request.last_frame,
                show_timestamps=request.show_timestamps,
            ),
            wall_start_time=request.wall_start_time,
            show_timestamps=request.show_timestamps,
            show_wall_time=request.show_wall_time,
            repair_budget=request.repair_budget,
            identify_disk=request.identify_disk,
            id_threshold=request.id_threshold,
            _preloaded_tosec_index=request.preloaded_tosec_index,
            _preloaded_adfw_index=request.preloaded_adfw_index,
            _vbs_track_dumps=tuple(request.vbs_track_dumps),
            _vbs_disk_dumps=(phase1_vbs_disk_dump,),
            _disk_label=request.disk_label,
            _expected_track_count=request.tracks,
            _allow_output_label_override=request.allow_output_label_override,
            _interrupted=request.interrupted_frame is not None,
            _defer_hints=True,
            _phase1_hybrid_windows=tuple(request.hybrid_windows),
            previous_backup_label=request.previous_backup_label,
        ),
    )

    assembling_finished = deps.perf_counter()
    report_metadata["assembling_time_seconds"] = assembling_finished - assembling_started
    report_metadata["restore_time_seconds"] = assembling_finished - request.start_time
    phase2_disk_identification = getattr(phase2_result, "disk_identification", None)
    resolved_disk_label = deps.normalize_disk_label(getattr(phase2_result, "label", request.disk_label))
    final_selections = getattr(phase2_result, "selected_blocks_by_track", {})
    phase1_vbs_dump_content = replace(
        phase1_vbs_dump_content,
        vbs_track_dumps=tuple(
            _apply_phase2_track_selection(track, final_selections[track.track_nr])
            if track.track_nr in final_selections
            else track
            for track in phase1_vbs_dump_content.vbs_track_dumps
        ),
    )
    vbs_dump_path = _rewrite_phase1_vbs_dump(
        vbs_dump_path=vbs_dump_path,
        vbs_dump_companion_suffixes=vbs_dump_companion_suffixes,
        phase2_disk_identification=phase2_disk_identification,
        resolved_disk_label=resolved_disk_label,
        current_disk_label=request.disk_label,
        content=phase1_vbs_dump_content,
        io_context=phase1_vbs_dump_io,
        phase2_result=_phase2_dump_result(phase2_result),
    )

    summary = _DiskDecodeSummary(
        output_path=phase2_result.output_path,
        label=resolved_disk_label,
        first_data_frame=request.first_data_frame,
        last_frame=request.last_frame,
        correct_tracks=phase2_result.correct_tracks,
        bad_tracks=phase2_result.bad_tracks,
        correct_sectors=phase2_result.correct_sectors,
        bad_sectors=phase2_result.bad_sectors,
        total_time=deps.perf_counter() - request.start_time,
        phase_timings=request.timings,
        report_metadata=report_metadata,
        missing_sectors=phase2_result.missing_sectors,
        total_vbs_blocks_detected=request.total_vbs_present,
        total_vbs_blocks_missed=request.total_vbs_missing,
        sum_checksum_matches=request.total_selected_sum_checksum,
        crc8_checksum_matches=request.total_selected_crc8_checksum,
        detected_vbs_version=detected_vbs_version,
        frame_error_summaries=tuple(sorted(request.frame_error_summaries, key=lambda item: item.frame_number)),
        vbs_dump_path=vbs_dump_path,
        interrupted=request.interrupted_frame is not None,
        interrupted_frame=request.interrupted_frame,
        cancelled_by_user=request.cancelled_by_user,
        hybrid_windows=tuple(
            sorted(request.hybrid_windows, key=lambda item: (item.requested_start, item.candidate_start))
        ),
        resume_frame=request.last_frame + 1,
        quality_score_bp=phase2_result.quality_score_bp,
        recovery_score_bp=phase2_result.recovery_score_bp,
        adf_crc32=phase2_result.adf_crc32,
        adf_md5=phase2_result.adf_md5,
        disk_identification=phase2_disk_identification,
        bad_sector_list=phase2_result.bad_sector_list,
        bad_unused_sector_list=getattr(phase2_result, "bad_unused_sector_list", ()),
        missing_unused_sectors=getattr(phase2_result, "missing_unused_sectors", 0),
        sector_status_tooltip=getattr(phase2_result, "sector_status_tooltip", None),
        unconfirmed_sectors=len(getattr(phase2_result, "unconfirmed_sector_list", ())),
        repair_disabled=phase2_result.repair_disabled,
        desperate_repair_used=phase2_result.desperate_repair_used,
        repair_budget_hit=phase2_result.repair_budget_hit,
        verify_amiga_dos_used=phase2_result.verify_amiga_dos_used,
    )
    deps.maybe_print_decode_summary_hints(
        summary,
        emit_hints=request.emit_hints,
        verbose=request.verbose,
        very_verbose=request.very_verbose,
    )
    deps.set_active_checksum_mode("auto")
    return summary


@dataclass(frozen=True)
class _Phase1DiskPipelineDeps:
    prepare: _Phase1DiskPrepareDeps
    sampling: _Phase1DiskSamplingDeps
    report: _Phase1TrackReportDeps
    finalize: _Phase1DiskFinalizeDeps
    set_active_checksum_mode: Callable[[str], None]
    phase1_track_stride: Callable[[FrameSource], int]
    require_sequence_data_decode: Callable[..., Any]
    perf_counter: Callable[[], float]
    normalize_disk_label: Callable[[str | None], str]
    print_phase1_decode_banner: Callable[..., None]
    frame_prefix: Callable[..., str]
    active_mfm_decoder_label: Callable[[], str]
    paint: Callable[..., str]
    make_recovery_progress_reporter: Callable[[], _BriefRecoveryProgressReporter]


def _decode_analyzed_disk(
    source: FrameSource,
    result,
    output_path: Path,
    *,
    options: _DecodeAnalyzedDiskOptions | None = None,
    deps: _Phase1DiskPipelineDeps,
) -> _DiskDecodeSummary:
    decode_options = _DecodeAnalyzedDiskOptions() if options is None else options
    wall_start_time = decode_options.wall_start_time
    sequence_result = result
    if wall_start_time is None:
        wall_start_time = decode_options.start_time
    top_white_marker_detected = bool(getattr(sequence_result, "top_white_marker_shift", 0))
    deps.set_active_checksum_mode(decode_options.vbs_mode)
    adf_track_count = 160
    track_stride = deps.phase1_track_stride(source)
    requested_track_count = max(0, min(decode_options.tracks, adf_track_count))
    required_track_nrs = set(range(requested_track_count))

    def expected_next_track(track_nr: int) -> int | None:
        if track_nr < 0 or track_nr >= adf_track_count:
            return None
        if track_nr % 2:
            return track_nr - 1
        next_track = track_nr + 3
        return next_track if next_track < adf_track_count else None

    data_decode = deps.require_sequence_data_decode(source, sequence_result)
    first_data_frame = data_decode.start_frame
    first_data_elapsed = deps.perf_counter() - wall_start_time
    bbox = data_decode.to_analysis_bbox()
    row_offset = data_decode.row_offset
    disk_label = deps.normalize_disk_label(sequence_result.header.parsed.name)

    source_setter = getattr(source, "set_sync_anchor_xs", None)
    if callable(source_setter):
        source_setter(getattr(data_decode, "anchor_xs", None))

    timings = _DiskPhaseTimings()
    sync_kind_cache: dict[int, str | None] = {}
    recovery_progress = deps.make_recovery_progress_reporter() if decode_options.brief else None

    if decode_options.verbose:
        deps.print_phase1_decode_banner(
            source,
            first_data_frame=first_data_frame,
            track_stride=track_stride,
            bbox=bbox,
            row_offset=row_offset,
            show_timestamps=decode_options.show_timestamps,
            wall_elapsed=first_data_elapsed,
            show_wall_time=decode_options.show_wall_time,
        )

    track_tasks, phase1_config, phase1_deps, phase1_sampling_deps = _prepare_phase1_disk_decode(
        source,
        first_data_frame=first_data_frame,
        scan_stop=decode_options.scan_stop,
        bbox=bbox,
        row_offset=row_offset,
        sync_kind_cache=sync_kind_cache,
        decode_options=decode_options,
        deps=deps.prepare,
    )

    if not decode_options.brief:
        sampling_prefix = deps.frame_prefix(
            source,
            first_data_frame,
            show_timestamps=decode_options.show_timestamps,
            wall_elapsed=first_data_elapsed,
            show_wall_time=decode_options.show_wall_time,
        )
        sampling_prefix_text = f"{sampling_prefix} " if sampling_prefix else ""
        decoder_label = deps.active_mfm_decoder_label()
        print(
            f"{sampling_prefix_text}"
            f"{deps.paint(f'Sampling VBS Blocks from video (using {decoder_label} MFM decoder)...', 'track')}"
        )

    phase1_sampling_state = _Phase1SamplingState(
        effective_vbs_mode=decode_options.vbs_mode,
        interrupted_frame=None,
        last_frame=first_data_frame,
        frame_error_summaries=[],
        timings=timings,
        vbs_track_dumps=[],
        seen_required_track_nrs=set(),
        last_required_track_nr=None,
        contiguous_required_track_run=0,
        total_vbs_present=0,
        total_vbs_missing=0,
        total_selected_sum_checksum=0,
        total_selected_crc8_checksum=0,
        hybrid_windows=[],
        extra_candidate_blocks_by_track_nr={},
        extra_track_candidate_dumps=[],
        cancelled_by_user=False,
    )
    _run_phase1_disk_sampling(
        _Phase1SamplingRequest(
            source=source,
            track_tasks=track_tasks,
            vbs_mode=decode_options.vbs_mode,
            top_white_marker_detected=top_white_marker_detected,
            phase1_config=phase1_config,
            phase1_deps=phase1_deps,
            phase1_sampling_deps=phase1_sampling_deps,
            track_stride=track_stride,
            sync_kind_cache=sync_kind_cache,
            recovery_progress=recovery_progress,
            required_track_nrs=required_track_nrs,
            block_selection=decode_options.block_selection,
            show_timestamps=decode_options.show_timestamps,
            show_wall_time=decode_options.show_wall_time,
            brief=decode_options.brief,
            wall_start_time=wall_start_time,
            requested_track_count=requested_track_count,
            adf_track_count=adf_track_count,
            expected_next_track=expected_next_track,
        ),
        phase1_sampling_state,
        deps=deps.sampling,
    )

    _close_recovery_progress(recovery_progress)
    _print_phase1_sampling_finished(
        source,
        last_frame=phase1_sampling_state.last_frame,
        wall_start_time=wall_start_time,
        show_timestamps=decode_options.show_timestamps,
        show_wall_time=decode_options.show_wall_time,
        brief=decode_options.brief,
        deps=deps.report,
    )
    vbs_track_dumps = _append_missing_extra_track_candidate_dumps(
        phase1_sampling_state.vbs_track_dumps,
        phase1_sampling_state.extra_track_candidate_dumps,
        required_track_nrs,
    )
    vbs_track_dumps = _append_extra_track_candidate_blocks(
        vbs_track_dumps,
        phase1_sampling_state.extra_candidate_blocks_by_track_nr,
    )

    return _finalize_decoded_disk(
        _DecodeAnalyzedDiskFinalizeRequest(
            source=source,
            sequence_result=sequence_result,
            output_path=output_path,
            input_path=decode_options.input_path,
            invocation_options=decode_options.invocation_options,
            split_log=decode_options.split_log,
            dry_run=decode_options.dry_run,
            tracks=decode_options.tracks,
            repair=decode_options.repair,
            desperate_repair=decode_options.desperate_repair,
            repair_blocks=decode_options.repair_blocks,
            block_selection=decode_options.block_selection,
            verify_amiga_dos=decode_options.verify_amiga_dos,
            effective_vbs_mode=phase1_sampling_state.effective_vbs_mode,
            output_format=decode_options.output_format,
            verbose=decode_options.verbose,
            very_verbose=decode_options.very_verbose,
            log_errors=decode_options.log_errors,
            brief=decode_options.brief,
            start_time=decode_options.start_time,
            wall_start_time=wall_start_time,
            show_timestamps=decode_options.show_timestamps,
            show_wall_time=decode_options.show_wall_time,
            repair_budget=decode_options.repair_budget,
            identify_disk=decode_options.identify_disk,
            id_threshold=decode_options.id_threshold,
            preloaded_tosec_index=decode_options._preloaded_tosec_index,
            preloaded_adfw_index=decode_options._preloaded_adfw_index,
            allow_output_label_override=decode_options._allow_output_label_override,
            disk_label=disk_label,
            first_data_frame=first_data_frame,
            bbox=bbox,
            row_offset=row_offset,
            total_vbs_present=phase1_sampling_state.total_vbs_present,
            total_vbs_missing=phase1_sampling_state.total_vbs_missing,
            total_selected_sum_checksum=phase1_sampling_state.total_selected_sum_checksum,
            total_selected_crc8_checksum=phase1_sampling_state.total_selected_crc8_checksum,
            top_white_marker_detected=top_white_marker_detected,
            last_frame=phase1_sampling_state.last_frame,
            interrupted_frame=phase1_sampling_state.interrupted_frame,
            cancelled_by_user=phase1_sampling_state.cancelled_by_user,
            frame_error_summaries=phase1_sampling_state.frame_error_summaries,
            hybrid_windows=phase1_sampling_state.hybrid_windows,
            vbs_track_dumps=vbs_track_dumps,
            timings=timings,
            emit_hints=decode_options._emit_hints,
            previous_backup_label=decode_options.previous_backup_label,
        ),
        deps=deps.finalize,
    )
