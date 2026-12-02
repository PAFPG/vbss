from __future__ import annotations

import sys
import traceback
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol

from ._block_repair import BlockRepairOptions
from ._cancellation import DecodeCancelled
from ._decode_types import _RunTimings
from ._file_sampling import FileSamplingJitter
from ._merge_disk_identification import _ADFW_LABEL_OVERRIDE_SIMILARITY_THRESHOLD
from .adfw_identification import AdfwIndex
from .disk_identification import TosecIndex
from .floppy_restore import BlockSelectionMode, RepairBudget, normalize_repair_block_options
from .png_input import FrameSource, VideoFileSource


class _SequenceReporter(Protocol):
    def close(self) -> None: ...


@dataclass(frozen=True)
class _SequenceAnalysisRequest:
    source: FrameSource
    next_start: int | None
    scan_stop: int | None
    verbose: bool
    show_timestamps: bool
    show_wall_time: bool
    start_time: float
    brief: bool
    scan_start: int | None
    analysis_bbox_override: tuple[int, int, int, int] | None
    detect_vbs3_marker: bool
    decoded_any: bool
    run_timings: _RunTimings
    # True when later --restore-backup windows follow; "no sequence found" then moves on instead of finishing.
    continue_on_missing: bool = False


@dataclass(frozen=True)
class _SequenceAnalysisDeps:
    make_reporter: Callable[..., _SequenceReporter]
    perf_counter: Callable[[], float]
    set_active_checksum_mode: Callable[[str], None]
    analyze_sequence: Callable[..., object]
    paint: Callable[..., str]


@dataclass(frozen=True)
class _FileBackupSequenceRequest:
    source: FrameSource
    result: object
    input_path: Path
    disk_index: int
    output_root: Path | None
    file_backup_restore: object
    verbose: bool
    log_errors: bool
    start_time: float
    show_timestamps: bool
    show_wall_time: bool
    dry_run: bool
    split: bool
    run_timings: _RunTimings
    decoded_summaries: list[object]
    backup_index_entries: list[dict[str, object]]
    invocation_options: dict[str, object] | None = None
    split_log: bool = False
    repair_options: BlockRepairOptions = BlockRepairOptions()
    ignored_repair_methods: tuple[str, ...] = ()
    jitter_options: FileSamplingJitter = FileSamplingJitter()


@dataclass(frozen=True)
class _DiskDecodeSequenceRequest:
    source: FrameSource
    result: object
    input_path: Path
    disk_index: int
    output_root: Path | None
    scan_start: int | None
    scan_stop: int | None
    tracks: int
    verbose: bool
    very_verbose: bool
    verify_amiga_dos: bool
    vbs_mode: str
    block_selection: BlockSelectionMode
    repair: bool
    desperate_repair: bool
    repair_blocks: tuple[str, ...] | None
    row_jitter: int
    y0_jitter: int
    col_jitter: int
    log_errors: bool
    dry_run: bool
    brief: bool
    invocation_options: dict[str, object] | None
    output_format: str
    window_scan: bool
    skip_redundant_repeats: bool
    repair_budget: RepairBudget | None
    split_log: bool
    split: bool
    identify_disk: bool
    id_threshold: float
    preloaded_tosec_index: TosecIndex | None
    preloaded_adfw_index: AdfwIndex | None
    start_time: float
    show_timestamps: bool
    show_wall_time: bool
    run_timings: _RunTimings
    decoded_summaries: list[object]
    backup_index_entries: list[dict[str, object]]


@dataclass(frozen=True)
class _RunDecodeBranchRequest:
    source: FrameSource
    result: object
    input_path: Path
    disk_index: int
    output_root: Path | None
    scan_start: int | None
    scan_stop: int | None
    tracks: int
    verbose: bool
    very_verbose: bool
    verify_amiga_dos: bool
    vbs_mode: str
    block_selection: BlockSelectionMode
    repair: bool
    desperate_repair: bool
    repair_blocks: tuple[str, ...] | None
    row_jitter: int
    y0_jitter: int
    col_jitter: int
    log_errors: bool
    dry_run: bool
    brief: bool
    invocation_options: dict[str, object] | None
    output_format: str
    window_scan: bool
    skip_redundant_repeats: bool
    repair_budget: RepairBudget | None
    split_log: bool
    split: bool
    identify_disk: bool
    id_threshold: float
    preloaded_tosec_index: TosecIndex | None
    preloaded_adfw_index: AdfwIndex | None
    start_time: float
    show_timestamps: bool
    show_wall_time: bool
    run_timings: _RunTimings
    decoded_summaries: list[object]
    backup_index_entries: list[dict[str, object]]
    supplied_cli_options: tuple[str, ...]
    file_backup_option_warning_state: set[str]
    # --restore-backup run: index entries keep the selected backup numbers instead of the running order.
    keep_backup_numbers: bool = False


@dataclass(frozen=True)
class _RunDecodeBranchDeps:
    file_backup_restore_handler: Callable[[int], object | None]
    warn_ignored_file_backup_options: Callable[[object, tuple[str, ...], set[str]], None]
    handle_file_backup_sequence: Callable[..., tuple[int | None, bool, int | None]]
    handle_disk_decode_sequence: Callable[..., tuple[int | None, bool, int | None]]


@dataclass(frozen=True)
class _RunDecodePipelineOptions:
    tracks: int = 160
    verbose: bool = False
    very_verbose: bool = False
    verify_amiga_dos: bool = False
    vbs_mode: str = "auto"
    block_selection: BlockSelectionMode = "vbss"
    scan_start: int | None = None
    scan_stop: int | None = None
    scan_windows: tuple[tuple[int, int], ...] | None = None
    # (start, stop, backup number) of the --restore-backup selection; restored outputs keep these numbers.
    restore_backup_numbers: tuple[tuple[int, int, int], ...] | None = None
    restore_baseline: dict[int, dict | None] | None = None
    repair: bool = True
    desperate_repair: bool = False
    repair_blocks: tuple[str, ...] | None = None
    row_jitter: int = 0
    y0_jitter: int = 0
    col_jitter: int = 0
    restore_count: int | None = None
    split: bool = False
    split_log: bool = False
    log_errors: bool = False
    dry_run: bool = False
    brief: bool = False
    invocation_options: dict[str, object] | None = None
    analysis_bbox_override: tuple[int, int, int, int] | None = None
    output_format: str = "adf"
    detect_vbs3_marker: bool = False
    show_wall_time: bool = False
    window_scan: bool = False
    skip_redundant_repeats: bool = False
    repair_budget: RepairBudget | None = None
    identify_disk: bool = False
    id_threshold: float = _ADFW_LABEL_OVERRIDE_SIMILARITY_THRESHOLD
    use_python_mfm: bool = False
    output_root: Path | None = None
    supplied_cli_options: tuple[str, ...] = ()
    on_summary_tags: Callable[[tuple[str, ...]], None] | None = None
    index_invocation: dict[str, object] | None = None


@dataclass(frozen=True)
class _DecodePipelineFinishRequest:
    rc: int
    input_path: Path
    source: FrameSource
    backup_index_entries: list[dict[str, object]]
    decoded_summaries: list[object]
    dry_run: bool
    output_root: Path | None
    vbs_mode: str
    start_time: float
    brief: bool
    verbose: bool
    very_verbose: bool
    run_timings: _RunTimings
    identify_disk: bool = False
    on_summary_tags: Callable[[tuple[str, ...]], None] | None = None
    restore_baseline: dict[int, dict | None] | None = None
    index_invocation: dict[str, object] | None = None


@dataclass(frozen=True)
class _RunDecodePipelineDeps:
    perf_counter: Callable[[], float]
    preload_identification_indexes: Callable[..., tuple[TosecIndex | None, AdfwIndex | None]]
    load_tosec_index: Callable[..., TosecIndex]
    load_adfw_index: Callable[..., AdfwIndex]
    finish_decode_pipeline: Callable[..., int]
    analyze_sequence_for_pipeline: Callable[..., tuple[object | None, int | None]]
    set_active_checksum_mode: Callable[[str], None]
    set_force_python_mfm: Callable[[bool], bool]
    dispatch_decode_pipeline_branch: Callable[..., tuple[int | None, bool, int | None]]
    paint: Callable[..., str]


def _analyze_sequence_for_pipeline(
    *,
    request: _SequenceAnalysisRequest,
    deps: _SequenceAnalysisDeps,
):
    reporter = deps.make_reporter(
        source=request.source,
        verbose=request.verbose,
        show_timestamps=request.show_timestamps,
        show_wall_time=request.show_wall_time,
        start_time=request.start_time,
        show_progress=not request.brief,
        scan_window=(request.scan_start, request.scan_stop),
    )
    t0_sequence_scan = deps.perf_counter()
    deps.set_active_checksum_mode("auto")
    try:
        result = deps.analyze_sequence(
            source=request.source,
            start=request.next_start,
            stop=request.scan_stop,
            logger=reporter,
            analysis_bbox_override=request.analysis_bbox_override,
            detect_vbs3_marker=request.detect_vbs3_marker,
            allow_start_without_sync=not request.decoded_any,
            allow_weak_data_only_without_sync=not request.decoded_any,
        )
        request.run_timings.sequence_scan += deps.perf_counter() - t0_sequence_scan
        return result, None
    except DecodeCancelled as exc:
        request.run_timings.sequence_scan += deps.perf_counter() - t0_sequence_scan
        print(deps.paint(exc.message, "track"))
        return None, 0
    except ValueError as exc:
        request.run_timings.sequence_scan += deps.perf_counter() - t0_sequence_scan
        if request.continue_on_missing:
            return None, None
        if request.decoded_any:
            return None, 0
        print(deps.paint(f"Error: {exc}", "bad", stream=sys.stderr), file=sys.stderr)
        return None, 1
    finally:
        reporter.close()


def _restore_backup_number(
    result,
    restore_backup_numbers: tuple[tuple[int, int, int], ...] | None,
    default: int,
) -> int:
    """Index number of the restored backup: the selected window holding its first data frame.

    Without a --restore-backup selection the running output number ``default`` is used.
    """
    if not restore_backup_numbers:
        return default
    frame = getattr(result, "first_data_frame", None)
    if not isinstance(frame, int):
        return default
    containing = [number for start, stop, number in restore_backup_numbers if start <= frame <= stop]
    if containing:
        return containing[0]
    earlier = [number for start, _stop, number in restore_backup_numbers if start <= frame]
    return earlier[-1] if earlier else default


def _dispatch_decode_pipeline_branch(
    *,
    request: _RunDecodeBranchRequest,
    deps: _RunDecodeBranchDeps,
) -> tuple[int | None, bool, int | None]:
    entries_before = len(request.backup_index_entries)
    outcome = _dispatch_decode_pipeline_branch_impl(request=request, deps=deps)
    if request.keep_backup_numbers:
        for entry in request.backup_index_entries[entries_before:]:
            entry.setdefault("backup_number", request.disk_index)
    return outcome


def _dispatch_decode_pipeline_branch_impl(
    *,
    request: _RunDecodeBranchRequest,
    deps: _RunDecodeBranchDeps,
) -> tuple[int | None, bool, int | None]:
    type_code = request.result.header.parsed.type_code
    file_backup_restore = deps.file_backup_restore_handler(type_code)
    if file_backup_restore is not None:
        deps.warn_ignored_file_backup_options(
            request.result,
            request.supplied_cli_options,
            request.file_backup_option_warning_state,
        )
        return deps.handle_file_backup_sequence(
            request=_FileBackupSequenceRequest(
                source=request.source,
                result=request.result,
                input_path=request.input_path,
                disk_index=request.disk_index,
                output_root=request.output_root,
                file_backup_restore=file_backup_restore,
                verbose=request.verbose,
                log_errors=request.log_errors,
                start_time=request.start_time,
                show_timestamps=request.show_timestamps,
                show_wall_time=request.show_wall_time,
                dry_run=request.dry_run,
                split=request.split,
                run_timings=request.run_timings,
                decoded_summaries=request.decoded_summaries,
                backup_index_entries=request.backup_index_entries,
                invocation_options=request.invocation_options,
                split_log=request.split_log,
                repair_options=BlockRepairOptions(
                    methods=(
                        normalize_repair_block_options(request.repair_blocks) & BlockRepairOptions().methods
                        if request.repair
                        else normalize_repair_block_options(request.repair_blocks) & {"sync", "number"}
                    ),
                    max_sources=(request.repair_budget or RepairBudget()).max_candidates_per_block,
                    max_combinations=(request.repair_budget or RepairBudget()).max_combinations,
                ),
                ignored_repair_methods=(
                    tuple(sorted(normalize_repair_block_options(request.repair_blocks) - BlockRepairOptions().methods))
                    if request.repair_blocks is not None
                    else ()
                ),
                jitter_options=FileSamplingJitter(request.row_jitter, request.y0_jitter, request.col_jitter),
            ),
        )
    return deps.handle_disk_decode_sequence(
        request=_DiskDecodeSequenceRequest(
            source=request.source,
            result=request.result,
            input_path=request.input_path,
            disk_index=request.disk_index,
            output_root=request.output_root,
            scan_start=request.scan_start,
            scan_stop=request.scan_stop,
            tracks=request.tracks,
            verbose=request.verbose,
            very_verbose=request.very_verbose,
            verify_amiga_dos=request.verify_amiga_dos,
            vbs_mode=request.vbs_mode,
            block_selection=request.block_selection,
            repair=request.repair,
            desperate_repair=request.desperate_repair,
            repair_blocks=request.repair_blocks,
            row_jitter=request.row_jitter,
            y0_jitter=request.y0_jitter,
            col_jitter=request.col_jitter,
            log_errors=request.log_errors,
            dry_run=request.dry_run,
            brief=request.brief,
            invocation_options=request.invocation_options,
            output_format=request.output_format,
            window_scan=request.window_scan,
            skip_redundant_repeats=request.skip_redundant_repeats,
            repair_budget=request.repair_budget,
            split_log=request.split_log,
            split=request.split,
            identify_disk=request.identify_disk,
            id_threshold=request.id_threshold,
            preloaded_tosec_index=request.preloaded_tosec_index,
            preloaded_adfw_index=request.preloaded_adfw_index,
            start_time=request.start_time,
            show_timestamps=request.show_timestamps,
            show_wall_time=request.show_wall_time,
            run_timings=request.run_timings,
            decoded_summaries=request.decoded_summaries,
            backup_index_entries=request.backup_index_entries,
        ),
    )


def _scan_bounds_for_next_sequence(
    next_start: int | None,
    scan_stop: int | None,
    scan_windows: tuple[tuple[int, int], ...] | None,
) -> tuple[int | None, int | None, bool]:
    """Start and stop frame for the next sequence scan; ``True`` once every restore window is exhausted.

    Without restore windows the whole ``scan_stop`` range is scanned. With windows the scan jumps over the gaps
    between the selected backups and stops at the end of the window it is in.
    """
    if not scan_windows:
        return next_start, scan_stop, False
    for window_start, window_stop in scan_windows:
        if next_start is None or next_start <= window_stop:
            start = window_start if next_start is None else max(next_start, window_start)
            return start, window_stop, False
    return next_start, scan_stop, True


def _analyze_in_scan_windows(
    analyze_sequence_for_pipeline: Callable[..., tuple[object | None, int | None]],
    request: _SequenceAnalysisRequest,
    *,
    default_scan_stop: int | None,
    scan_windows: tuple[tuple[int, int], ...] | None,
) -> tuple[object | None, int | None, int | None, int | None]:
    """Analyze the next sequence, moving to the next restore window when the current one has no more backups.

    Returns ``(result, finish_rc, next_start, scan_stop)``; ``finish_rc == -1`` means every window was scanned.
    """
    next_start = request.next_start
    while True:
        next_start, scan_stop, windows_done = _scan_bounds_for_next_sequence(
            next_start, default_scan_stop, scan_windows
        )
        if windows_done or (scan_stop is not None and next_start is not None and next_start > scan_stop):
            return None, -1, next_start, scan_stop
        later_window = bool(scan_windows) and scan_stop is not None and scan_windows[-1][0] > scan_stop
        result, finish_rc = analyze_sequence_for_pipeline(
            request=replace(request, next_start=next_start, scan_stop=scan_stop, continue_on_missing=later_window)
        )
        if result is None and finish_rc is None and scan_stop is not None:
            next_start = scan_stop + 1
            continue
        return result, finish_rc, next_start, scan_stop


def _run_decode_pipeline(
    source: FrameSource,
    input_path: Path,
    *,
    options: _RunDecodePipelineOptions | None = None,
    deps: _RunDecodePipelineDeps,
) -> int:
    run_options = _RunDecodePipelineOptions() if options is None else options
    tracks = run_options.tracks
    verbose = run_options.verbose
    very_verbose = run_options.very_verbose
    verify_amiga_dos = run_options.verify_amiga_dos
    vbs_mode = run_options.vbs_mode
    block_selection = run_options.block_selection
    scan_start = run_options.scan_start
    repair = run_options.repair
    desperate_repair = run_options.desperate_repair
    repair_blocks = run_options.repair_blocks
    row_jitter = run_options.row_jitter
    y0_jitter = run_options.y0_jitter
    col_jitter = run_options.col_jitter
    restore_count = run_options.restore_count
    split = run_options.split
    split_log = run_options.split_log
    log_errors = run_options.log_errors
    dry_run = run_options.dry_run
    brief = run_options.brief
    invocation_options = run_options.invocation_options
    analysis_bbox_override = run_options.analysis_bbox_override
    output_format = run_options.output_format
    detect_vbs3_marker = run_options.detect_vbs3_marker
    show_wall_time = run_options.show_wall_time
    window_scan = run_options.window_scan
    skip_redundant_repeats = run_options.skip_redundant_repeats
    repair_budget = run_options.repair_budget
    identify_disk = run_options.identify_disk
    id_threshold = run_options.id_threshold
    use_python_mfm = run_options.use_python_mfm
    output_root = run_options.output_root
    start_time = deps.perf_counter()
    show_timestamps = isinstance(source, VideoFileSource)
    next_start: int | None = scan_start
    decoded_any = False
    disk_index = 1
    restored_count = 0
    run_timings = _RunTimings()
    decoded_summaries: list[object] = []
    backup_index_entries: list[dict[str, object]] = []
    file_backup_option_warning_state: set[str] = set()

    preloaded_tosec_index, preloaded_adfw_index = deps.preload_identification_indexes(
        identify_disk=identify_disk,
        brief=brief,
        preload_adfw=True,
        stream=sys.stdout,
        load_tosec_index=deps.load_tosec_index,
        load_adfw_index=deps.load_adfw_index,
    )

    def finish(rc: int) -> int:
        return deps.finish_decode_pipeline(
            request=_DecodePipelineFinishRequest(
                rc=rc,
                input_path=input_path,
                source=source,
                backup_index_entries=backup_index_entries,
                decoded_summaries=decoded_summaries,
                dry_run=dry_run,
                output_root=output_root,
                vbs_mode=vbs_mode,
                start_time=start_time,
                brief=brief,
                verbose=verbose,
                very_verbose=very_verbose,
                run_timings=run_timings,
                identify_disk=identify_disk,
                on_summary_tags=run_options.on_summary_tags,
                restore_baseline=run_options.restore_baseline,
                index_invocation=run_options.index_invocation,
            ),
        )

    try:
        while True:
            consumed_output_index = False
            result, finish_rc, next_start, scan_stop = _analyze_in_scan_windows(
                deps.analyze_sequence_for_pipeline,
                _SequenceAnalysisRequest(
                    source=source,
                    next_start=next_start,
                    scan_stop=run_options.scan_stop,
                    verbose=verbose,
                    show_timestamps=show_timestamps,
                    show_wall_time=show_wall_time,
                    start_time=start_time,
                    brief=brief,
                    scan_start=scan_start,
                    analysis_bbox_override=analysis_bbox_override,
                    detect_vbs3_marker=detect_vbs3_marker,
                    decoded_any=decoded_any,
                    run_timings=run_timings,
                ),
                default_scan_stop=run_options.scan_stop,
                scan_windows=run_options.scan_windows,
            )
            if finish_rc is not None:
                return finish((0 if decoded_any else 1) if finish_rc == -1 else finish_rc)

            run_timings.sequences += 1

            deps.set_active_checksum_mode(vbs_mode)
            previous_force_python_mfm = deps.set_force_python_mfm(use_python_mfm)
            try:
                next_start, branch_decoded_any, finish_rc = deps.dispatch_decode_pipeline_branch(
                    request=_RunDecodeBranchRequest(
                        source=source,
                        result=result,
                        input_path=input_path,
                        disk_index=_restore_backup_number(result, run_options.restore_backup_numbers, disk_index),
                        output_root=output_root,
                        scan_start=scan_start,
                        scan_stop=scan_stop,
                        tracks=tracks,
                        verbose=verbose,
                        very_verbose=very_verbose,
                        verify_amiga_dos=verify_amiga_dos,
                        vbs_mode=vbs_mode,
                        block_selection=block_selection,
                        repair=repair,
                        desperate_repair=desperate_repair,
                        repair_blocks=repair_blocks,
                        row_jitter=row_jitter,
                        y0_jitter=y0_jitter,
                        col_jitter=col_jitter,
                        log_errors=log_errors,
                        dry_run=dry_run,
                        brief=brief,
                        invocation_options=invocation_options,
                        output_format=output_format,
                        window_scan=window_scan,
                        skip_redundant_repeats=skip_redundant_repeats,
                        repair_budget=repair_budget,
                        split_log=split_log,
                        split=split,
                        identify_disk=identify_disk,
                        id_threshold=id_threshold,
                        preloaded_tosec_index=preloaded_tosec_index,
                        preloaded_adfw_index=preloaded_adfw_index,
                        start_time=start_time,
                        show_timestamps=show_timestamps,
                        show_wall_time=show_wall_time,
                        run_timings=run_timings,
                        decoded_summaries=decoded_summaries,
                        backup_index_entries=backup_index_entries,
                        supplied_cli_options=run_options.supplied_cli_options,
                        file_backup_option_warning_state=file_backup_option_warning_state,
                        keep_backup_numbers=bool(run_options.restore_backup_numbers),
                    ),
                )
            finally:
                deps.set_force_python_mfm(previous_force_python_mfm)
            decoded_any = decoded_any or branch_decoded_any
            consumed_output_index = branch_decoded_any
            if finish_rc is not None:
                if finish_rc == 1 and not branch_decoded_any and decoded_any:
                    return finish(0)
                return finish(finish_rc)
            if next_start is None:
                return finish(0 if decoded_any else 1)
            decoded_any = True
            if consumed_output_index:
                restored_count += 1
                if restore_count is not None and restored_count >= restore_count:
                    return finish(0)
                disk_index += 1
    except Exception as exc:
        print(
            deps.paint(
                "Fatal decode error; writing partial summary and backup index before exit.",
                "bad",
                stream=sys.stderr,
            ),
            file=sys.stderr,
        )
        traceback.print_exception(type(exc), exc, exc.__traceback__, file=sys.stderr)
        return finish(1)
