from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace

from ._backup_boundary import NewBackupDetected
from ._cancellation import DecodeCancelled
from ._cli_phase1_sampling import _Phase1SamplingDeps
from ._decode_types import (
    _DiskPhaseTimings,
    _FrameErrorSummary,
    _HybridWindowReport,
    _TrackDecodeResult,
)
from ._phase1_vbs_dump import _build_phase1_track_dump, _Phase1TrackDumpBuildContext
from ._sequence_reporters import _BriefRecoveryProgressReporter
from ._track_decode import _TrackDecodePhase1Config, _TrackDecodePhase1Deps
from .block_decode import DecodedBlock
from .constants import BLOCKS_PER_TRACK
from .floppy_restore import BlockSelectionMode
from .png_input import FrameSource
from .vbs_dump import VbsTrackDump


@dataclass(frozen=True)
class _Phase1SamplingRequest:
    source: FrameSource
    track_tasks: list[object]
    vbs_mode: str
    top_white_marker_detected: bool
    phase1_config: _TrackDecodePhase1Config
    phase1_deps: _TrackDecodePhase1Deps
    phase1_sampling_deps: _Phase1SamplingDeps
    track_stride: int
    sync_kind_cache: dict[int, str | None]
    recovery_progress: _BriefRecoveryProgressReporter | None
    required_track_nrs: set[int]
    block_selection: BlockSelectionMode
    show_timestamps: bool
    show_wall_time: bool
    brief: bool
    wall_start_time: float
    requested_track_count: int
    adf_track_count: int
    expected_next_track: Callable[[int], int | None]


@dataclass
class _Phase1SamplingState:
    effective_vbs_mode: str
    interrupted_frame: int | None
    last_frame: int
    frame_error_summaries: list[_FrameErrorSummary]
    timings: _DiskPhaseTimings
    vbs_track_dumps: list[VbsTrackDump]
    seen_required_track_nrs: set[int]
    last_required_track_nr: int | None
    contiguous_required_track_run: int
    total_vbs_present: int
    total_vbs_missing: int
    total_selected_sum_checksum: int
    total_selected_crc8_checksum: int
    hybrid_windows: list[_HybridWindowReport]
    extra_candidate_blocks_by_track_nr: dict[int, list[DecodedBlock]]
    extra_track_candidate_dumps: list[VbsTrackDump]
    required_track_dump_index_by_nr: dict[int, int] = field(default_factory=dict)
    required_track_quality_by_nr: dict[int, tuple[int, ...]] = field(default_factory=dict)
    required_track_metrics_by_nr: dict[int, tuple[int, int, int, int]] = field(default_factory=dict)
    cancelled_by_user: bool = False


@dataclass(frozen=True)
class _Phase1TrackReportDeps:
    perf_counter: Callable[[], float]
    frame_prefix: Callable[..., str]
    paint: Callable[..., str]
    format_track_label: Callable[[int], str]


@dataclass(frozen=True)
class _Phase1DiskSamplingDeps:
    iter_phase1_track_results: Callable[..., object]
    find_error_sync_frame_in_window: Callable[..., int | None]
    select_best_track_blocks: Callable[..., object]
    infer_track_block_layout: Callable[..., object]
    canonicalize_vbs_slot_errors: Callable[..., object]
    describe_track_block_selection: Callable[..., object]
    report: _Phase1TrackReportDeps


@dataclass(frozen=True)
class _EmptyPhase1TrackRequest:
    source: FrameSource
    track_result: _TrackDecodeResult
    track_stride: int
    sync_kind_cache: dict[int, str | None]
    interrupted_frame: int | None
    last_frame: int
    recovery_progress: _BriefRecoveryProgressReporter | None
    seen_required_track_nrs: set[int]
    requested_track_count: int
    adf_track_count: int


def _phase1_track_crc_stats(blocks: tuple[DecodedBlock, ...]) -> tuple[int, int, int, int]:
    candidate_blocks = tuple(
        block
        for block in blocks
        if block.normalized_header_is_expected and 0 <= block.normalized_block_number < BLOCKS_PER_TRACK
    )
    decoded_count = len(candidate_blocks)
    crc_ok_count = sum(1 for block in candidate_blocks if block.normalized_checksum_matches)
    crc_bad_count = decoded_count - crc_ok_count
    coverage_count = len(
        {block.normalized_block_number for block in candidate_blocks if block.normalized_checksum_matches}
    )
    return decoded_count, crc_ok_count, crc_bad_count, coverage_count


def _phase1_track_quality_key(track_result: _TrackDecodeResult) -> tuple[int, ...]:
    decoded_count, crc_ok_count, crc_bad_count, coverage_count = _phase1_track_crc_stats(track_result.blocks)
    return (
        coverage_count,
        track_result.present_block_count,
        crc_ok_count,
        -crc_bad_count,
        -track_result.selected_bad_checksum,
        -track_result.raw_bad_checksum,
        decoded_count,
        len(track_result.frame_reports),
        -track_result.start_frame,
    )


def _upsert_required_phase1_track_dump(
    state: _Phase1SamplingState,
    *,
    track_nr: int,
    track_result: _TrackDecodeResult,
    track_dump: VbsTrackDump,
) -> str:
    quality_key = _phase1_track_quality_key(track_result)
    previous_quality_key = state.required_track_quality_by_nr.get(track_nr)
    if previous_quality_key is not None and quality_key <= previous_quality_key:
        return "skip"

    previous_metrics = state.required_track_metrics_by_nr.get(track_nr)
    if previous_metrics is not None:
        old_present, old_missing, old_sum, old_crc8 = previous_metrics
        state.total_vbs_present -= old_present
        state.total_vbs_missing -= old_missing
        state.total_selected_sum_checksum -= old_sum
        state.total_selected_crc8_checksum -= old_crc8
        state.vbs_track_dumps[state.required_track_dump_index_by_nr[track_nr]] = track_dump
        action = "replace"
    else:
        state.required_track_dump_index_by_nr[track_nr] = len(state.vbs_track_dumps)
        state.vbs_track_dumps.append(track_dump)
        action = "new"

    state.required_track_quality_by_nr[track_nr] = quality_key
    state.required_track_metrics_by_nr[track_nr] = (
        track_result.present_block_count,
        track_result.missing_block_count,
        track_result.selected_sum_checksum,
        track_result.selected_crc8_checksum,
    )
    state.total_vbs_present += track_result.present_block_count
    state.total_vbs_missing += track_result.missing_block_count
    state.total_selected_sum_checksum += track_result.selected_sum_checksum
    state.total_selected_crc8_checksum += track_result.selected_crc8_checksum
    return action


def _should_stop_after_terminal_empty_tail(
    track_result: _TrackDecodeResult,
    *,
    interrupted_frame: int | None,
    seen_required_track_nrs: set[int],
    requested_track_count: int,
    adf_track_count: int,
) -> bool:
    if interrupted_frame is not None or track_result.present_block_count != 0:
        return False
    if requested_track_count != adf_track_count or track_result.detected_track_nr is not None:
        return False
    if track_result.track_index != adf_track_count - 1 or not seen_required_track_nrs:
        return False
    if max(seen_required_track_nrs) != adf_track_count - 2:
        return False
    return len({track_nr % 2 for track_nr in seen_required_track_nrs}) == 1


def _handle_empty_phase1_track_result(
    request: _EmptyPhase1TrackRequest,
    *,
    find_error_sync_frame_in_window: Callable[..., int | None],
) -> tuple[int | None, int, bool]:
    if request.interrupted_frame is not None or request.track_result.present_block_count != 0:
        return request.interrupted_frame, request.last_frame, False

    if _should_stop_after_terminal_empty_tail(
        request.track_result,
        interrupted_frame=request.interrupted_frame,
        seen_required_track_nrs=request.seen_required_track_nrs,
        requested_track_count=request.requested_track_count,
        adf_track_count=request.adf_track_count,
    ):
        return request.interrupted_frame, request.last_frame, True

    interrupted_frame = find_error_sync_frame_in_window(
        request.source,
        request.track_result.start_frame,
        request.track_stride,
        request.sync_kind_cache,
    )
    if interrupted_frame is not None:
        if request.recovery_progress is not None:
            request.recovery_progress.close()
        print("Backup has been interrupted, stopping.")
        return interrupted_frame, interrupted_frame, True

    return interrupted_frame, request.last_frame, False


def _phase1_last_frame(track_result: _TrackDecodeResult, *, track_stride: int) -> int:
    if track_result.frame_reports:
        return max(frame_report.frame_number for frame_report in track_result.frame_reports)
    return track_result.start_frame + track_stride - 1


def _phase1_track_nr(track_result: _TrackDecodeResult) -> int:
    return track_result.detected_track_nr if track_result.detected_track_nr is not None else track_result.track_index


def _print_phase1_track_stats(
    source: FrameSource,
    track_result: _TrackDecodeResult,
    *,
    track_nr: int,
    wall_start_time: float,
    show_timestamps: bool,
    show_wall_time: bool,
    brief: bool,
    deps: _Phase1TrackReportDeps,
) -> None:
    decoded_count, crc_ok_count, crc_bad_count, coverage_count = _phase1_track_crc_stats(track_result.blocks)
    elapsed = deps.perf_counter() - wall_start_time
    prefix = deps.frame_prefix(
        source,
        track_result.start_frame,
        show_timestamps=show_timestamps,
        wall_elapsed=elapsed,
        show_wall_time=show_wall_time,
    )
    track_label = deps.paint(deps.format_track_label(track_nr), "track")
    vbs_slots_value = deps.paint(str(decoded_count), "ok")
    crc_ok_value = deps.paint(str(crc_ok_count), "ok" if crc_bad_count == 0 else "track")
    crc_total_value = deps.paint(str(decoded_count), "ok" if crc_bad_count == 0 else "bad")
    coverage_value = deps.paint(
        f"{coverage_count}/{BLOCKS_PER_TRACK}",
        "ok" if coverage_count == BLOCKS_PER_TRACK else "bad",
    )
    if not brief:
        print(
            f"{prefix} {track_label}: VBS Slots: {vbs_slots_value} | "
            f"CRC: {crc_ok_value}/{crc_total_value} | Blocks: {coverage_value}"
        )


def _update_phase1_track_progress(
    *,
    track_nr: int,
    detected_track_nr: int | None,
    seen_required_track_nrs: set[int],
    last_required_track_nr: int | None,
    contiguous_required_track_run: int,
    requested_track_count: int,
    adf_track_count: int,
    recovery_progress: _BriefRecoveryProgressReporter | None,
    expected_next_track: Callable[[int], int | None],
) -> tuple[int, int | None, bool]:
    seen_required_track_nrs.add(track_nr)
    if last_required_track_nr is not None and track_nr == expected_next_track(last_required_track_nr):
        contiguous_required_track_run += 1
    else:
        contiguous_required_track_run = 1
    last_required_track_nr = track_nr

    if recovery_progress is not None:
        recovery_progress.update(len(seen_required_track_nrs), requested_track_count)

    should_stop = len(seen_required_track_nrs) >= requested_track_count or (
        requested_track_count == adf_track_count
        and detected_track_nr is not None
        and contiguous_required_track_run >= 2
        and expected_next_track(track_nr) is None
    )
    return contiguous_required_track_run, last_required_track_nr, should_stop


def _close_recovery_progress(recovery_progress: _BriefRecoveryProgressReporter | None) -> None:
    if recovery_progress is not None:
        recovery_progress.close()


def _print_phase1_sampling_finished(
    source: FrameSource,
    *,
    last_frame: int,
    wall_start_time: float,
    show_timestamps: bool,
    show_wall_time: bool,
    brief: bool,
    deps: _Phase1TrackReportDeps,
) -> None:
    if brief:
        return
    prefix = deps.frame_prefix(
        source,
        last_frame,
        show_timestamps=show_timestamps,
        wall_elapsed=deps.perf_counter() - wall_start_time,
        show_wall_time=show_wall_time,
    )
    prefix_text = f"{prefix} " if prefix else ""
    print(f"{prefix_text}{deps.paint('Sampling VBS Blocks from video finished', 'track')}")


def _append_extra_track_candidate_blocks(
    track_dumps: list[VbsTrackDump],
    extra_candidate_blocks_by_track_nr: dict[int, list[DecodedBlock]],
) -> list[VbsTrackDump]:
    if not extra_candidate_blocks_by_track_nr:
        return track_dumps

    updated: list[VbsTrackDump] = []
    for track_dump in track_dumps:
        track_nr = track_dump.track_nr
        extras = extra_candidate_blocks_by_track_nr.get(track_nr) if track_nr is not None else None
        if not extras:
            updated.append(track_dump)
            continue
        seen = {
            (block.normalized_block_number, block.normalized_data)
            for block in track_dump.blocks
            if 0 <= block.normalized_block_number < BLOCKS_PER_TRACK
        }
        appended: list[DecodedBlock] = []
        for block in extras:
            if not 0 <= block.normalized_block_number < BLOCKS_PER_TRACK:
                continue
            key = (block.normalized_block_number, block.normalized_data)
            if key in seen:
                continue
            seen.add(key)
            appended.append(block)
        if not appended:
            updated.append(track_dump)
            continue
        updated.append(
            replace(
                track_dump,
                extra_candidate_blocks=track_dump.extra_candidate_blocks + tuple(appended),
            )
        )
    return updated


def _append_missing_extra_track_candidate_dumps(
    track_dumps: list[VbsTrackDump],
    extra_track_candidate_dumps: list[VbsTrackDump],
    required_track_nrs: set[int],
) -> list[VbsTrackDump]:
    if not extra_track_candidate_dumps:
        return track_dumps

    seen_candidates = {(track.track_nr, track.source_track_index, track.start_frame) for track in track_dumps}
    updated = list(track_dumps)
    for track_dump in extra_track_candidate_dumps:
        track_nr = track_dump.track_nr
        candidate_key = (track_dump.track_nr, track_dump.source_track_index, track_dump.start_frame)
        if track_nr is None or track_nr not in required_track_nrs or candidate_key in seen_candidates:
            continue
        seen_candidates.add(candidate_key)
        updated.append(track_dump)
    return updated


def _run_phase1_disk_sampling(
    request: _Phase1SamplingRequest,
    state: _Phase1SamplingState,
    *,
    deps: _Phase1DiskSamplingDeps,
) -> None:
    try:
        for track_result, current_vbs_mode in deps.iter_phase1_track_results(
            request.source,
            request.track_tasks,
            vbs_mode=request.vbs_mode,
            effective_vbs_mode=state.effective_vbs_mode,
            top_white_marker_detected=request.top_white_marker_detected,
            phase1_config=request.phase1_config,
            phase1_deps=request.phase1_deps,
            deps=request.phase1_sampling_deps,
        ):
            state.interrupted_frame, state.last_frame, should_stop = _handle_empty_phase1_track_result(
                _EmptyPhase1TrackRequest(
                    source=request.source,
                    track_result=track_result,
                    track_stride=request.track_stride,
                    sync_kind_cache=request.sync_kind_cache,
                    interrupted_frame=state.interrupted_frame,
                    last_frame=state.last_frame,
                    recovery_progress=request.recovery_progress,
                    seen_required_track_nrs=state.seen_required_track_nrs,
                    requested_track_count=request.requested_track_count,
                    adf_track_count=request.adf_track_count,
                ),
                find_error_sync_frame_in_window=deps.find_error_sync_frame_in_window,
            )
            if should_stop:
                break

            state.last_frame = _phase1_last_frame(track_result, track_stride=request.track_stride)
            state.frame_error_summaries.extend(track_result.frame_error_summaries)
            state.hybrid_windows.extend(track_result.hybrid_windows)
            for track_nr, blocks in track_result.extra_candidate_blocks_by_track_nr.items():
                state.extra_candidate_blocks_by_track_nr.setdefault(track_nr, []).extend(blocks)
            state.timings.load_frame += track_result.t_load
            state.timings.decode_frame_blocks += track_result.t_decode
            state.timings.track_count += 1

            track_nr = _phase1_track_nr(track_result)
            if track_nr not in request.required_track_nrs:
                continue

            track_dump_context = _Phase1TrackDumpBuildContext(
                serialize_selected_blocks_only=False,
                block_selection=request.block_selection,
                select_best_track_blocks=deps.select_best_track_blocks,
                infer_track_block_layout=deps.infer_track_block_layout,
                canonicalize_vbs_slot_errors=deps.canonicalize_vbs_slot_errors,
                describe_track_block_selection=deps.describe_track_block_selection,
            )
            track_dump_result = _build_phase1_track_dump(track_result, context=track_dump_context)
            upsert_action = _upsert_required_phase1_track_dump(
                state,
                track_nr=track_nr,
                track_result=track_result,
                track_dump=track_dump_result.track_dump,
            )
            if upsert_action == "skip":
                continue
            for extra_track_candidate in track_result.extra_track_candidates:
                extra_track_nr = _phase1_track_nr(extra_track_candidate)
                if extra_track_nr in request.required_track_nrs:
                    state.extra_track_candidate_dumps.append(
                        _build_phase1_track_dump(extra_track_candidate, context=track_dump_context).track_dump
                    )
            state.effective_vbs_mode = current_vbs_mode
            track_nr = track_dump_result.track_nr

            _print_phase1_track_stats(
                request.source,
                track_result,
                track_nr=track_nr,
                wall_start_time=request.wall_start_time,
                show_timestamps=request.show_timestamps,
                show_wall_time=request.show_wall_time,
                brief=request.brief,
                deps=deps.report,
            )
            if upsert_action == "new":
                (
                    state.contiguous_required_track_run,
                    state.last_required_track_nr,
                    should_stop,
                ) = _update_phase1_track_progress(
                    track_nr=track_nr,
                    detected_track_nr=track_result.detected_track_nr,
                    seen_required_track_nrs=state.seen_required_track_nrs,
                    last_required_track_nr=state.last_required_track_nr,
                    contiguous_required_track_run=state.contiguous_required_track_run,
                    requested_track_count=request.requested_track_count,
                    adf_track_count=request.adf_track_count,
                    recovery_progress=request.recovery_progress,
                    expected_next_track=request.expected_next_track,
                )
                if should_stop:
                    break
    except NewBackupDetected as exc:
        state.interrupted_frame = exc.frame_number - 1
        state.last_frame = min(state.last_frame, state.interrupted_frame)
        if request.recovery_progress is not None:
            request.recovery_progress.close()
        print("New backup header detected, stopping interrupted backup.")
    except DecodeCancelled as exc:
        state.cancelled_by_user = True
        state.interrupted_frame = exc.frame_number if exc.frame_number is not None else state.last_frame
        print(deps.report.paint(exc.message, "track"))
