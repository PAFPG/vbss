from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterator, MutableMapping, Sequence
from dataclasses import dataclass, replace

from . import constants as _constants
from ._backup_boundary import BackupBoundarySource
from ._decode_types import _TrackDecodeResult
from ._track_decode import _TrackDecodePhase1Config, _TrackDecodePhase1Deps
from .png_input import FrameSource


class _BoundedGrayFrameCache(MutableMapping[int, object]):
    def __init__(self, max_size: int) -> None:
        self._max_size = max(1, max_size)
        self._items: OrderedDict[int, object] = OrderedDict()

    def __getitem__(self, key: int) -> object:
        value = self._items.pop(key)
        self._items[key] = value
        return value

    def __setitem__(self, key: int, value: object) -> None:
        if key in self._items:
            self._items.pop(key)
        self._items[key] = value
        while len(self._items) > self._max_size:
            self._items.popitem(last=False)

    def __delitem__(self, key: int) -> None:
        del self._items[key]

    def __iter__(self) -> Iterator[int]:
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)


def _phase1_gray_cache_size(track_tasks: Sequence[tuple[int, int]]) -> int:
    fallback_stride = _constants.FRAMES_PER_TRACK * _constants.TRACK_REPEAT_COUNT
    positive_gaps = [
        next_start - current_start
        for (_current_track, current_start), (_next_track, next_start) in zip(
            track_tasks,
            track_tasks[1:],
            strict=False,
        )
        if next_start > current_start
    ]
    track_stride = max(positive_gaps, default=fallback_stride)
    return track_stride * 8


@dataclass(frozen=True)
class _Phase1SamplingDeps:
    decode_phase1_track: Callable[..., tuple[_TrackDecodeResult, int | None, object | None, int | None]]
    resolve_auto_checksum_mode_for_blocks: Callable[..., str]
    set_active_checksum_mode: Callable[[str], None]
    resolve_next_track_start: Callable[..., int | None] | None = None


def _resolve_track_start_from_result(
    track_result: _TrackDecodeResult,
    *,
    fallback_start: int,
) -> int:
    if not track_result.frame_reports:
        return fallback_start
    return max(frame_report.frame_number for frame_report in track_result.frame_reports) + 1


def _collect_phase1_track_tasks(
    source: FrameSource,
    *,
    adf_track_count: int,
    first_data_frame: int,
    track_stride: int,
) -> list[tuple[int, int]]:
    # Nominal starts (first_data_frame + track_index * track_stride) are only a
    # fallback: the streaming driver replaces each with the real cursor position
    # (carry_track_start) derived from the previous track's sharp boundary. Real
    # per-track advance is often shorter than track_stride (frame drops, and for
    # interlaced sources the fields pack tighter than the nominal stride), so the
    # nominal start of the last few tracks can overshoot the available window even
    # though their real frames are present. Emit exactly adf_track_count tasks and
    # clamp overshooting nominal starts to the last frame that still has a decode
    # window, so no real track is dropped from the schedule.
    track_tasks: list[tuple[int, int]] = []
    last_windowed_start: int | None = None
    for track_index in range(adf_track_count):
        start_frame = first_data_frame + track_index * track_stride
        has_full_window = source.has_frame(start_frame) and source.has_frame(start_frame + track_stride - 1)
        if has_full_window:
            last_windowed_start = start_frame
            track_tasks.append((track_index, start_frame))
            continue
        # start_frame overshoots the window. Fall back to the last known good
        # start (the driver's carry will refine it); if none exists yet, stop.
        if last_windowed_start is None:
            partial_start_frame = start_frame - max(1, track_stride // 3)
            if track_index == adf_track_count - 1 and source.has_frame(partial_start_frame):
                track_tasks.append((track_index, partial_start_frame))
            break
        track_tasks.append((track_index, last_windowed_start))
    return track_tasks


def _iter_phase1_track_results(
    source: FrameSource,
    track_tasks: Sequence[tuple[int, int]],
    *,
    vbs_mode: str,
    effective_vbs_mode: str,
    top_white_marker_detected: bool,
    phase1_config: _TrackDecodePhase1Config,
    phase1_deps: _TrackDecodePhase1Deps,
    deps: _Phase1SamplingDeps,
) -> Iterator[tuple[_TrackDecodeResult, str]]:
    if not track_tasks:
        return

    source = BackupBoundarySource(source, track_tasks[0][1])
    seen_track_nrs: set[int] = set()

    def _config_for_mode(mode: str) -> _TrackDecodePhase1Config:
        _ = mode
        if not getattr(phase1_config, "force_phase1_window_scan", False):
            return phase1_config
        return replace(phase1_config, avoid_track_nrs=tuple(sorted(seen_track_nrs)))

    def _record_seen_track(result: _TrackDecodeResult) -> None:
        if result.detected_track_nr is not None:
            seen_track_nrs.add(result.detected_track_nr)

    carry_top: int | None = None
    current_vbs_mode = effective_vbs_mode
    previous_result: _TrackDecodeResult | None = None
    carry_decoded_frame: object | None = None
    carry_track_start: int | None = None
    frame_decode_cache: dict[object, object] = {}
    gray_frame_cache = _BoundedGrayFrameCache(max_size=_phase1_gray_cache_size(track_tasks))

    if vbs_mode == "auto" and track_tasks:
        first_track_index, first_track_start = track_tasks[0]
        first_result, _, _, _ = deps.decode_phase1_track(
            source,
            first_track_index,
            first_track_start,
            carry_override_top=None,
            carry_decoded_frame=None,
            frame_decode_cache=frame_decode_cache,
            gray_frame_cache=gray_frame_cache,
            config=phase1_config,
            deps=phase1_deps,
        )
        current_vbs_mode = deps.resolve_auto_checksum_mode_for_blocks(
            first_result.blocks,
            top_white_marker_detected=top_white_marker_detected,
        )
        deps.set_active_checksum_mode(current_vbs_mode)
        frame_decode_cache = {}
        gray_frame_cache = _BoundedGrayFrameCache(max_size=_phase1_gray_cache_size(track_tasks))
        first_result, carry_top, carry_decoded_frame, carry_track_start = deps.decode_phase1_track(
            source,
            first_track_index,
            first_track_start,
            carry_override_top=None,
            carry_decoded_frame=None,
            frame_decode_cache=frame_decode_cache,
            gray_frame_cache=gray_frame_cache,
            config=_config_for_mode(current_vbs_mode),
            deps=phase1_deps,
        )
        _record_seen_track(first_result)
        yield first_result, current_vbs_mode
        previous_result = first_result
    else:
        deps.set_active_checksum_mode(current_vbs_mode)

    for task_index, (track_index, task_start) in enumerate(track_tasks):
        if previous_result is None and task_index == 0 and vbs_mode != "auto":
            track_start = task_start
        elif task_index == 0:
            continue
        else:
            track_start = task_start
            if carry_track_start is not None:
                track_start = carry_track_start
            elif previous_result is not None:
                resolved_track_start = _resolve_track_start_from_result(previous_result, fallback_start=task_start)
                track_start = min(task_start, resolved_track_start)
                if deps.resolve_next_track_start is not None and track_start == resolved_track_start:
                    resolved_track_start = deps.resolve_next_track_start(
                        source,
                        previous_result,
                        fallback_start=track_start,
                    )
                    # A None result only means the forward walk hit signal loss /
                    # end-of-window while resolving THIS track's start. Fall back to
                    # the task's nominal start instead of abandoning every remaining
                    # track — otherwise a single missing/sync frame near the tail
                    # (e.g. T78.0/T79.x) drops the rest of the disk.
                    if resolved_track_start is not None:
                        track_start = resolved_track_start

        track_config = _config_for_mode(current_vbs_mode)

        track_result, carry_top, carry_decoded_frame, carry_track_start = deps.decode_phase1_track(
            source,
            track_index,
            track_start,
            carry_override_top=carry_top,
            carry_decoded_frame=carry_decoded_frame,
            frame_decode_cache=frame_decode_cache,
            gray_frame_cache=gray_frame_cache,
            config=track_config,
            deps=phase1_deps,
        )
        _record_seen_track(track_result)
        yield track_result, current_vbs_mode
        previous_result = track_result
