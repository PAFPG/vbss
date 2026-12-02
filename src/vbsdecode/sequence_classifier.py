"""Phase-0 VBS sequence classifier.

This module is the new home for the recording-start classifier.  It is
intentionally sequential and deterministic: one frame/field is loaded,
binarized, probed, and consumed by one explicit state machine before the next
frame is considered.

Implementation policy for this module:

* no parallel frame classification;
* no ``--new-engine`` compatibility path;
* no ``--salvage`` fallback path;
* no capture-specific hardcoded active bboxes such as ``EMULATOR_ACTIVE_BBOX``;
* start-in-the-middle/data-only recordings are a first-class outcome.

"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import numpy as np

from ._cancellation import raise_if_cancelled
from .amigados_verify import normalize_disk_label
from .frame_classifier import (
    FrameKind,
    probe_sync_full_frame,
)
from .header_decode import HeaderFrameDetection, header_marker_gate_from_source
from .sync_scan import (
    _classify_sync_kind,
    derive_analysis_bbox_from_array,
    detect_fast_data_anchor_xs_from_array,
    detect_fast_sync_from_array,
    detect_fast_sync_from_mask,
)

if TYPE_CHECKING:
    from .png_input import FrameSource
    from .sequence_analysis import DataDecodeAlignment, SequenceAnalysisResult


ProgressCallback = Callable[[int, int, int, str], None]
EventCallback = Callable[[int, str], None]


class SequenceClassifierLogger(Protocol):
    """Optional structured logger accepted by the phase-0 scanner."""

    def progress(self, frame_nr: int, current_index: int, total_frames: int, frame_name: str) -> None:
        """Report scan progress for one frame/field."""

    def event(self, frame_nr: int, message: str) -> None:
        """Report verbose diagnostic information."""

    def info(self, frame_nr: int, message: str) -> None:
        """Report always-visible phase transitions."""

    def header_found(self, frame_nr: int, detection: HeaderFrameDetection) -> None:
        """Report a decoded backup header."""


class ScanPhase(str, Enum):
    """Top-level states of the sequential phase-0 scanner."""

    SEEK_FIRSTBLOCK_OR_TRACK_SYNC = "seek_firstblock_or_track_sync"
    SEEK_HEADER = "seek_header"
    SEEK_POST_HEADER_TRACKSYNC = "seek_post_header_tracksync"
    SEEK_DATA_START = "seek_data_start"
    SEEK_DATA_ONLY_START = "seek_data_only_start"
    DONE = "done"


class SequenceOutcome(str, Enum):
    """Explicit result category returned by the scanner."""

    FULL_SEQUENCE = "full_sequence"
    HEADER_FIRST = "header_first"
    DATA_ONLY = "data_only"
    HEADERLESS_AFTER_SYNC = "headerless_after_sync"
    INTERRUPTED = "interrupted"
    NOT_FOUND = "not_found"


class SyncKind(str, Enum):
    """Sync marker kinds that are semantically meaningful to the scanner."""

    FIRSTBLOCK = "firstblock"
    BACKUP = "backup"
    TRACK = "track"
    ERROR = "error"
    UNKNOWN_SYNC = "unknown_sync"


@dataclass(frozen=True)
class ObservedGeometry:
    """Content-derived geometry for one locked VBS frame layout.

    ``content_bbox`` is measured directly from white pixels in the current
    frame.  ``analysis_bbox`` is the normalized decoder bbox derived from sync
    or header anchors.  No field may be populated from capture-specific magic
    constants.
    """

    content_bbox: tuple[int, int, int, int]
    analysis_bbox: tuple[int, int, int, int]
    anchor_xs: tuple[int, int, int, int] | None
    row_offset: int | None = None


@dataclass(frozen=True)
class FrameProbe:
    """Cheap one-frame classification result used by the state machine."""

    frame_nr: int
    frame_label: str
    kind: FrameKind
    sync_kind: SyncKind | None
    content_bbox: tuple[int, int, int, int] | None
    analysis_bbox: tuple[int, int, int, int] | None = None
    header: HeaderFrameDetection | None = None
    row_offset: int | None = None
    present_blocks: int = 0
    checksum_blocks: int = 0
    # (analysis_bbox, anchor_xs) the header marker gate already passed with, so the header phase does not rerun it.
    header_gate_geometry: tuple[tuple[int, int, int, int], tuple[int, int, int, int] | None] | None = None


@dataclass(frozen=True)
class SyncRun:
    """Contiguous observed sync phase."""

    frames: tuple[int, ...]
    kinds: tuple[SyncKind, ...]
    geometry: ObservedGeometry | None


@dataclass(frozen=True)
class DataStartCandidate:
    """Candidate first data frame before optional decode-alignment refinement."""

    frame_nr: int
    row_offset: int | None
    present_blocks: int
    checksum_blocks: int
    kind: FrameKind = FrameKind.UNKNOWN


@dataclass(frozen=True)
class SequenceScanDraft:
    """Intermediate scanner result before conversion to ``SequenceAnalysisResult``."""

    video_dir: Path
    outcome: SequenceOutcome
    sync_run: SyncRun | None
    header: HeaderFrameDetection | None
    data_sync_frames: tuple[int, ...]
    first_data_frame: int | None
    data_decode: DataDecodeAlignment | None
    top_white_marker_shift: int = 0
    interrupted_frame: int | None = None


@dataclass(frozen=True)
class SequenceScanConfig:
    """Configuration for the sequential classifier.

    The defaults are intentionally small and explicit.  Any future widening of
    scan windows or decode probes should be visible here rather than hidden in
    helper-specific fallback code.
    """

    header_lookahead: int = 8
    stop_after_header: bool = False
    detect_vbs3_marker: bool = False
    require_interlaced_data_debounce: bool = True


class _SingleFrameGrayCache:
    """Wraps a FrameSource to cache the most-recently loaded gray frame.

    Each iteration of ``scan_sequence_start`` may call ``source.load_gray(n)``
    up to four times for the same frame number (initial probe, gray_shape
    lookup, data-only reprobe, _classify_frame_type in _refine_data_candidate).
    On a compressed AVI file every repeated call forces an expensive seek-back.
    This wrapper caches the result of the last ``load_gray`` so that repeated
    calls for the same frame are served instantly from memory.

    Attribute reads/writes that are not cache-internal fields are forwarded
    transparently to the underlying source so that callers using ``setattr``/
    ``getattr`` (e.g. ``detect_header_phase`` storing ``_header_search_gray``)
    work without changes.
    """

    _CACHE_FIELDS = frozenset({"_source", "_nr", "_gray"})

    def __init__(self, source: FrameSource) -> None:
        object.__setattr__(self, "_source", source)
        object.__setattr__(self, "_nr", None)
        object.__setattr__(self, "_gray", None)

    def load_gray(self, n: int) -> np.ndarray:
        if n != object.__getattribute__(self, "_nr"):
            object.__setattr__(self, "_gray", object.__getattribute__(self, "_source").load_gray(n))
            object.__setattr__(self, "_nr", n)
        gray = object.__getattribute__(self, "_gray")
        assert gray is not None
        return gray

    def __getattr__(self, name: str) -> object:
        return getattr(object.__getattribute__(self, "_source"), name)

    def __setattr__(self, name: str, value: object) -> None:
        if name in _SingleFrameGrayCache._CACHE_FIELDS:
            object.__setattr__(self, name, value)
        else:
            setattr(object.__getattribute__(self, "_source"), name, value)

    def __delattr__(self, name: str) -> None:
        if name in _SingleFrameGrayCache._CACHE_FIELDS:
            object.__delattr__(self, name)
        else:
            delattr(object.__getattribute__(self, "_source"), name)


@dataclass(frozen=True)
class _SequenceScanStartOptions:
    start: int | None = None
    stop: int | None = None
    header_lookahead: int = 8
    config: SequenceScanConfig | None = None
    logger: SequenceClassifierLogger | Callable[[str], None] | None = None
    analysis_bbox_override: tuple[int, int, int, int] | None = None
    stop_after_header: bool = False
    initial_header_result: SequenceAnalysisResult | None = None
    detect_vbs3_marker: bool = False
    use_fast_header_prefilter: bool = False
    allow_start_without_sync: bool = True
    allow_weak_data_only_without_sync: bool = True


@dataclass
class _SequenceScanRuntimeState:
    sync_run: SyncRun | None = None
    geometry: ObservedGeometry | None = None
    header: HeaderFrameDetection | None = None
    data_sync_frames: tuple[int, ...] = ()
    interrupted_frame: int | None = None
    top_white_marker_shift: int = 0
    phase: ScanPhase = ScanPhase.SEEK_FIRSTBLOCK_OR_TRACK_SYNC
    consecutive_non_sync_frames: int = 0
    pending_data_candidate: DataStartCandidate | None = None
    weak_data_only_probe_count: int = 0
    data_only_probe_interval: int = 10
    data_only_probe_counter: int = 9
    header_probe_without_sync_done: bool = False
    header_probe_count: int = 0


@dataclass(frozen=True)
class _SequenceScanContext:
    source: FrameSource
    selected: tuple[int, ...]
    config: SequenceScanConfig
    analysis_bbox_override: tuple[int, int, int, int] | None
    use_fast_header_prefilter: bool
    allow_start_without_sync: bool
    allow_weak_data_only_without_sync: bool
    emitter: _SequenceScanEmitter


class _SequenceScanEmitter:
    def __init__(self, logger: SequenceClassifierLogger | Callable[[str], None] | None) -> None:
        self._logger = logger

    def progress(self, frame_nr: int, current_index: int, total_frames: int, frame_name: str) -> None:
        if self._logger is None:
            return
        progress = getattr(self._logger, "progress", None)
        if callable(progress):
            progress(frame_nr, current_index, total_frames, frame_name)

    def event(self, frame_nr: int, message: str) -> None:
        if self._logger is None:
            return
        event = getattr(self._logger, "event", None)
        if callable(event):
            event(frame_nr, message)
            return
        if callable(self._logger):
            self._logger(f"[{frame_nr}] {message}")

    def info(self, frame_nr: int, message: str) -> None:
        if self._logger is None:
            return
        info_fn = getattr(self._logger, "info", None)
        if callable(info_fn):
            info_fn(frame_nr, message)
            return
        self.event(frame_nr, message)

    def header_found(self, frame_nr: int, detection: HeaderFrameDetection) -> None:
        if self._logger is None:
            return
        header_found = getattr(self._logger, "header_found", None)
        if callable(header_found):
            header_found(frame_nr, detection)
            return
        self.info(frame_nr, f"Header found: {detection.parsed.type_name} {normalize_disk_label(detection.parsed.name)}")


def _resolve_sequence_scan_config(options: _SequenceScanStartOptions) -> SequenceScanConfig:
    if options.config is None:
        return SequenceScanConfig(
            header_lookahead=options.header_lookahead,
            stop_after_header=options.stop_after_header,
            detect_vbs3_marker=options.detect_vbs3_marker,
        )
    return SequenceScanConfig(
        header_lookahead=options.header_lookahead,
        stop_after_header=options.stop_after_header or options.config.stop_after_header,
        detect_vbs3_marker=options.detect_vbs3_marker or options.config.detect_vbs3_marker,
        require_interlaced_data_debounce=options.config.require_interlaced_data_debounce,
    )


def _initialize_sequence_scan(
    source: FrameSource,
    *,
    options: _SequenceScanStartOptions,
) -> tuple[_SequenceScanContext, _SequenceScanRuntimeState]:
    config = _resolve_sequence_scan_config(options)
    selected = select_frame_numbers(source, options.start, options.stop)
    if not selected:
        raise ValueError(f"no frames selected in {getattr(source, 'video_dir', source)}")

    prepare_scan_start = getattr(source, "prepare_scan_start", None)
    if callable(prepare_scan_start):
        prepare_scan_start(selected[0])

    cached_source = _SingleFrameGrayCache(source)
    anchor_setter = getattr(cached_source, "set_sync_anchor_xs", None)
    if callable(anchor_setter):
        anchor_setter(None if options.initial_header_result is None else options.initial_header_result.header.anchor_xs)

    state = _SequenceScanRuntimeState()
    if options.initial_header_result is not None:
        state.header = options.initial_header_result.header
        state.geometry = _geometry_from_header_detection(
            state.header,
            analysis_bbox_override=options.analysis_bbox_override,
        )
        state.sync_run = SyncRun(
            frames=tuple(options.initial_header_result.sync_frames),
            kinds=tuple(SyncKind.TRACK for _ in options.initial_header_result.sync_frames),
            geometry=state.geometry,
        )
        state.interrupted_frame = options.initial_header_result.interrupted_frame
        state.top_white_marker_shift = options.initial_header_result.top_white_marker_shift
        state.phase = ScanPhase.SEEK_POST_HEADER_TRACKSYNC

    return (
        _SequenceScanContext(
            source=cached_source,
            selected=selected,
            config=config,
            analysis_bbox_override=options.analysis_bbox_override,
            use_fast_header_prefilter=options.use_fast_header_prefilter,
            allow_start_without_sync=options.allow_start_without_sync,
            allow_weak_data_only_without_sync=options.allow_weak_data_only_without_sync,
            emitter=_SequenceScanEmitter(options.logger),
        ),
        state,
    )


def _call_align_data_start(
    context: _SequenceScanContext,
    state: _SequenceScanRuntimeState,
    candidate: DataStartCandidate,
    *,
    geometry: ObservedGeometry | None = None,
) -> tuple[int, DataDecodeAlignment]:
    alignment_geometry = state.geometry if geometry is None else geometry
    if alignment_geometry is None:
        raise ValueError("data-start alignment requires geometry")
    try:
        return align_data_start(
            context.source,
            candidate,
            state.header,
            alignment_geometry,
            min_frame_number=context.selected[0],
            max_frame_number=context.selected[-1],
            emit_event=context.emitter.event,
        )
    except TypeError as exc:
        message = str(exc)
        if (
            "unexpected keyword argument 'min_frame_number'" not in message
            and "unexpected keyword argument 'emit_event'" not in message
        ):
            raise
        return align_data_start(
            context.source,
            candidate,
            state.header,
            alignment_geometry,
            max_frame_number=context.selected[-1],
        )


def _build_sequence_result_from_state(
    context: _SequenceScanContext,
    state: _SequenceScanRuntimeState,
    *,
    outcome: SequenceOutcome,
    first_data_frame: int | None,
    data_decode: DataDecodeAlignment | None,
) -> SequenceAnalysisResult:
    return build_sequence_result(
        SequenceScanDraft(
            video_dir=context.source.video_dir,
            outcome=outcome,
            sync_run=state.sync_run,
            header=state.header,
            data_sync_frames=state.data_sync_frames,
            first_data_frame=first_data_frame,
            data_decode=data_decode,
            top_white_marker_shift=state.top_white_marker_shift,
            interrupted_frame=state.interrupted_frame,
        )
    )


def _clear_weak_data_only_probe_state(state: _SequenceScanRuntimeState) -> None:
    state.pending_data_candidate = None
    state.weak_data_only_probe_count = 0


def _reset_to_fast_sync_scan(context: _SequenceScanContext, state: _SequenceScanRuntimeState) -> None:
    anchor_setter = getattr(context.source, "set_sync_anchor_xs", None)
    if callable(anchor_setter):
        anchor_setter(None)
    state.sync_run = None
    state.geometry = None
    state.data_sync_frames = ()
    state.consecutive_non_sync_frames = 0
    state.phase = ScanPhase.SEEK_FIRSTBLOCK_OR_TRACK_SYNC
    state.header_probe_count = 0
    _clear_weak_data_only_probe_state(state)


def _restart_fast_sync_scan_from_probe(
    context: _SequenceScanContext,
    state: _SequenceScanRuntimeState,
    probe: FrameProbe,
) -> bool:
    if probe.sync_kind is None:
        return False
    gray = context.source.load_gray(probe.frame_nr)
    if bool(getattr(context.source, "supports_time_range", False)):
        sync_detection = detect_fast_sync_from_mask(gray > 0)
    else:
        sync_detection = detect_fast_sync_from_array(gray)
    if sync_detection is None:
        return False
    _reset_to_fast_sync_scan(context, state)
    context.source._sequence_sync_gray = (
        probe.frame_nr,
        gray,
        sync_detection.bbox,
        probe.content_bbox,
    )
    state.sync_run = SyncRun(frames=(probe.frame_nr,), kinds=(probe.sync_kind,), geometry=None)
    return True


def _weak_data_only_probe_threshold(source: FrameSource) -> int:
    if getattr(source, "scan_mode", None) == "p":
        return 6
    return 3


def _try_build_weak_data_only_result(
    context: _SequenceScanContext,
    state: _SequenceScanRuntimeState,
    candidate: DataStartCandidate,
    *,
    geometry: ObservedGeometry,
) -> SequenceAnalysisResult | None:
    if state.pending_data_candidate is None or _should_replace_pending_data_candidate(
        state.pending_data_candidate,
        candidate,
    ):
        state.pending_data_candidate = candidate
    state.weak_data_only_probe_count += 1
    if state.weak_data_only_probe_count < _weak_data_only_probe_threshold(context.source):
        return None
    try:
        first_data_frame, data_decode = _call_align_data_start(
            context,
            state,
            state.pending_data_candidate,
            geometry=geometry,
        )
    except ValueError:
        state.weak_data_only_probe_count = 0
        return None
    if data_decode.checksum_blocks <= 0 and not data_decode.present_blocks:
        state.weak_data_only_probe_count = 0
        return None
    state.geometry = geometry
    context.emitter.event(state.pending_data_candidate.frame_nr, "Tuning data-only start...")
    return _build_sequence_result_from_state(
        context,
        state,
        outcome=SequenceOutcome.DATA_ONLY,
        first_data_frame=first_data_frame,
        data_decode=data_decode,
    )


def _handle_seek_first_sync_phase(  # noqa: C901
    context: _SequenceScanContext,
    state: _SequenceScanRuntimeState,
    probe: FrameProbe,
) -> tuple[FrameProbe | None, SequenceAnalysisResult | None]:
    ntsc_in_pal = bool(getattr(context.source, "ntsc_in_pal", False))
    next_sync_run = detect_firstblock_sync_phase(probe, state.sync_run)
    if probe.sync_kind is not None:
        state.sync_run = next_sync_run
        return None, None
    if state.sync_run is not None:
        state.geometry = derive_observed_geometry_from_sync(
            context.source,
            state.sync_run,
            analysis_bbox_override=context.analysis_bbox_override,
        )
        _clear_weak_data_only_probe_state(state)
        state.phase = ScanPhase.SEEK_HEADER
        state.header_probe_count = 0
        return (
            _probe_frame_for_phase(
                context.source,
                probe.frame_nr,
                state.geometry,
                state.phase,
                use_fast_header_prefilter=context.use_fast_header_prefilter,
            ),
            None,
        )

    if not context.allow_start_without_sync:
        return None, None

    reprobe_geometry = None
    data_only_reprobe_ready = False
    if probe.content_bbox is not None:
        state.data_only_probe_counter += 1
        should_probe_header_without_sync = not state.header_probe_without_sync_done
        if state.data_only_probe_counter >= state.data_only_probe_interval:
            state.data_only_probe_counter = 0
            data_only_reprobe_ready = True
            if ntsc_in_pal:
                should_probe_header_without_sync = True
        if should_probe_header_without_sync or data_only_reprobe_ready:
            probe_gray = context.source.load_gray(probe.frame_nr)
            reprobe_geometry = _geometry_from_probe(
                probe,
                source=context.source if ntsc_in_pal else None,
                gray=probe_gray if ntsc_in_pal else None,
                gray_shape=probe_gray.shape,
                analysis_bbox_override=context.analysis_bbox_override,
            )
        if should_probe_header_without_sync and reprobe_geometry is not None:
            state.header_probe_without_sync_done = True
            header_probe = _probe_frame_for_phase(
                context.source,
                probe.frame_nr,
                reprobe_geometry,
                ScanPhase.SEEK_HEADER,
                use_fast_header_prefilter=context.use_fast_header_prefilter,
            )
            header_detection = detect_header_phase(context.source, header_probe, None, reprobe_geometry)
            if header_detection is not None:
                state.header = header_detection
                state.geometry = reprobe_geometry
                context.emitter.header_found(probe.frame_nr, header_detection)
                if context.config.stop_after_header:
                    return None, _build_sequence_result_from_state(
                        context,
                        state,
                        outcome=SequenceOutcome.HEADER_FIRST,
                        first_data_frame=None,
                        data_decode=None,
                    )
                state.geometry, state.top_white_marker_shift = _apply_vbs3_header_marker_shift(
                    context.source,
                    header_detection,
                    state.geometry,
                    frame_nr=probe.frame_nr,
                    analysis_bbox_override=context.analysis_bbox_override,
                    detect_vbs3_marker=context.config.detect_vbs3_marker,
                    emit_event=context.emitter.event,
                )
                state.phase = ScanPhase.SEEK_POST_HEADER_TRACKSYNC
                return None, None
        if data_only_reprobe_ready and reprobe_geometry is not None:
            probe = _probe_frame_for_phase(
                context.source,
                probe.frame_nr,
                reprobe_geometry,
                ScanPhase.SEEK_DATA_ONLY_START,
                use_fast_header_prefilter=context.use_fast_header_prefilter,
            )
    if reprobe_geometry is None:
        if probe.content_bbox is None:
            _clear_weak_data_only_probe_state(state)
        return None, None
    if not data_only_reprobe_ready:
        return None, None
    data_only_candidate = detect_data_only_start(context.source, probe)
    if data_only_candidate is None:
        _clear_weak_data_only_probe_state(state)
        return None, None
    candidate_geometry = reprobe_geometry or state.geometry
    if candidate_geometry is None:
        candidate_geometry = _geometry_from_probe(
            probe,
            source=None,
            gray=None,
            gray_shape=context.source.load_gray(probe.frame_nr).shape,
            analysis_bbox_override=context.analysis_bbox_override,
        )
    refined_data_only_candidate = _refine_data_candidate(
        context.source,
        data_only_candidate,
        candidate_geometry,
    )
    if refined_data_only_candidate is None:
        if not context.allow_weak_data_only_without_sync:
            return None, None
        weak_result = _try_build_weak_data_only_result(
            context,
            state,
            data_only_candidate,
            geometry=candidate_geometry,
        )
        if weak_result is None:
            return None, None
        return None, weak_result
    state.geometry = candidate_geometry
    _clear_weak_data_only_probe_state(state)
    context.emitter.event(data_only_candidate.frame_nr, "Tuning data-only start...")
    first_data_frame, data_decode = _call_align_data_start(context, state, refined_data_only_candidate)
    return None, _build_sequence_result_from_state(
        context,
        state,
        outcome=SequenceOutcome.DATA_ONLY,
        first_data_frame=first_data_frame,
        data_decode=data_decode,
    )


def _handle_seek_header_phase(
    context: _SequenceScanContext,
    state: _SequenceScanRuntimeState,
    probe: FrameProbe,
) -> SequenceAnalysisResult | None:
    state.header_probe_count += 1
    if probe.sync_kind is not None and _restart_fast_sync_scan_from_probe(context, state, probe):
        return None

    header_detection = detect_header_phase(context.source, probe, state.sync_run, state.geometry)
    if header_detection is not None:
        state.header = header_detection
        context.emitter.header_found(probe.frame_nr, header_detection)
        if context.config.stop_after_header:
            return _build_sequence_result_from_state(
                context,
                state,
                outcome=SequenceOutcome.HEADER_FIRST,
                first_data_frame=None,
                data_decode=None,
            )
        state.geometry, state.top_white_marker_shift = _apply_vbs3_header_marker_shift(
            context.source,
            header_detection,
            state.geometry,
            frame_nr=probe.frame_nr,
            analysis_bbox_override=context.analysis_bbox_override,
            detect_vbs3_marker=context.config.detect_vbs3_marker,
            emit_event=context.emitter.event,
        )
        state.phase = ScanPhase.SEEK_POST_HEADER_TRACKSYNC
        return None
    if state.geometry is None:
        return None
    headerless_candidate = detect_data_start_candidate(
        context.source,
        probe,
        state.geometry,
        consecutive_non_sync_frames=1,
    )
    if headerless_candidate is None:
        if state.header_probe_count >= max(1, context.config.header_lookahead):
            context.emitter.event(
                probe.frame_nr,
                f"Header not found in {context.config.header_lookahead} frame(s) after sync; resuming fast scan",
            )
            _reset_to_fast_sync_scan(context, state)
        return None
    headerless_candidate = _refine_data_candidate(context.source, headerless_candidate, state.geometry)
    if headerless_candidate is None:
        if state.header_probe_count >= max(1, context.config.header_lookahead):
            lookahead = context.config.header_lookahead
            context.emitter.event(
                probe.frame_nr,
                f"Data start not confirmed in {lookahead} frame(s) after sync; resuming fast scan",
            )
            _reset_to_fast_sync_scan(context, state)
        return None
    first_data_frame, data_decode = _call_align_data_start(context, state, headerless_candidate)
    return _build_sequence_result_from_state(
        context,
        state,
        outcome=SequenceOutcome.HEADERLESS_AFTER_SYNC,
        first_data_frame=first_data_frame,
        data_decode=data_decode,
    )


def _handle_seek_data_phase(
    context: _SequenceScanContext,
    state: _SequenceScanRuntimeState,
    probe: FrameProbe,
) -> SequenceAnalysisResult | None:
    next_data_sync_frames = detect_post_header_tracksync_phase(probe, state.data_sync_frames)
    if next_data_sync_frames != state.data_sync_frames:
        state.data_sync_frames = next_data_sync_frames
        state.consecutive_non_sync_frames = 0
        state.pending_data_candidate = None
        state.phase = ScanPhase.SEEK_DATA_START
        return None

    state.consecutive_non_sync_frames += 1
    if state.geometry is None:
        raise ValueError("data-start detection requires locked geometry")

    required_non_sync_frames = (
        2
        if context.config.require_interlaced_data_debounce and getattr(context.source, "scan_mode", None) == "i"
        else 1
    )
    data_candidate = detect_data_start_candidate(
        context.source,
        probe,
        state.geometry,
        consecutive_non_sync_frames=state.consecutive_non_sync_frames,
    )
    if data_candidate is None and probe.kind not in (
        FrameKind.TRACKSYNC,
        FrameKind.ERRORSYNC,
        FrameKind.FIRSTBLOCKSYNC,
    ):
        data_candidate = DataStartCandidate(
            frame_nr=probe.frame_nr,
            row_offset=probe.row_offset,
            present_blocks=probe.present_blocks,
            checksum_blocks=probe.checksum_blocks,
            kind=probe.kind,
        )
    if data_candidate is None:
        return None
    if state.pending_data_candidate is None or _should_replace_pending_data_candidate(
        state.pending_data_candidate,
        data_candidate,
    ):
        state.pending_data_candidate = data_candidate
    if state.consecutive_non_sync_frames < required_non_sync_frames:
        return None

    from .sequence_analysis import _is_fast_filesystem_header

    is_fast_payload = (
        state.header is not None
        and state.pending_data_candidate.kind is FrameKind.DATA_3COL
        and _is_fast_filesystem_header(state.header)
    )
    if not is_fast_payload:
        state.pending_data_candidate = _refine_data_candidate(
            context.source,
            state.pending_data_candidate,
            state.geometry,
        )
        if state.pending_data_candidate is None:
            return None

    first_data_frame, data_decode = _call_align_data_start(context, state, state.pending_data_candidate)
    return _build_sequence_result_from_state(
        context,
        state,
        outcome=SequenceOutcome.FULL_SEQUENCE,
        first_data_frame=first_data_frame,
        data_decode=data_decode,
    )


def scan_sequence_start(
    source: FrameSource,
    *,
    options: _SequenceScanStartOptions | None = None,
) -> SequenceAnalysisResult:
    scan_options = _SequenceScanStartOptions() if options is None else options
    return _scan_sequence_start_impl(source, options=scan_options)


def _scan_sequence_start_impl(
    source: FrameSource,
    *,
    options: _SequenceScanStartOptions,
) -> SequenceAnalysisResult:
    """Scan frame-by-frame until the recording start/data start is known.

    This is the active CLI phase-0 entry point.
    """
    context, state = _initialize_sequence_scan(source, options=options)
    for current_index, frame_nr in enumerate(context.selected, start=1):
        raise_if_cancelled(stage="frame analysis", frame_number=frame_nr)
        probe = _probe_frame_for_phase(
            context.source,
            frame_nr,
            state.geometry,
            state.phase,
            use_fast_header_prefilter=context.use_fast_header_prefilter,
        )
        context.emitter.progress(frame_nr, current_index, len(context.selected), probe.frame_label)

        if probe.sync_kind is SyncKind.ERROR:
            context.emitter.info(frame_nr, "Detected ERRORSYNC interruption marker")
            if state.header is None:
                anchor_setter = getattr(context.source, "set_sync_anchor_xs", None)
                if callable(anchor_setter):
                    anchor_setter(None)
                state = _SequenceScanRuntimeState()
                continue
            state.interrupted_frame = frame_nr
            break

        if state.phase is ScanPhase.SEEK_FIRSTBLOCK_OR_TRACK_SYNC:
            probe, result = _handle_seek_first_sync_phase(context, state, probe)
            if result is not None:
                return result
            if probe is None:
                continue

        if state.phase is ScanPhase.SEEK_HEADER:
            result = _handle_seek_header_phase(context, state, probe)
            if result is not None:
                return result
            continue

        if state.phase in (ScanPhase.SEEK_POST_HEADER_TRACKSYNC, ScanPhase.SEEK_DATA_START):
            result = _handle_seek_data_phase(context, state, probe)
            if result is not None:
                return result

    if state.interrupted_frame is not None and state.header is not None:
        return _build_sequence_result_from_state(
            context,
            state,
            outcome=SequenceOutcome.INTERRUPTED,
            first_data_frame=None,
            data_decode=None,
        )

    raise ValueError(f"could not classify sequence start in {context.source.video_dir}")


_FULL_RESOLUTION_SYNC_FRAME_KINDS = {
    "track": FrameKind.TRACKSYNC,
    "error": FrameKind.ERRORSYNC,
    "firstblock": FrameKind.FIRSTBLOCKSYNC,
}


def _full_resolution_sync_frame_kind(
    binary: np.ndarray,
    analysis_bbox: tuple[int, int, int, int],
    *,
    fallback: FrameKind,
) -> FrameKind:
    """Kind of a whole-frame sync pattern, read from full-resolution byte-centre samples.

    The classifier grid takes about one sample per byte, so on a blurry capture whose bbox misses
    the trailing black byte it aliases TRACKSYNC to FIRSTBLOCKSYNC. A BACKUPSYNC-like row keeps
    the grid kind, so the frame is never turned into a data candidate here.
    """
    return _FULL_RESOLUTION_SYNC_FRAME_KINDS.get(_classify_sync_kind(binary, analysis_bbox), fallback)


def select_frame_numbers(source: FrameSource, start: int | None, stop: int | None) -> tuple[int, ...]:
    """Return ordered frame numbers inside the requested scan window."""

    return tuple(
        frame_nr
        for frame_nr in source.frame_numbers()
        if (start is None or frame_nr >= start) and (stop is None or frame_nr <= stop)
    )


def probe_frame(
    source: FrameSource,
    frame_nr: int,
    geometry: ObservedGeometry | None,
    phase: ScanPhase | None = None,
    use_fast_header_prefilter: bool = False,
) -> FrameProbe:
    """Load and classify one frame/field exactly once.

    The implementation will first use a bbox-free sync probe and only then use
    grid/header/data probes if a geometry lock already exists.
    """

    gray = source.load_gray(frame_nr)
    binary = gray > 0
    content_bbox = _content_bbox_from_binary(binary)
    frame_label = source.label(frame_nr)
    from .sequence_analysis import _classify_frame_type, _fast_header_frame_kind

    if geometry is not None and phase is ScanPhase.SEEK_HEADER:
        fast_kind = _fast_header_frame_kind(gray, geometry.analysis_bbox)
        if fast_kind in (FrameKind.DATA_3COL, FrameKind.DATA_4COL):
            return FrameProbe(
                frame_nr=frame_nr,
                frame_label=frame_label,
                kind=fast_kind,
                sync_kind=None,
                content_bbox=content_bbox,
                analysis_bbox=geometry.analysis_bbox,
            )
        if fast_kind is FrameKind.HEADER:
            return FrameProbe(
                frame_nr=frame_nr,
                frame_label=frame_label,
                kind=FrameKind.HEADER,
                sync_kind=None,
                content_bbox=content_bbox,
                analysis_bbox=geometry.analysis_bbox,
            )
        if (
            fast_kind
            in (
                FrameKind.TRACKSYNC,
                FrameKind.ERRORSYNC,
                FrameKind.FIRSTBLOCKSYNC,
            )
            and not use_fast_header_prefilter
        ):
            return FrameProbe(
                frame_nr=frame_nr,
                frame_label=frame_label,
                kind=fast_kind,
                sync_kind=_sync_kind_from_frame_kind(fast_kind),
                content_bbox=content_bbox,
                analysis_bbox=geometry.analysis_bbox,
            )
        if fast_kind in (FrameKind.UNKNOWN, FrameKind.TRACKSYNC) and header_marker_gate_from_source(
            source,
            frame_nr,
            geometry.analysis_bbox,
            anchor_xs=geometry.anchor_xs,
        ):
            return FrameProbe(
                frame_nr=frame_nr,
                frame_label=frame_label,
                kind=FrameKind.HEADER,
                sync_kind=None,
                content_bbox=content_bbox,
                analysis_bbox=geometry.analysis_bbox,
                header_gate_geometry=(geometry.analysis_bbox, geometry.anchor_xs),
            )

    if geometry is None:
        sync_probe = _probe_sync_before_geometry(
            source,
            frame_nr,
            gray,
            binary,
            content_bbox,
            frame_label,
        )
        if sync_probe is not None:
            return sync_probe
        return FrameProbe(
            frame_nr=frame_nr,
            frame_label=frame_label,
            kind=FrameKind.EMPTY if content_bbox is None else FrameKind.UNKNOWN,
            sync_kind=None,
            content_bbox=content_bbox,
        )

    if phase is ScanPhase.SEEK_HEADER and use_fast_header_prefilter:
        fast_kind = _fast_header_frame_kind(gray, geometry.analysis_bbox)
        header_gate_geometry = None
        if fast_kind in (FrameKind.UNKNOWN, FrameKind.TRACKSYNC) and header_marker_gate_from_source(
            source,
            frame_nr,
            geometry.analysis_bbox,
            anchor_xs=geometry.anchor_xs,
        ):
            fast_kind = FrameKind.HEADER
            header_gate_geometry = (geometry.analysis_bbox, geometry.anchor_xs)
        return FrameProbe(
            frame_nr=frame_nr,
            frame_label=frame_label,
            kind=fast_kind,
            sync_kind=None,
            content_bbox=content_bbox,
            analysis_bbox=geometry.analysis_bbox,
            header_gate_geometry=header_gate_geometry,
        )

    if phase in (ScanPhase.SEEK_DATA_START, ScanPhase.SEEK_POST_HEADER_TRACKSYNC, ScanPhase.SEEK_DATA_ONLY_START):
        fast_kind = _fast_header_frame_kind(gray, geometry.analysis_bbox)
        if fast_kind in _FULL_RESOLUTION_SYNC_FRAME_KINDS.values():
            fast_kind = _full_resolution_sync_frame_kind(binary, geometry.analysis_bbox, fallback=fast_kind)
        if (
            fast_kind is FrameKind.UNKNOWN
            and detect_fast_data_anchor_xs_from_array(gray, geometry.analysis_bbox) is not None
        ):
            fast_kind = FrameKind.DATA_3COL
        return FrameProbe(
            frame_nr=frame_nr,
            frame_label=frame_label,
            kind=fast_kind,
            sync_kind=_sync_kind_from_frame_kind(fast_kind),
            content_bbox=content_bbox,
            analysis_bbox=geometry.analysis_bbox,
        )

    frame_class = _classify_frame_type(
        source=source,
        frame_nr=frame_nr,
        gray=gray,
        analysis_bbox=geometry.analysis_bbox,
    )
    return FrameProbe(
        frame_nr=frame_nr,
        frame_label=frame_label,
        kind=_frame_kind_from_classification_kind(frame_class.kind),
        sync_kind=None,
        content_bbox=content_bbox,
        analysis_bbox=geometry.analysis_bbox,
        row_offset=frame_class.row_offset,
        present_blocks=frame_class.present_blocks,
        checksum_blocks=frame_class.checksum_blocks,
    )


def _probe_sync_before_geometry(
    source: FrameSource,
    frame_nr: int,
    gray: np.ndarray,
    binary: np.ndarray,
    content_bbox: tuple[int, int, int, int] | None,
    frame_label: str,
) -> FrameProbe | None:
    sync_probe = probe_sync_full_frame(binary)
    if sync_probe is not None:
        if bool(getattr(source, "supports_time_range", False)):
            sync_detection = detect_fast_sync_from_mask(binary)
        else:
            sync_detection = detect_fast_sync_from_array(gray)
        if sync_detection is not None:
            sync_kind = _sync_kind_from_probe_name(sync_detection.kind)
            if sync_kind is not None:
                source._sequence_sync_gray = frame_nr, gray, sync_detection.bbox, content_bbox
                return FrameProbe(
                    frame_nr=frame_nr,
                    frame_label=frame_label,
                    kind=_frame_kind_from_sync_kind(sync_kind),
                    sync_kind=sync_kind,
                    content_bbox=content_bbox,
                    analysis_bbox=None,
                )

    return None


def _probe_frame_for_phase(
    source: FrameSource,
    frame_nr: int,
    geometry: ObservedGeometry | None,
    phase: ScanPhase | None,
    use_fast_header_prefilter: bool = False,
) -> FrameProbe:
    try:
        return probe_frame(
            source,
            frame_nr,
            geometry,
            phase=phase,
            use_fast_header_prefilter=use_fast_header_prefilter,
        )
    except TypeError as exc:
        message = str(exc)
        if (
            "unexpected keyword argument 'phase'" not in message
            and "unexpected keyword argument 'use_fast_header_prefilter'" not in message
        ):
            raise
        return probe_frame(source, frame_nr, geometry)


def derive_observed_geometry_from_sync(
    source: FrameSource,
    sync_run: SyncRun,
    *,
    analysis_bbox_override: tuple[int, int, int, int] | None = None,
) -> ObservedGeometry:
    """Derive analysis geometry from observed sync frames."""

    if not sync_run.frames:
        raise ValueError("sync run must contain at least one frame")

    sync_frame_nr = sync_run.frames[-1]
    cached_sync = getattr(source, "_sequence_sync_gray", None)
    sync_bbox: tuple[int, int, int, int] | None = None
    content_bbox: tuple[int, int, int, int] | None = None
    if isinstance(cached_sync, tuple) and len(cached_sync) == 4 and cached_sync[0] == sync_frame_nr:
        gray = cached_sync[1]
        sync_bbox = cached_sync[2]
        content_bbox = cached_sync[3]
    else:
        gray = source.load_gray(sync_frame_nr)
        if bool(getattr(source, "supports_time_range", False)):
            sync_detection = detect_fast_sync_from_mask(gray > 0)
        else:
            sync_detection = detect_fast_sync_from_array(gray)
        if sync_detection is None:
            raise ValueError(f"frame {sync_frame_nr} is not a valid sync frame")
        sync_bbox = sync_detection.bbox

    analysis_bbox = derive_analysis_bbox_from_array(gray, sync_bbox=sync_bbox)
    if analysis_bbox_override is not None:
        analysis_bbox = analysis_bbox_override

    if content_bbox is None:
        content_bbox = _content_bbox_from_binary(gray > 0)
    if content_bbox is None:
        raise ValueError(f"sync frame {sync_frame_nr} does not contain visible content")

    from .sequence_analysis import resolve_sync_anchor_xs_from_source

    anchor_xs = resolve_sync_anchor_xs_from_source(source, sync_run.frames, analysis_bbox)
    anchor_setter = getattr(source, "set_sync_anchor_xs", None)
    if callable(anchor_setter):
        anchor_setter(anchor_xs)

    return ObservedGeometry(
        content_bbox=content_bbox,
        analysis_bbox=analysis_bbox,
        anchor_xs=anchor_xs,
        row_offset=None,
    )


def detect_firstblock_sync_phase(probe: FrameProbe, current: SyncRun | None) -> SyncRun | None:
    """Update the initial sync phase with a first-block/track/error probe."""

    if probe.sync_kind is None:
        return current

    if current is None:
        return SyncRun(frames=(probe.frame_nr,), kinds=(probe.sync_kind,), geometry=None)

    return SyncRun(
        frames=current.frames + (probe.frame_nr,),
        kinds=current.kinds + (probe.sync_kind,),
        geometry=current.geometry,
    )


def detect_header_phase(
    source: FrameSource,
    probe: FrameProbe,
    sync_run: SyncRun | None,
    geometry: ObservedGeometry | None,
) -> HeaderFrameDetection | None:
    """Detect and decode a backup header through one cheap gate and one decode call."""

    if probe.header is not None:
        return probe.header
    if probe.kind is not FrameKind.HEADER:
        return None
    if geometry is None:
        return None

    from .sequence_analysis import _find_header_detection_from_source

    gray = source.load_gray(probe.frame_nr)
    had_preloaded_gray = hasattr(source, "_header_search_gray")
    previous_preloaded_gray = getattr(source, "_header_search_gray", None)
    try:
        source._header_search_gray = probe.frame_nr, gray
        gate_already_passed = probe.header_gate_geometry == (geometry.analysis_bbox, geometry.anchor_xs)
        if not gate_already_passed and not header_marker_gate_from_source(
            source,
            probe.frame_nr,
            geometry.analysis_bbox,
            anchor_xs=geometry.anchor_xs,
        ):
            return None
        sync_frame_nr = probe.frame_nr if sync_run is None or not sync_run.frames else sync_run.frames[-1]
        return _find_header_detection_from_source(
            source=source,
            frame_nr=probe.frame_nr,
            sync_frame_nr=sync_frame_nr,
            analysis_bbox=geometry.analysis_bbox,
        )
    finally:
        if had_preloaded_gray:
            source._header_search_gray = previous_preloaded_gray
        elif hasattr(source, "_header_search_gray"):
            delattr(source, "_header_search_gray")


def detect_post_header_tracksync_phase(probe: FrameProbe, current_frames: tuple[int, ...]) -> tuple[int, ...]:
    """Accumulate post-header TRACKSYNC frames and ignore non-data sync kinds."""

    if probe.sync_kind is not SyncKind.TRACK:
        return current_frames
    return current_frames + (probe.frame_nr,)


def detect_data_start_candidate(
    source: FrameSource,
    probe: FrameProbe,
    geometry: ObservedGeometry,
    *,
    consecutive_non_sync_frames: int,
) -> DataStartCandidate | None:
    """Return a data-start candidate after the interlaced debounce rule is satisfied."""

    del source, geometry
    if probe.kind not in (FrameKind.DATA_3COL, FrameKind.DATA_4COL):
        return None
    if consecutive_non_sync_frames < 1:
        return None
    return DataStartCandidate(
        frame_nr=probe.frame_nr,
        row_offset=probe.row_offset,
        present_blocks=probe.present_blocks,
        checksum_blocks=probe.checksum_blocks,
        kind=probe.kind,
    )


def detect_data_only_start(
    source: FrameSource,
    probe: FrameProbe,
) -> DataStartCandidate | None:
    """Detect start-in-the-middle data without requiring prior sync/header phases."""

    del source
    if probe.kind not in (FrameKind.DATA_3COL, FrameKind.DATA_4COL):
        return None
    return DataStartCandidate(
        frame_nr=probe.frame_nr,
        row_offset=probe.row_offset,
        present_blocks=probe.present_blocks,
        checksum_blocks=probe.checksum_blocks,
        kind=probe.kind,
    )


def _candidate_has_data_evidence(candidate: DataStartCandidate) -> bool:
    return (
        candidate.kind in (FrameKind.DATA_3COL, FrameKind.DATA_4COL)
        or candidate.present_blocks > 0
        or candidate.checksum_blocks > 0
        or candidate.row_offset is not None
    )


def _should_replace_pending_data_candidate(
    pending_candidate: DataStartCandidate,
    next_candidate: DataStartCandidate,
) -> bool:
    return (
        pending_candidate.kind is FrameKind.UNKNOWN
        and not _candidate_has_data_evidence(pending_candidate)
        and _candidate_has_data_evidence(next_candidate)
    )


def align_data_start(
    source: FrameSource,
    candidate: DataStartCandidate,
    header: HeaderFrameDetection | None,
    geometry: ObservedGeometry,
    *,
    min_frame_number: int = 0,
    max_frame_number: int,
    emit_event=None,
) -> tuple[int, DataDecodeAlignment]:
    """Run the single bounded data-alignment probe for the accepted data start."""

    from .file_restore import _candidate_row_offsets
    from .sequence_analysis import (
        _fast_filesystem_data_decode,
        _is_fast_filesystem_header,
        _is_standard_filesystem_header,
        _refine_floppy_first_data_frame,
        _retune_data_only_first_data_frame,
        find_data_decode_alignment,
    )

    anchor_setter = getattr(source, "set_sync_anchor_xs", None)
    alignment_anchor_xs = (
        geometry.anchor_xs if geometry.anchor_xs is not None else (header.anchor_xs if header is not None else None)
    )
    if callable(anchor_setter) and alignment_anchor_xs is not None:
        anchor_setter(alignment_anchor_xs)

    preferred_row_offset = header.row_offset if header is not None else candidate.row_offset
    if header is not None and _is_fast_filesystem_header(header):
        anchor_xs = geometry.anchor_xs if geometry.anchor_xs is not None else header.anchor_xs
        return (
            candidate.frame_nr,
            _fast_filesystem_data_decode(
                first_data_frame=candidate.frame_nr,
                anchor_xs=anchor_xs,
                analysis_bbox=geometry.analysis_bbox,
                row_offset=header.row_offset,
                frames=0,
            ),
        )

    strong_interlaced_floppy_candidate = (
        header is not None
        and preferred_row_offset is not None
        and getattr(source, "scan_mode", None) == "i"
        and candidate.kind is FrameKind.DATA_4COL
        and candidate.row_offset == preferred_row_offset
        and candidate.present_blocks > 0
        and candidate.checksum_blocks > 0
    )

    # Standard FileSystem data has no MFM tracks: the floppy first-data refinement below scores every candidate
    # start at 0 sectors and keeps the first one, so only that candidate's alignment probe matters.
    standard_filesystem_candidate = (
        header is not None and preferred_row_offset is not None and _is_standard_filesystem_header(header)
    )

    if strong_interlaced_floppy_candidate or standard_filesystem_candidate:
        alignment = find_data_decode_alignment(
            source=source,
            start_frame=candidate.frame_nr,
            analysis_bbox=geometry.analysis_bbox,
            max_top_shift=2,
            max_x_shift=16,
            row_offsets=(preferred_row_offset,),
            preferred_row_offset=preferred_row_offset,
        )
        return candidate.frame_nr, alignment

    if header is not None and preferred_row_offset is not None and not strong_interlaced_floppy_candidate:
        return _refine_floppy_first_data_frame(
            source=source,
            first_data_frame=candidate.frame_nr,
            analysis_bbox=geometry.analysis_bbox,
            preferred_row_offset=preferred_row_offset,
            max_frame_number=max_frame_number,
            emit_event=lambda frame_nr, message: None,
        )

    if header is None and preferred_row_offset is not None:
        return _retune_data_only_first_data_frame(
            source=source,
            first_data_frame=candidate.frame_nr,
            analysis_bbox=geometry.analysis_bbox,
            preferred_row_offset=preferred_row_offset,
            min_frame_number=min_frame_number,
            max_frame_number=max_frame_number,
            emit_event=(lambda frame_nr, message: None) if emit_event is None else emit_event,
        )

    alignment = find_data_decode_alignment(
        source=source,
        start_frame=candidate.frame_nr,
        analysis_bbox=geometry.analysis_bbox,
        max_top_shift=2,
        max_x_shift=16,
        row_offsets=_candidate_row_offsets(preferred_row_offset, exhaustive=False),
        preferred_row_offset=preferred_row_offset,
    )
    return candidate.frame_nr, alignment


def build_sequence_result(draft: SequenceScanDraft) -> SequenceAnalysisResult:
    """Convert the scanner draft into the existing pipeline result object."""

    from .sequence_analysis import SequenceAnalysisResult

    header = draft.header
    data_decode = draft.data_decode
    sync_frames = () if draft.sync_run is None else draft.sync_run.frames

    if header is None and data_decode is not None:
        header = HeaderFrameDetection(
            sync_frame=data_decode.start_frame,
            header_frame=data_decode.start_frame,
            anchor_xs=data_decode.anchor_xs,
            y0=data_decode.y0,
            y1=data_decode.y1,
            row_offset=data_decode.row_offset,
            variant="data-only",
            parsed=_unknown_data_only_parse(),
            block_indices=(),
            score=0,
            verified_block_count=0,
        )

    if header is not None:
        anchor_xs = header.anchor_xs
        approx_y0 = header.y0
        approx_y1 = header.y1
        header_frame = header.header_frame
    elif data_decode is not None:
        anchor_xs = data_decode.anchor_xs
        approx_y0 = data_decode.y0
        approx_y1 = data_decode.y1
        header_frame = data_decode.start_frame
    elif (
        draft.sync_run is not None
        and draft.sync_run.geometry is not None
        and draft.sync_run.geometry.anchor_xs is not None
    ):
        geometry = draft.sync_run.geometry
        anchor_xs = geometry.anchor_xs
        approx_y0 = geometry.analysis_bbox[1]
        approx_y1 = geometry.analysis_bbox[3]
        header_frame = sync_frames[-1]
    else:
        raise ValueError("sequence draft does not contain enough geometry to build a result")

    if header is None:
        raise ValueError("sequence draft does not contain a header or data alignment")

    return SequenceAnalysisResult(
        video_dir=draft.video_dir,
        sync_frames=sync_frames,
        anchor_xs=anchor_xs,
        approx_y0=approx_y0,
        approx_y1=approx_y1,
        header_frame=header_frame,
        header=header,
        data_sync_frames=draft.data_sync_frames,
        first_data_frame=draft.first_data_frame,
        data_decode=data_decode,
        top_white_marker_shift=draft.top_white_marker_shift,
        interrupted=draft.outcome is SequenceOutcome.INTERRUPTED or draft.interrupted_frame is not None,
        interrupted_frame=draft.interrupted_frame,
    )


def _unknown_data_only_parse():
    from .header_decode import HeaderParse

    return HeaderParse(
        type_code=0,
        type_name="Unknown",
        name="unknown",
        raw_name=b"",
        date_days=0,
        date_minutes=0,
        date_ticks=0,
        date_is_zero=True,
        date_text=None,
    )


def _content_bbox_from_binary(binary: np.ndarray) -> tuple[int, int, int, int] | None:
    # Use np.any along each axis to avoid allocating full coordinate arrays
    # (np.where on a 576×720 frame with 200 K white pixels allocates ~1.5 MB).
    row_mask = np.any(binary, axis=1)  # shape (H,)
    if not row_mask.any():
        return None
    col_mask = np.any(binary, axis=0)  # shape (W,)
    row_nz = np.nonzero(row_mask)[0]
    col_nz = np.nonzero(col_mask)[0]
    return (int(col_nz[0]), int(row_nz[0]), int(col_nz[-1]) + 1, int(row_nz[-1]) + 1)


def _sync_kind_from_probe_name(kind: str) -> SyncKind | None:
    if kind == "track":
        return SyncKind.TRACK
    if kind == "error":
        return SyncKind.ERROR
    if kind == "firstblock":
        return SyncKind.FIRSTBLOCK
    if kind == "backup":
        return SyncKind.BACKUP
    return None


def _frame_kind_from_sync_kind(sync_kind: SyncKind) -> FrameKind:
    if sync_kind is SyncKind.TRACK:
        return FrameKind.TRACKSYNC
    if sync_kind is SyncKind.ERROR:
        return FrameKind.ERRORSYNC
    if sync_kind is SyncKind.FIRSTBLOCK:
        return FrameKind.FIRSTBLOCKSYNC
    return FrameKind.UNKNOWN


def _sync_kind_from_frame_kind(kind: FrameKind) -> SyncKind | None:
    if kind is FrameKind.TRACKSYNC:
        return SyncKind.TRACK
    if kind is FrameKind.ERRORSYNC:
        return SyncKind.ERROR
    if kind is FrameKind.FIRSTBLOCKSYNC:
        return SyncKind.FIRSTBLOCK
    return None


def _frame_kind_from_classification_kind(kind: str) -> FrameKind:
    if kind == "header":
        return FrameKind.HEADER
    if kind == "data":
        return FrameKind.DATA_4COL
    return FrameKind.UNKNOWN


def _geometry_from_probe(
    probe: FrameProbe,
    *,
    source: FrameSource | None = None,
    gray: np.ndarray | None = None,
    gray_shape: tuple[int, int] | None = None,
    analysis_bbox_override: tuple[int, int, int, int] | None,
) -> ObservedGeometry:
    if probe.content_bbox is None:
        raise ValueError(f"frame {probe.frame_nr} does not contain visible content")
    if probe.analysis_bbox is not None:
        analysis_bbox = probe.analysis_bbox
    elif gray_shape is not None:
        from .sequence_analysis import _analysis_bbox_from_content_bbox, refine_analysis_bbox_from_source

        analysis_bbox = _analysis_bbox_from_content_bbox(probe.content_bbox, gray_shape)
        if source is not None and gray is not None and bool(getattr(source, "ntsc_in_pal", False)):
            analysis_bbox = refine_analysis_bbox_from_source(
                source,
                probe.frame_nr,
                gray=gray,
                analysis_bbox=analysis_bbox,
                x_shifts=(0, -1, 1, -2, 2),
                y_shifts=(0, 3, 6, 9, 12, 15, -3, -6),
            )
    else:
        analysis_bbox = probe.content_bbox
    if analysis_bbox_override is not None:
        analysis_bbox = analysis_bbox_override
    return ObservedGeometry(
        content_bbox=probe.content_bbox,
        analysis_bbox=analysis_bbox,
        anchor_xs=None,
        row_offset=None,
    )


def _geometry_from_header_detection(
    header: HeaderFrameDetection,
    *,
    analysis_bbox_override: tuple[int, int, int, int] | None,
) -> ObservedGeometry:
    analysis_bbox = header.to_analysis_bbox()
    if analysis_bbox_override is not None:
        analysis_bbox = analysis_bbox_override
    return ObservedGeometry(
        content_bbox=analysis_bbox,
        analysis_bbox=analysis_bbox,
        anchor_xs=header.anchor_xs,
        row_offset=header.row_offset,
    )


def _apply_vbs3_header_marker_shift(
    source: FrameSource,
    header: HeaderFrameDetection,
    geometry: ObservedGeometry | None,
    *,
    frame_nr: int,
    analysis_bbox_override: tuple[int, int, int, int] | None,
    detect_vbs3_marker: bool,
    emit_event,
) -> tuple[ObservedGeometry | None, int]:
    if geometry is None:
        return None, 0
    if analysis_bbox_override is not None or not detect_vbs3_marker:
        return geometry, 0

    from .sequence_analysis import _adjust_bbox_for_vbs_top_white_marker, _is_fast_filesystem_header

    gray = source.load_gray(frame_nr)
    adjusted_bbox, marker_shift = _adjust_bbox_for_vbs_top_white_marker(
        source,
        gray,
        geometry.analysis_bbox,
        frame_nr=frame_nr,
        apply_shift=_is_fast_filesystem_header(header),
        emit_event=emit_event,
    )
    return (
        ObservedGeometry(
            content_bbox=geometry.content_bbox,
            analysis_bbox=adjusted_bbox,
            anchor_xs=geometry.anchor_xs,
            row_offset=geometry.row_offset,
        ),
        marker_shift,
    )


def _refine_data_candidate(
    source: FrameSource,
    candidate: DataStartCandidate,
    geometry: ObservedGeometry | None,
) -> DataStartCandidate | None:
    if geometry is None:
        return candidate
    if candidate.present_blocks > 0 or candidate.checksum_blocks > 0 or candidate.row_offset is not None:
        return candidate

    from .sequence_analysis import _classify_frame_type

    gray = source.load_gray(candidate.frame_nr)
    frame_class = _classify_frame_type(
        source=source,
        frame_nr=candidate.frame_nr,
        gray=gray,
        analysis_bbox=geometry.analysis_bbox,
    )
    if frame_class.kind != "data":
        return None
    return DataStartCandidate(
        frame_nr=candidate.frame_nr,
        row_offset=frame_class.row_offset,
        present_blocks=frame_class.present_blocks,
        checksum_blocks=frame_class.checksum_blocks,
        kind=FrameKind.DATA_4COL,
    )
