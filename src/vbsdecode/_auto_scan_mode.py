from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._output_paths import _VISUAL_HEADER_DURATION_SECONDS
from .png_input import FrameSource

_AUTO_SCAN_MODE_SAMPLE_STEP_SECONDS = 20.0
_AUTO_SCAN_MODE_STRONG_PROGRESSIVE_RATIO = 0.90
_AUTO_SCAN_MODE_STRONG_INTERLACED_RATIO = 0.20
_AUTO_SCAN_MODE_MIN_EVALUATED_PAIRS = 12
repeated_fields_message = "Repeated fields detected: using one new field per video frame"


@dataclass(frozen=True)
class _AutoScanModePrecheckResult:
    scan_mode: str
    sampled_data_frame_ids: tuple[str, ...]
    frame_nr: int
    detection: object
    repeated_field_parity: int | None = None


def _detect_repeated_field_parity(source: FrameSource, frame_nr: int) -> int | None:
    """Identify a capture where each frame carries one new and one repeated field."""
    fps = getattr(source, "source_fps", 0)
    read = getattr(source, "_read_raw_gray_frame", None)
    if not isinstance(fps, (int, float)) or not 45 <= fps <= 65 or not callable(read):
        return None
    votes = [0, 0]
    previous = read(frame_nr)
    for n in range(frame_nr + 1, min(frame_nr + 17, source.frame_count)):
        current = read(n)
        delta = np.abs(current.astype(np.int16) - previous.astype(np.int16))
        even = float(np.mean(delta[::2]))
        odd = float(np.mean(delta[1::2]))
        if min(even, odd) < 0.5 and max(even, odd) > 2.0:
            changed = 0 if even > odd else 1
            votes[changed ^ (n % 2)] += 1
        previous = current
    winner = int(votes[1] > votes[0])
    return winner if votes[winner] >= 6 and votes[1 - winner] == 0 else None


@dataclass(frozen=True)
class _AutoScanModeDetectionContext:
    interlaced_video_source_type: object
    content_bbox_from_gray: object
    analysis_bbox_from_content_bbox: object
    refine_bbox_top_to_first_white_row: object
    make_classifier_grid: object
    sample_binary_frame: object
    classify_grid_sample: object
    detect_progressive_raw_frame: object
    frame_kind_data_3col: object
    frame_kind_data_4col: object


def _iter_auto_scan_mode_sample_frames(source: FrameSource) -> tuple[int, ...]:
    frame_count = int(getattr(source, "frame_count", 0) or 0)
    if frame_count <= 0:
        return ()

    duration_seconds = getattr(source, "duration_seconds", None)
    frame_index_from_seconds = getattr(source, "frame_index_from_seconds", None)
    frame_numbers: list[int] = []
    if isinstance(duration_seconds, (int, float)) and duration_seconds > 0 and callable(frame_index_from_seconds):
        start_seconds = max(float(_VISUAL_HEADER_DURATION_SECONDS) + 1.0, float(duration_seconds) * 0.2)
        if start_seconds >= float(duration_seconds):
            start_seconds = max(0.0, float(duration_seconds) * 0.5)
        sample_step_seconds = min(
            _AUTO_SCAN_MODE_SAMPLE_STEP_SECONDS,
            max(5.0, float(duration_seconds) * 0.2),
        )
        sample_seconds: list[float] = []
        sample_time = start_seconds
        while sample_time < float(duration_seconds):
            sample_seconds.append(sample_time)
            sample_time += sample_step_seconds
        if not sample_seconds:
            sample_seconds.append(max(0.0, float(duration_seconds) * 0.5))
        for seconds in sample_seconds:
            try:
                frame_numbers.append(int(frame_index_from_seconds(seconds)))
            except ValueError:
                continue
    else:
        frame_numbers.extend(
            max(0, min(frame_count - 1, int(round((frame_count - 1) * ratio)))) for ratio in (0.2, 0.5, 0.8)
        )

    unique_numbers: list[int] = []
    for frame_nr in frame_numbers:
        clamped = max(0, min(frame_count - 1, int(frame_nr)))
        if clamped not in unique_numbers:
            unique_numbers.append(clamped)
    return tuple(unique_numbers)


def _resolved_auto_scan_mode(detection) -> str | None:
    if detection is None or getattr(detection, "evaluated_pairs", 0) < _AUTO_SCAN_MODE_MIN_EVALUATED_PAIRS:
        return None
    duplicated_pair_ratio = float(getattr(detection, "duplicated_pair_ratio", 0.0))
    if bool(getattr(detection, "is_progressive", False)):
        if duplicated_pair_ratio >= _AUTO_SCAN_MODE_STRONG_PROGRESSIVE_RATIO:
            return "p"
        return None
    if duplicated_pair_ratio <= _AUTO_SCAN_MODE_STRONG_INTERLACED_RATIO:
        return "i"
    return None


def _detect_auto_scan_mode_from_sampled_data_frames(
    source: FrameSource,
    *,
    context: _AutoScanModeDetectionContext,
) -> _AutoScanModePrecheckResult | None:
    if not isinstance(source, context.interlaced_video_source_type):
        return None
    if getattr(source, "scan_mode", None) != "p":
        return None

    load_gray = getattr(source, "load_gray", None)
    if not callable(load_gray):
        return None

    sampled_data_frame_ids: list[str] = []
    for frame_nr in _iter_auto_scan_mode_sample_frames(source):
        gray = load_gray(frame_nr)
        content_bbox = context.content_bbox_from_gray(gray)
        if content_bbox is None:
            continue
        analysis_bbox = context.refine_bbox_top_to_first_white_row(
            gray,
            context.analysis_bbox_from_content_bbox(content_bbox, gray.shape),
            already_binary=True,
        )
        grid = context.make_classifier_grid(analysis_bbox)
        sample = context.sample_binary_frame(gray > 0, grid)
        classification = context.classify_grid_sample(sample, grid)
        if classification.kind not in (context.frame_kind_data_4col, context.frame_kind_data_3col):
            continue

        frame_id = source.display_frame_id(frame_nr) if hasattr(source, "display_frame_id") else str(frame_nr)
        sampled_data_frame_ids.append(str(frame_id))
        detection = context.detect_progressive_raw_frame(gray, analysis_bbox)
        resolved_scan_mode = _resolved_auto_scan_mode(detection)
        if resolved_scan_mode is None:
            continue
        return _AutoScanModePrecheckResult(
            scan_mode=resolved_scan_mode,
            sampled_data_frame_ids=tuple(sampled_data_frame_ids),
            frame_nr=frame_nr,
            detection=detection,
            repeated_field_parity=(
                _detect_repeated_field_parity(source, frame_nr) if resolved_scan_mode == "i" else None
            ),
        )
    return None
