from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from . import constants as _constants
from .constants import BLOCK_HEIGHT, BYTES_PER_LINE, FIRSTBLOCK_LINE, SYNC_PATTERNS
from .png_input import (
    _gray_to_mask,
    _load_gray_image,
    _sample_bitplane_rows_from_mask,
    load_frame,
    logical_pixel_sample_points,
)

ANALYSIS_BBOX_REFINE_X_RADIUS = 24
ANALYSIS_BBOX_REFINE_Y_RADIUS = 2
SYNC_REPEAT_ANCHOR_COUNT = 4
_SYNC_WIDE_RUN_RATIO = 1.6  # wide-run threshold for sync and row-scan detection
_FAST_DATA_WIDE_RUN_RATIO = 2.0  # wide-run threshold for FAST-data anchor detection
_ERRORSYNC_MAX_MISMATCHES = 4
_ERRORSYNC_MIN_MARGIN = 4
_FAST_SYNC_MIN_WIDTH = 600
_FAST_SYNC_MIN_ROW_REPEAT_RATIO = 0.95
_FAST_SYNC_MIN_TRANSITIONS = 20
_FAST_SYNC_MIN_WHITE_RATIO = 0.20
_FAST_SYNC_MAX_WHITE_RATIO = 0.80
_ANALYSIS_BBOX_MATCH_WEIGHT = 10.0
_ANALYSIS_BBOX_REPEAT_PENALTY = 5.0
_SYNC_WINDOW_FIRSTBLOCK_MIN_SCORE = 30.0
_SYNC_WINDOW_TRACK_MIN_SCORE = 7.0
_SYNC_WINDOW_TRACK_MAX_UNIQUE_ROWS = 4
_SYNC_WINDOW_DATA_MIN_UNIQUE_ROWS = 8


@dataclass(frozen=True)
class PatternScore:
    name: str
    average_matches: float
    best_line_matches: int


@dataclass(frozen=True)
class FrameScan:
    frame_number: int
    path: Path
    bbox: tuple[int, int, int, int]
    marker_bbox: tuple[int, int, int, int] | None
    pattern_scores: tuple[PatternScore, ...]
    block_labels: tuple[str, ...]
    dominant_pattern: str
    unique_row_count: int
    unique_block_count: int


@dataclass(frozen=True)
class SyncWindow:
    firstblock_start: int | None
    firstblock_stop: int | None
    track_start: int | None
    track_stop: int | None
    first_data_frame: int | None


@dataclass(frozen=True)
class FastSyncDetection:
    bbox: tuple[int, int, int, int]
    kind: str
    row_repeat_ratio: float
    transition_count: int
    white_ratio: float
    elapsed_ms: float


def _line_match_counts(bitplane: np.ndarray, pattern: bytes) -> np.ndarray:
    pattern_array = np.frombuffer(pattern, dtype=np.uint8)
    return np.count_nonzero(bitplane == pattern_array[None, :], axis=1)


def _white_runs(row: np.ndarray) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for index, value in enumerate(row):
        if value and start is None:
            start = index
        elif not value and start is not None:
            runs.append((start, index - start))
            start = None
    if start is not None:
        runs.append((start, len(row) - start))
    return runs


def _guarded_sync_anchor_start(left: int, run_start: int, run_width: int, expected_narrow_width: float) -> int:
    # If the left edge of the carrier is clipped by the crop bbox, the observed white run
    # appears narrower than the typical narrow carrier. Shift the inferred start left by the
    # missing-prefix estimate so the returned anchor stays aligned to the true carrier column.
    missing_prefix = max(0.0, expected_narrow_width - float(run_width))
    return max(left, int(round(left + run_start - missing_prefix)))


def _subsample_binary_row(row: np.ndarray, x_step: int) -> np.ndarray:
    if x_step <= 1:
        return row
    sampled = np.zeros((int(np.ceil(len(row) / float(x_step))),), dtype=bool)
    for index in range(sampled.shape[0]):
        start = index * x_step
        stop = min(len(row), start + x_step)
        sampled[index] = bool(np.any(row[start:stop]))
    return sampled


def _local_white_run(row: np.ndarray, approx_start: int, search_radius: int) -> tuple[int, int] | None:
    if row.size == 0:
        return None
    start = max(0, approx_start - search_radius)
    stop = min(row.size, approx_start + search_radius + 1)
    for index in range(start, stop):
        if not row[index]:
            continue
        run_start = index
        while run_start > 0 and row[run_start - 1]:
            run_start -= 1
        run_stop = index + 1
        while run_stop < row.size and row[run_stop]:
            run_stop += 1
        return (run_start, run_stop - run_start)
    return None


def detect_sync_anchor_xs_from_array(
    gray: np.ndarray,
    analysis_bbox: tuple[int, int, int, int],
    sample_ys: tuple[int, ...] | None = None,
    x_step: int = 1,
) -> tuple[int, int, int, int] | None:
    mask = _gray_to_mask(gray)
    left, top, right, bottom = analysis_bbox
    if left >= right or top >= bottom:
        return None
    if x_step <= 0:
        raise ValueError(f"x_step must be positive, got {x_step}")

    if sample_ys is None:
        sample_ys = (
            top + (bottom - top) // 4,
            top + (bottom - top) // 2,
            top + (3 * (bottom - top)) // 4,
        )
    anchor_samples: list[tuple[int, int, int, int]] = []
    for y in sample_ys:
        if y < 0 or y >= mask.shape[0]:
            continue
        row = mask[y, left:right]
        sampled_row = _subsample_binary_row(row, x_step)
        runs = _white_runs(sampled_row)
        if len(runs) < 20:
            continue
        widths = np.array([width * x_step for _, width in runs], dtype=np.float64)
        width_median = float(np.median(widths))
        narrow_width = float(np.median(widths[widths <= width_median]))
        if narrow_width <= 0:
            continue
        classes = ["W" if (width * x_step) >= _SYNC_WIDE_RUN_RATIO * narrow_width else "N" for _, width in runs]
        anchors: list[int] = []
        for index in range(len(runs) - 4):
            if classes[index : index + 5] == ["N", "N", "N", "N", "W"]:
                run_start, run_width = runs[index]
                approx_start = run_start * x_step
                refined_run = _local_white_run(row, approx_start, search_radius=max(x_step * 2, 2))
                if refined_run is None:
                    refined_start = approx_start
                    refined_width = run_width * x_step
                else:
                    refined_start, refined_width = refined_run
                anchors.append(_guarded_sync_anchor_start(left, refined_start, refined_width, narrow_width))
        if len(anchors) >= SYNC_REPEAT_ANCHOR_COUNT:
            anchor_samples.append(tuple(anchors[:SYNC_REPEAT_ANCHOR_COUNT]))

    if not anchor_samples:
        return None

    averaged = np.rint(np.mean(np.array(anchor_samples, dtype=np.float64), axis=0)).astype(int)
    return tuple(int(value) for value in averaged)


FAST_DATA_ANCHOR_COUNT = 3
FAST_DATA_ANCHOR_NARROW_PREFIX = 2  # number of narrow runs before each wide anchor


def detect_data_band_anchor_xs_from_array(
    gray: np.ndarray,
    analysis_bbox: tuple[int, int, int, int],
    *,
    min_band_width: int = 20,
) -> tuple[int, int, int, int] | None:
    """Detect the four broad white data-band starts from a decoded data frame.

    This is a fallback for headerless/data-only starts where sync-based anchor
    detection is unavailable. The detector aggregates white pixels vertically and
    extracts the left edges of the four broad white bands separated by dark gutters.
    """
    mask = _gray_to_mask(gray)
    left, top, right, bottom = analysis_bbox
    if left >= right or top >= bottom:
        return None

    cropped = mask[top:bottom, left:right]
    if cropped.size == 0:
        return None

    column_counts = np.count_nonzero(cropped, axis=0)
    min_white_pixels = max(8, int(round(cropped.shape[0] * 0.18)))

    runs: list[tuple[int, int]] = []
    run_start: int | None = None
    for index, count in enumerate(column_counts):
        if count >= min_white_pixels:
            if run_start is None:
                run_start = index
            continue
        if run_start is not None:
            if index - run_start >= min_band_width:
                runs.append((run_start, index))
            run_start = None
    if run_start is not None and len(column_counts) - run_start >= min_band_width:
        runs.append((run_start, len(column_counts)))

    if len(runs) < 4:
        return None

    widest_runs = sorted(runs, key=lambda run: run[1] - run[0], reverse=True)[:4]
    widest_runs.sort(key=lambda run: run[0])
    return tuple(left + run_start for run_start, _ in widest_runs)


def detect_fast_data_anchor_xs_from_array(
    gray: np.ndarray,
    analysis_bbox: tuple[int, int, int, int],
    sample_ys: tuple[int, ...] | None = None,
) -> tuple[int, int, int, int] | None:
    """Detect the three FAST-data tracksync anchor X positions from a data frame.

    Each FAST data column is preceded by a wide tracksync carrier (≥3× the narrow
    carrier width).  The pattern per repeat is ``[N, N, W]`` where N is one narrow
    data carrier and W is the wide anchor.  Returns the absolute X coordinate of
    the left edge of each of the three anchor runs, or ``None`` if fewer than three
    anchors are found.
    """
    mask = _gray_to_mask(gray)
    left, top, right, bottom = analysis_bbox
    if left >= right or top >= bottom:
        return None

    if sample_ys is None:
        sample_ys = (
            top + (bottom - top) // 4,
            top + (bottom - top) // 2,
            top + (3 * (bottom - top)) // 4,
        )

    anchor_samples: list[tuple[int, int, int]] = []
    for y in sample_ys:
        if y < 0 or y >= mask.shape[0]:
            continue
        row = mask[y, left:right]
        runs = _white_runs(row)
        if len(runs) < 5:
            continue
        widths = np.array([w for _, w in runs], dtype=np.float64)
        width_median = float(np.median(widths))
        narrow_width = float(np.median(widths[widths <= width_median]))
        if narrow_width <= 0:
            continue
        classes = ["W" if w >= _FAST_DATA_WIDE_RUN_RATIO * narrow_width else "N" for w in widths]
        anchors: list[int] = []
        for index in range(len(runs) - FAST_DATA_ANCHOR_NARROW_PREFIX):
            prefix = classes[index : index + FAST_DATA_ANCHOR_NARROW_PREFIX]
            if all(c == "N" for c in prefix) and classes[index + FAST_DATA_ANCHOR_NARROW_PREFIX] == "W":
                run_start, run_width = runs[index + FAST_DATA_ANCHOR_NARROW_PREFIX]
                approx_start = run_start
                refined_run = _local_white_run(row, approx_start, search_radius=2)
                if refined_run is None:
                    refined_start = approx_start
                    refined_width = run_width
                else:
                    refined_start, refined_width = refined_run
                anchors.append(_guarded_sync_anchor_start(left, refined_start, refined_width, narrow_width))
        if len(anchors) >= FAST_DATA_ANCHOR_COUNT:
            anchor_samples.append(tuple(anchors[:FAST_DATA_ANCHOR_COUNT]))

    if not anchor_samples:
        return None

    averaged = np.rint(np.mean(np.array(anchor_samples, dtype=np.float64), axis=0)).astype(int)
    a0, a1, a2 = (int(v) for v in averaged)
    # Extrapolate a virtual 4th anchor one step beyond the 3rd so that
    # carrier_column_geometry produces 4×11 = 44 sampling columns — the same
    # layout expected by the RS line decoder (15 + 15 + 14 bytes per row).
    spacing = round((a2 - a0) / 2)
    a3 = a2 + spacing
    return (a0, a1, a2, a3)


def _load_binary_mask(path: Path) -> np.ndarray:
    return _gray_to_mask(_load_gray_image(path))


def _mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    # Row/column projections instead of np.where: same bbox without materializing every white pixel's coordinates.
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        return None
    cols = np.flatnonzero(mask.any(axis=0))
    return (int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1)


def _classify_sync_kind(mask: np.ndarray, bbox: tuple[int, int, int, int]) -> str:
    left, top, right, bottom = bbox
    x_factor = (right - left) / BYTES_PER_LINE
    y_factor = (bottom - top) / _constants.FRAME_HEIGHT
    sampled_row = bytes(
        _sample_bitplane_rows_from_mask(
            mask,
            bbox,
            x_factor,
            y_factor,
            logical_pixel_sample_points(1),
            _constants.FRAME_HEIGHT // 2,
            1,
        )[0]
    )
    return _classify_sampled_sync_row(sampled_row)


def _classify_sampled_sync_row(sampled_row: bytes) -> str:
    scores = {
        name: sum(left_byte != right_byte for left_byte, right_byte in zip(sampled_row, pattern, strict=True))
        for name, pattern in SYNC_PATTERNS.items()
    }
    best_name, best_score = min(scores.items(), key=lambda item: item[1])
    if best_name == "error":
        best_non_error_score = min(score for name, score in scores.items() if name != "error")
        if best_score > _ERRORSYNC_MAX_MISMATCHES or (best_non_error_score - best_score) < _ERRORSYNC_MIN_MARGIN:
            return min(
                ((name, score) for name, score in scores.items() if name != "error"),
                key=lambda item: item[1],
            )[0]
    return best_name


def _detect_fast_sync_from_mask(mask: np.ndarray, elapsed_ms: float = 0.0) -> FastSyncDetection | None:
    bbox = _mask_bbox(mask)
    if bbox is None:
        return None

    left, top, right, bottom = bbox
    cropped = mask[top:bottom, left:right]
    min_sync_height = max(2 * _constants.FRAME_HEIGHT - 16, _constants.CENTER_CROP_2X_HEIGHT - 16)
    if cropped.shape[0] < min_sync_height or cropped.shape[1] < _FAST_SYNC_MIN_WIDTH:
        return None

    template_row = cropped[cropped.shape[0] // 2]
    row_repeat_ratio = float(np.mean(cropped == template_row[None, :]))
    transition_count = int(np.count_nonzero(template_row[:-1] != template_row[1:]))
    white_ratio = float(cropped.mean())

    if row_repeat_ratio < _FAST_SYNC_MIN_ROW_REPEAT_RATIO:
        return None
    if transition_count < _FAST_SYNC_MIN_TRANSITIONS:
        return None
    if white_ratio < _FAST_SYNC_MIN_WHITE_RATIO or white_ratio > _FAST_SYNC_MAX_WHITE_RATIO:
        return None
    kind = _classify_sync_kind(mask, bbox)

    return FastSyncDetection(
        bbox=bbox,
        kind=kind,
        row_repeat_ratio=row_repeat_ratio,
        transition_count=transition_count,
        white_ratio=white_ratio,
        elapsed_ms=elapsed_ms,
    )


def detect_fast_sync_frame(path: Path) -> FastSyncDetection | None:
    started = perf_counter()
    mask = _load_binary_mask(path)
    elapsed_ms = (perf_counter() - started) * 1000.0
    return _detect_fast_sync_from_mask(mask, elapsed_ms)


def detect_fast_sync_from_mask(mask: np.ndarray) -> FastSyncDetection | None:
    """Detect a sync frame from a pre-binarized boolean mask."""
    return _detect_fast_sync_from_mask(mask)


def detect_fast_sync_from_array(gray: np.ndarray) -> FastSyncDetection | None:
    """Detect a sync frame from a full-resolution grayscale ``(H, W)`` uint8 array."""
    started = perf_counter()
    mask = _gray_to_mask(gray)
    elapsed_ms = (perf_counter() - started) * 1000.0
    return _detect_fast_sync_from_mask(mask, elapsed_ms)


def derive_analysis_bbox_from_sync_frame(
    path: Path, sync_bbox: tuple[int, int, int, int] | None = None
) -> tuple[int, int, int, int]:
    active_bbox = detect_fast_sync_frame(path).bbox if sync_bbox is None else sync_bbox
    mask = _load_binary_mask(path)
    image_height, image_width = mask.shape
    return _derive_analysis_bbox_core(image_width, image_height, active_bbox, mask, path)


def derive_analysis_bbox_from_array(
    gray: np.ndarray,
    sync_bbox: tuple[int, int, int, int] | None = None,
) -> tuple[int, int, int, int]:
    """Derive content bbox from a full-resolution grayscale sync frame array."""
    if sync_bbox is None:
        _sync = detect_fast_sync_from_array(gray)
        active_bbox = _sync.bbox
    else:
        active_bbox = sync_bbox
    mask = gray > 0
    image_height, image_width = mask.shape
    return _derive_analysis_bbox_core(image_width, image_height, active_bbox, mask, Path("sync"))


def _seed_analysis_bbox(
    image_width: int,
    image_height: int,
    active_bbox: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    left, top, right, bottom = active_bbox
    if left >= right or top >= bottom:
        raise ValueError("invalid active bbox")

    target_width = _constants.CENTER_CROP_2X_WIDTH
    if image_width == 720:
        target_width = round(_constants.CENTER_CROP_2X_WIDTH * (720.0 / 768.0))

    max_left = max(0, image_width - target_width)
    max_top = max(0, image_height - _constants.CENTER_CROP_2X_HEIGHT)

    centered_left = ((left + right) - target_width) // 2
    bottom_anchored_top = bottom - _constants.CENTER_CROP_2X_HEIGHT

    clamped_left = min(max(centered_left, 0), max_left)
    clamped_top = min(max(bottom_anchored_top, 0), max_top)
    return (
        clamped_left,
        clamped_top,
        clamped_left + target_width,
        clamped_top + _constants.CENTER_CROP_2X_HEIGHT,
    )


def _score_analysis_bbox_candidate(mask: np.ndarray, bbox: tuple[int, int, int, int]) -> float:
    left, top, right, bottom = bbox
    x_factor = (right - left) / len(FIRSTBLOCK_LINE)
    y_factor = (bottom - top) / _constants.FRAME_HEIGHT
    bitplane = _sample_bitplane_rows_from_mask(
        mask, bbox, x_factor, y_factor, logical_pixel_sample_points(1), 0, _constants.FRAME_HEIGHT
    )
    scores = _line_match_counts(bitplane, FIRSTBLOCK_LINE)
    unique_rows = len({row.tobytes() for row in bitplane})
    # Matching the FIRSTBLOCK template is the primary signal; row diversity is a secondary
    # penalty to reject busy crops that happen to score well on a few lines.
    return float(scores.mean()) * _ANALYSIS_BBOX_MATCH_WEIGHT - float(unique_rows) * _ANALYSIS_BBOX_REPEAT_PENALTY


def _analysis_bbox_content_distance(
    bbox: tuple[int, int, int, int],
    content_bbox: tuple[int, int, int, int] | None,
) -> int:
    if content_bbox is None:
        return 0
    left, top, _, bottom = bbox
    content_left, content_top, _, content_bottom = content_bbox
    return abs(left - content_left) + abs(top - content_top) + abs(bottom - content_bottom)


def _derive_analysis_bbox_core(
    image_width: int,
    image_height: int,
    active_bbox: tuple[int, int, int, int],
    mask: np.ndarray | None,
    source_label: object = None,
) -> tuple[int, int, int, int]:
    seed_bbox = _seed_analysis_bbox(image_width, image_height, active_bbox)
    if mask is None:
        return seed_bbox

    if mask.shape != (image_height, image_width):
        raise ValueError(f"mask shape {mask.shape} does not match image size {(image_height, image_width)}")

    seed_left, seed_top, seed_right, seed_bottom = seed_bbox
    content_bbox = _mask_bbox(mask)
    target_width = seed_right - seed_left
    target_height = seed_bottom - seed_top
    max_left = max(0, image_width - target_width)
    max_top = max(0, image_height - _constants.CENTER_CROP_2X_HEIGHT)
    best_bbox: tuple[int, int, int, int] | None = None
    best_score = float("-inf")
    best_distance = float("inf")
    for left in range(
        max(0, seed_left - ANALYSIS_BBOX_REFINE_X_RADIUS),
        min(seed_left + ANALYSIS_BBOX_REFINE_X_RADIUS + 1, max_left + 1),
    ):
        for top in range(
            max(0, seed_top - ANALYSIS_BBOX_REFINE_Y_RADIUS),
            min(seed_top + ANALYSIS_BBOX_REFINE_Y_RADIUS + 1, max_top + 1),
        ):
            bbox = (left, top, left + target_width, top + target_height)
            score = _score_analysis_bbox_candidate(mask, bbox)
            distance = _analysis_bbox_content_distance(bbox, content_bbox)
            if score > best_score or (score == best_score and distance < best_distance):
                best_score = score
                best_distance = distance
                best_bbox = bbox

    if best_bbox is None:
        raise ValueError(f"unable to derive analysis bbox from sync frame: {source_label}")
    return best_bbox


def _block_scores(bitplane: np.ndarray) -> tuple[tuple[str, ...], tuple[PatternScore, ...]]:
    per_pattern = {name: _line_match_counts(bitplane, pattern) for name, pattern in SYNC_PATTERNS.items()}
    block_labels: list[str] = []
    for block_index in range(_constants.BLOCKS_PER_FRAME):
        start = block_index * BLOCK_HEIGHT
        stop = start + BLOCK_HEIGHT
        best_name = "unknown"
        best_score = -1.0
        for name, scores in per_pattern.items():
            score = float(scores[start:stop].mean())
            if score > best_score:
                best_name = name
                best_score = score
        block_labels.append(best_name)

    pattern_scores = tuple(
        PatternScore(
            name=name,
            average_matches=float(scores.mean()),
            best_line_matches=int(scores.max()),
        )
        for name, scores in per_pattern.items()
    )
    return tuple(block_labels), pattern_scores


def scan_frame(path: Path, bbox: tuple[int, int, int, int] | None = None) -> FrameScan:
    loaded = load_frame(path, bbox=bbox)
    block_labels, pattern_scores = _block_scores(loaded.bitplane)
    dominant_pattern = max(pattern_scores, key=lambda item: item.average_matches).name
    unique_row_count = len({row.tobytes() for row in loaded.bitplane})
    unique_block_count = len(
        {
            loaded.bitplane[index * BLOCK_HEIGHT : (index + 1) * BLOCK_HEIGHT].tobytes()
            for index in range(_constants.BLOCKS_PER_FRAME)
        }
    )
    return FrameScan(
        frame_number=int(path.stem[-4:]),
        path=loaded.path,
        bbox=loaded.bbox,
        marker_bbox=None,
        pattern_scores=pattern_scores,
        block_labels=block_labels,
        dominant_pattern=dominant_pattern,
        unique_row_count=unique_row_count,
        unique_block_count=unique_block_count,
    )


# ── Anchor-based lightweight helpers ─────────────────────────────────────────


def detect_sync_window(scans: list[FrameScan]) -> SyncWindow:
    firstblock_run: list[int] = []
    track_run: list[int] = []
    first_data_frame: int | None = None

    for scan in scans:
        firstblock_score = next(score.average_matches for score in scan.pattern_scores if score.name == "firstblock")
        track_score = next(score.average_matches for score in scan.pattern_scores if score.name == "track")

        if firstblock_score >= _SYNC_WINDOW_FIRSTBLOCK_MIN_SCORE and scan.dominant_pattern == "firstblock":
            firstblock_run.append(scan.frame_number)
            continue

        if (
            firstblock_run
            and scan.unique_row_count <= _SYNC_WINDOW_TRACK_MAX_UNIQUE_ROWS
            and track_score >= _SYNC_WINDOW_TRACK_MIN_SCORE
        ):
            track_run.append(scan.frame_number)
            continue

        if firstblock_run and track_run and scan.unique_row_count > _SYNC_WINDOW_DATA_MIN_UNIQUE_ROWS:
            first_data_frame = scan.frame_number
            break

    return SyncWindow(
        firstblock_start=firstblock_run[0] if firstblock_run else None,
        firstblock_stop=firstblock_run[-1] if firstblock_run else None,
        track_start=track_run[0] if track_run else None,
        track_stop=track_run[-1] if track_run else None,
        first_data_frame=first_data_frame,
    )
