from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image

from . import constants as _constants
from .console_colors import _fmt_elapsed
from .constants import BYTES_PER_LINE

LEVELS_BLACK_POINT = 50
LEVELS_WHITE_POINT = 230
LEVELS_THRESHOLD = 127
NEAR_BINARY_UNIQUE_LEVELS = 8
SMALL_FORWARD_FRAME_SKIP = 32
SEQUENTIAL_VIDEO_RESEEK_INTERVAL = 384
_CARRIER_CONFIDENCE_TO_BYTE = np.array([0x00, 0x80, 0xC0, 0xE0, 0xF0, 0xF8, 0xFC, 0xFE, 0xFF], dtype=np.uint8)
_SEGMENT_WIDTHS = (10, 12, 10, 12)
# Per repeat cell, sampled byte groups start at columns 0, 3, 5 and 8.
# This reproduces the VBS carrier geometry where the four groups have widths 3, 2, 3 and 2 columns.


PROBING_BINARY = "binary"
PROBING_RAW = "raw"
PROBING_CHOICES = (PROBING_BINARY, PROBING_RAW)
_CARRIER_LEVEL_MAX = 8
_LEVEL_IMAGE_CACHE_SIZE = 128
_BRIGHTNESS_VALUES = np.arange(256, dtype=np.float64)
_LEVEL_SAMPLE_STEP = 4
_DARK_LEVEL_MAX = 3.0
_BRIGHT_LEVEL_MIN = 5.0


def validate_sample_effort(sample_effort: int) -> int:
    if sample_effort <= 0:
        raise ValueError(f"sample_effort must be positive, got {sample_effort}")
    if sample_effort % 2 == 0:
        raise ValueError(f"sample_effort must be odd, got {sample_effort}")
    return sample_effort


def validate_probing(probing: str) -> str:
    if probing not in PROBING_CHOICES:
        raise ValueError(f"probing must be one of {', '.join(PROBING_CHOICES)}, got {probing!r}")
    return probing


_SEGMENT_X_OFFSETS = (0, 3, 5, 8)
_KNOWN_WHITE_SEGMENT_START_COLUMNS = (0, 10, 22, 32)
PROGRESSIVE_PAIR_STEP_MIN_DIFF = 2.0
PROGRESSIVE_PAIR_TEXTURE_MIN_DIFF = 2.0
PROGRESSIVE_PAIR_MAX_RELATIVE_DIFF = 0.4
PROGRESSIVE_PAIR_MIN_DUPLICATED_RATIO = 0.72
PROGRESSIVE_PAIR_MIN_EVALUATED = 12
VBS_TOP_WHITE_MARKER_SAMPLE_WIDTH = 160
_OPENCV_LOGGING_LOCK = Lock()
_opencv_logging_states: dict[int, tuple[object, int, int]] = {}


def _acquire_opencv_logging(cv2) -> None:
    logging_backend = cv2.utils.logging
    backend_key = id(logging_backend)
    with _OPENCV_LOGGING_LOCK:
        state = _opencv_logging_states.get(backend_key)
        if state is None or state[0] is not logging_backend:
            original_log_level = logging_backend.getLogLevel()
            logging_backend.setLogLevel(logging_backend.LOG_LEVEL_ERROR)
            _opencv_logging_states[backend_key] = (logging_backend, 1, original_log_level)
            return
        _opencv_logging_states[backend_key] = (logging_backend, state[1] + 1, state[2])


def _release_opencv_logging(cv2) -> None:
    logging_backend = cv2.utils.logging
    backend_key = id(logging_backend)
    with _OPENCV_LOGGING_LOCK:
        state = _opencv_logging_states.get(backend_key)
        if state is None or state[0] is not logging_backend:
            return
        remaining_users = state[1] - 1
        if remaining_users > 0:
            _opencv_logging_states[backend_key] = (logging_backend, remaining_users, state[2])
            return
        logging_backend.setLogLevel(state[2])
        del _opencv_logging_states[backend_key]


VBS_TOP_WHITE_MARKER_MIN_PREFIX_WHITE = 96
VBS_TOP_WHITE_MARKER_CONFIRM_ROWS = 3
VBS_TOP_WHITE_MARKER_MAX_FOLLOWING_WHITE = 8
VBS_TOP_WHITE_MARKER_SHIFT = 2
TBC_MAX_X_SHIFT = 32
TBC_PROFILE_BLUR_WIDTH = 31
TBC_MEDIAN_RADIUS = 7
TBC_MIN_TEMPLATE_STD = 1e-6
TBC_ROW_OFFSET_CACHE_SIZE = 512


def anchor_xs_to_analysis_bbox(
    anchor_xs: tuple[int, int, int, int],
    y0: int,
    y1: int,
) -> tuple[int, int, int, int]:
    a0, _a1, _a2, a3 = anchor_xs
    repeat_width = (a3 - a0) / 3.0
    return (a0, y0, int(round(a3 + repeat_width)), y1)


def nonzero_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        return None
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def validate_levels_range(levels: tuple[int, int]) -> tuple[int, int]:
    black_point, white_point = levels
    if not (0 <= black_point <= 255):
        raise ValueError(f"levels black point must be in 0..255, got {black_point}")
    if not (0 <= white_point <= 255):
        raise ValueError(f"levels white point must be in 0..255, got {white_point}")
    if black_point >= white_point:
        raise ValueError(f"levels black point must be smaller than white point, got {black_point},{white_point}")
    return levels


@dataclass(frozen=True)
class LoadedFrame:
    path: Path
    bbox: tuple[int, int, int, int]
    bitplane: np.ndarray
    mask: np.ndarray
    x_factor: float
    y_factor: float
    logical_row_capacity: int
    sample_points: tuple[tuple[float, float], ...]
    anchor_xs: tuple[int, int, int, int] | None = None
    row_x_offsets: np.ndarray | None = None
    level_image: np.ndarray | None = None

    def sample_rows(
        self,
        start_row: int,
        row_count: int,
        row_phase: int = 0,
        *,
        sample_y_shift: float = 0.0,
    ) -> np.ndarray:
        if start_row < 0:
            raise ValueError(f"start_row must be >= 0, got {start_row}")
        if row_count < 0:
            raise ValueError(f"row_count must be >= 0, got {row_count}")
        return _sample_bitplane_rows_from_mask(
            self.mask,
            self.bbox,
            self.x_factor,
            self.y_factor,
            self.sample_points,
            start_row,
            row_count,
            row_phase,
            anchor_xs=self.anchor_xs,
            sample_y_shift=sample_y_shift,
            row_x_offsets=self.row_x_offsets,
            level_image=self.level_image,
        )


@dataclass(frozen=True)
class FrameLayout:
    """Decode geometry uniquely defined by four sync-column X anchors and a vertical span.

    Replaces the old :class:`tuple`-bbox representation.  *anchor_xs* are the
    absolute pixel X coordinates of the four sync-column left edges (one per
    repeat cell).  *y0* and *y1* are the top and bottom (exclusive) of the
    VBS data region in the **source** image coordinate system.
    """

    anchor_xs: tuple[int, int, int, int]
    y0: int
    y1: int

    def to_analysis_bbox(self) -> tuple[int, int, int, int]:
        """Derive a backwards-compatible decode window from this layout."""
        return anchor_xs_to_analysis_bbox(self.anchor_xs, self.y0, self.y1)


@dataclass(frozen=True)
class ProgressiveFrameDetection:
    is_progressive: bool
    duplicated_pair_ratio: float
    median_pair_difference: float
    median_step_difference: float
    evaluated_pairs: int


@dataclass(frozen=True)
class _BitplaneSamplingOptions:
    row_phase: int = 0
    anchor_xs: tuple[int, ...] | None = None
    sample_y_shift: float = 0.0
    row_x_offsets: np.ndarray | None = None
    white_segment_start_columns: tuple[int, ...] = _KNOWN_WHITE_SEGMENT_START_COLUMNS
    level_image: np.ndarray | None = None


@lru_cache(maxsize=32)
def logical_pixel_sample_points(sample_effort: int) -> tuple[tuple[float, float], ...]:
    sample_effort = validate_sample_effort(sample_effort)
    step = 1.0 / (sample_effort + 1)
    return tuple(((index + 1) * step, 0.50) for index in range(sample_effort))


def centered_bbox(
    image_size: tuple[int, int], width: int | None = None, height: int | None = None
) -> tuple[int, int, int, int]:
    image_width, image_height = image_size
    if width is None:
        width = _constants.CENTER_CROP_2X_WIDTH
    if height is None:
        height = _constants.CENTER_CROP_2X_HEIGHT
    if width == _constants.CENTER_CROP_2X_WIDTH and image_width == 720:
        width = round(_constants.CENTER_CROP_2X_WIDTH * (720.0 / 768.0))
    left = (image_width - width) // 2
    top = (image_height - height) // 2
    return (left, top, left + width, top + height)


def _load_gray_image(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("L"), dtype=np.uint8)


def _load_rgb_image(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"), dtype=np.uint8)


def _apply_levels(
    gray: np.ndarray, black_point: int = LEVELS_BLACK_POINT, white_point: int = LEVELS_WHITE_POINT
) -> np.ndarray:
    scaled = (gray.astype(np.float32) - float(black_point)) * (255.0 / max(1, white_point - black_point))
    return np.clip(scaled, 0, 255).astype(np.uint8)


def _gray_to_mask(gray: np.ndarray) -> np.ndarray:
    unique_count = int(np.count_nonzero(np.bincount(gray.ravel())))
    if unique_count <= NEAR_BINARY_UNIQUE_LEVELS:
        return gray > 0
    leveled = _apply_levels(gray)
    return leveled >= LEVELS_THRESHOLD


def _mask_from_gray(gray: np.ndarray, *, already_binary: bool = False) -> np.ndarray:
    if already_binary:
        return gray != 0
    return _gray_to_mask(gray)


def _binarize_video_gray(gray: np.ndarray, levels: tuple[int, int] | None = None) -> np.ndarray:
    if levels is not None:
        black_point, white_point = validate_levels_range(levels)
        return np.where(_apply_levels(gray, black_point, white_point) >= LEVELS_THRESHOLD, 255, 0).astype(np.uint8)

    import cv2

    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def _video_level_image(gray: np.ndarray, levels: tuple[int, int] | None = None) -> np.ndarray:
    """Raw brightness as carrier levels 0..8 that keep the binarization's decision per pixel.

    Brightness at or below the threshold (Otsu, or the midpoint of explicit ``levels``) maps to
    levels 0..3 and brightness above it to 5..8, scaled towards the mean brightness of the dark
    and bright classes. Level 4 is never produced: a cell at level 4 is equally far from black and
    white, and the nibble matcher would then resolve the tie towards its first pattern instead of
    the threshold (measured on fotaq_3_q40: 642 instead of 487 bad sectors).
    """
    import cv2

    gray = np.ascontiguousarray(gray)
    if levels is not None:
        black_level, white_level = (float(value) for value in validate_levels_range(levels))
        threshold = (black_level + white_level) / 2.0
    else:
        # Class levels are frame-wide statistics; every 4th row and column estimates them closely.
        sample = np.ascontiguousarray(gray[::_LEVEL_SAMPLE_STEP, ::_LEVEL_SAMPLE_STEP])
        threshold, _ = cv2.threshold(sample, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        split = int(threshold) + 1
        histogram = cv2.calcHist([sample], [0], None, [256], [0, 256]).ravel().astype(np.float64)
        dark_count = histogram[:split].sum()
        bright_count = histogram[split:].sum()
        black_level = float(histogram[:split] @ _BRIGHTNESS_VALUES[:split] / dark_count) if dark_count else 0.0
        white_level = float(histogram[split:] @ _BRIGHTNESS_VALUES[split:] / bright_count) if bright_count else 255.0
    threshold = float(threshold)
    dark = (_BRIGHTNESS_VALUES - black_level) * (_DARK_LEVEL_MAX / max(1.0, threshold - black_level))
    bright = _BRIGHT_LEVEL_MIN + (_BRIGHTNESS_VALUES - threshold) * (
        (_CARRIER_LEVEL_MAX - _BRIGHT_LEVEL_MIN) / max(1.0, white_level - threshold)
    )
    is_dark = threshold >= _BRIGHTNESS_VALUES
    scaled = np.where(is_dark, np.minimum(dark, _DARK_LEVEL_MAX), np.maximum(bright, _BRIGHT_LEVEL_MIN))
    lut = np.clip(np.rint(scaled), 0, _CARRIER_LEVEL_MAX).astype(np.uint8)
    return cv2.LUT(gray, lut)


def find_active_bbox(path: Path) -> tuple[int, int, int, int]:
    array = _load_rgb_image(path)
    mask = np.any(array != 0, axis=2)
    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        raise ValueError(f"frame has no active image area: {path}")

    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def _validate_bbox(gray: np.ndarray, bbox: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    left, top, right, bottom = bbox
    image_height, image_width = gray.shape
    if left < 0 or top < 0 or right > image_width or bottom > image_height:
        raise ValueError(f"bbox {bbox} is outside image bounds {(image_width, image_height)}")
    if left >= right or top >= bottom:
        raise ValueError(f"invalid bbox {bbox}")
    return bbox


def _tighten_bbox_to_active_content(gray: np.ndarray, bbox: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    left, top, right, bottom = _validate_bbox(gray, bbox)
    cropped = gray[top:bottom, left:right]
    active_mask = _gray_to_mask(cropped)
    ys, xs = np.where(active_mask)
    if xs.size == 0 or ys.size == 0:
        return bbox
    return (
        left + int(xs.min()),
        top + int(ys.min()),
        left + int(xs.max()) + 1,
        top + int(ys.max()) + 1,
    )


def detect_progressive_raw_frame(
    gray: np.ndarray,
    bbox: tuple[int, int, int, int],
) -> ProgressiveFrameDetection:
    left, top, right, bottom = _tighten_bbox_to_active_content(gray, bbox)
    cropped = gray[top:bottom, left:right].astype(np.float32, copy=False)
    if cropped.shape[0] < 8 or cropped.shape[1] < 32:
        return ProgressiveFrameDetection(False, 0.0, 0.0, 0.0, 0)

    trim_y = min(max(2, cropped.shape[0] // 20), max(0, (cropped.shape[0] - 4) // 2))
    if trim_y % 2:
        trim_y -= 1
    trim_x = min(max(4, cropped.shape[1] // 20), max(0, (cropped.shape[1] - 16) // 2))
    if trim_y > 0 and cropped.shape[0] - (2 * trim_y) >= 4:
        cropped = cropped[trim_y:-trim_y, :]
    if trim_x > 0 and cropped.shape[1] - (2 * trim_x) >= 16:
        cropped = cropped[:, trim_x:-trim_x]
    if cropped.shape[0] % 2:
        cropped = cropped[:-1, :]
    if cropped.shape[0] < 6:
        return ProgressiveFrameDetection(False, 0.0, 0.0, 0.0, 0)

    even_rows = cropped[0::2]
    odd_rows = cropped[1::2]
    pair_count = min(len(even_rows), len(odd_rows))
    if pair_count < 3:
        return ProgressiveFrameDetection(False, 0.0, 0.0, 0.0, 0)
    even_rows = even_rows[:pair_count]
    odd_rows = odd_rows[:pair_count]

    pair_diff = np.mean(np.abs(even_rows - odd_rows), axis=1)
    same_parity_step_diff = 0.5 * (
        np.mean(np.abs(even_rows[:-1] - even_rows[1:]), axis=1) + np.mean(np.abs(odd_rows[:-1] - odd_rows[1:]), axis=1)
    )
    horizontal_texture = 0.5 * (
        np.mean(np.abs(np.diff(even_rows[:-1], axis=1)), axis=1)
        + np.mean(np.abs(np.diff(odd_rows[:-1], axis=1)), axis=1)
    )

    pair_diff = pair_diff[:-1]
    valid_pairs = (same_parity_step_diff >= PROGRESSIVE_PAIR_STEP_MIN_DIFF) & (
        horizontal_texture >= PROGRESSIVE_PAIR_TEXTURE_MIN_DIFF
    )
    if not np.any(valid_pairs):
        return ProgressiveFrameDetection(False, 0.0, 0.0, 0.0, 0)

    pair_diff = pair_diff[valid_pairs]
    same_parity_step_diff = same_parity_step_diff[valid_pairs]
    relative_diff = pair_diff / np.maximum(same_parity_step_diff, 1.0)
    duplicated_pair_ratio = float(np.mean(relative_diff <= PROGRESSIVE_PAIR_MAX_RELATIVE_DIFF))
    median_pair_difference = float(np.median(pair_diff))
    median_step_difference = float(np.median(same_parity_step_diff))
    evaluated_pairs = int(pair_diff.size)
    is_progressive = (
        evaluated_pairs >= PROGRESSIVE_PAIR_MIN_EVALUATED
        and duplicated_pair_ratio >= PROGRESSIVE_PAIR_MIN_DUPLICATED_RATIO
        and median_pair_difference < median_step_difference
    )
    return ProgressiveFrameDetection(
        is_progressive=is_progressive,
        duplicated_pair_ratio=duplicated_pair_ratio,
        median_pair_difference=median_pair_difference,
        median_step_difference=median_step_difference,
        evaluated_pairs=evaluated_pairs,
    )


def refine_bbox_top_to_first_white_row(
    gray: np.ndarray,
    bbox: tuple[int, int, int, int],
    *,
    already_binary: bool = False,
) -> tuple[int, int, int, int]:
    left, top, right, bottom = _validate_bbox(gray, bbox)
    cropped = _mask_from_gray(gray, already_binary=already_binary)[top:bottom, left:right]
    if cropped.size == 0:
        return bbox

    min_white_pixels = max(8, (right - left) // 64)
    white_counts = np.count_nonzero(cropped, axis=1)
    candidate_rows = np.flatnonzero(white_counts >= min_white_pixels)
    if candidate_rows.size == 0:
        return bbox

    resolved_row = int(candidate_rows[0])
    for row_index in candidate_rows:
        if row_index + 1 < white_counts.size and white_counts[row_index + 1] >= min_white_pixels:
            resolved_row = int(row_index)
            break

    bbox_height = bottom - top
    resolved_top = min(top + resolved_row, gray.shape[0] - bbox_height)
    if resolved_top == top:
        return bbox
    return (left, resolved_top, right, resolved_top + bbox_height)


def detect_vbs_top_white_marker_shift(
    gray: np.ndarray,
    bbox: tuple[int, int, int, int],
    *,
    already_binary: bool = False,
) -> int:
    left, top, right, bottom = _validate_bbox(gray, bbox)
    sample_width = min(VBS_TOP_WHITE_MARKER_SAMPLE_WIDTH, right - left)
    sample_rows = min(1 + VBS_TOP_WHITE_MARKER_CONFIRM_ROWS, bottom - top)
    if sample_width < VBS_TOP_WHITE_MARKER_MIN_PREFIX_WHITE or sample_rows < 2:
        return 0

    cropped = _mask_from_gray(gray, already_binary=already_binary)[top : top + sample_rows, left : left + sample_width]
    if cropped.size == 0:
        return 0

    first_row = cropped[0]
    first_black = np.flatnonzero(~first_row)
    prefix_white = cropped.shape[1] if first_black.size == 0 else int(first_black[0])
    if prefix_white < min(cropped.shape[1], VBS_TOP_WHITE_MARKER_MIN_PREFIX_WHITE):
        return 0

    following_white_counts = np.count_nonzero(cropped[1:], axis=1)
    if np.any(following_white_counts > VBS_TOP_WHITE_MARKER_MAX_FOLLOWING_WHITE):
        return 0

    return VBS_TOP_WHITE_MARKER_SHIFT


def detect_tbc_row_x_offsets(
    mask: np.ndarray,
    bbox: tuple[int, int, int, int],
    anchor_xs: tuple[int, ...] | None,
    slot_indices: tuple[int, ...] | None = None,
) -> np.ndarray | None:
    if anchor_xs is None:
        return None
    left, top, right, bottom = _validate_bbox(mask.view(np.uint8), bbox)
    cropped = mask[top:bottom, left:right].astype(np.float32)
    if cropped.size == 0 or cropped.shape[1] <= TBC_PROFILE_BLUR_WIDTH:
        return None

    active_rows = np.ones(cropped.shape[0], dtype=bool)
    if slot_indices is not None:
        active_rows[:] = False
        y_factor = (bottom - top) / float(_constants.FRAME_HEIGHT)
        row_margin = max(TBC_MEDIAN_RADIUS, int(math.ceil(2.0 * y_factor)))
        for slot_index in slot_indices:
            if not 0 <= slot_index < _constants.BLOCKS_PER_FRAME:
                continue
            logical_start = slot_index * _constants.BLOCK_HEIGHT
            logical_stop = min(_constants.FRAME_HEIGHT, logical_start + _constants.BLOCK_HEIGHT)
            source_start = max(0, int(math.floor(logical_start * y_factor)) - row_margin)
            source_stop = min(cropped.shape[0], int(math.ceil(logical_stop * y_factor)) + row_margin)
            active_rows[source_start:source_stop] = True
        if not np.any(active_rows):
            return None

    column_profile = cropped.mean(axis=0)
    blur_kernel = np.ones(TBC_PROFILE_BLUR_WIDTH, dtype=np.float32) / float(TBC_PROFILE_BLUR_WIDTH)
    template = column_profile - np.convolve(column_profile, blur_kernel, mode="same")
    template_std = float(template.std())
    if template_std <= TBC_MIN_TEMPLATE_STD:
        return None
    template = (template - float(template.mean())) / template_std

    row_stds = cropped.std(axis=1)
    valid_rows = (row_stds > TBC_MIN_TEMPLATE_STD) & active_rows
    normalized_rows = np.zeros_like(cropped, dtype=np.float32)
    normalized_rows[valid_rows] = (cropped[valid_rows] - cropped[valid_rows].mean(axis=1, keepdims=True)) / row_stds[
        valid_rows, None
    ].astype(np.float32)

    shift_values = np.arange(-TBC_MAX_X_SHIFT, TBC_MAX_X_SHIFT + 1, dtype=np.int32)
    shift_scores = np.full((cropped.shape[0], shift_values.size), -np.inf, dtype=np.float32)
    template = template.astype(np.float32, copy=False)
    for shift_index, shift in enumerate(shift_values):
        shift_int = int(shift)
        if shift_int < 0:
            row_view = normalized_rows[:, -shift_int:]
            template_slice = template[: row_view.shape[1]]
        elif shift_int > 0:
            row_view = normalized_rows[:, :-shift_int]
            template_slice = template[shift_int:]
        else:
            row_view = normalized_rows
            template_slice = template
        if row_view.shape[1] >= TBC_PROFILE_BLUR_WIDTH:
            shift_scores[:, shift_index] = (row_view @ template_slice) / float(row_view.shape[1])
    shift_scores[~valid_rows, :] = -np.inf
    row_offsets = -shift_values[np.argmax(shift_scores, axis=1)]
    row_offsets[~valid_rows] = 0

    smoothed = row_offsets.copy()
    for row_index in np.flatnonzero(active_rows):
        start = max(0, row_index - TBC_MEDIAN_RADIUS)
        stop = min(smoothed.size, row_index + TBC_MEDIAN_RADIUS + 1)
        smoothed[row_index] = int(np.median(row_offsets[start:stop]))
    if not np.any(smoothed):
        return None

    full_offsets = np.zeros(mask.shape[0], dtype=np.int32)
    full_offsets[top:bottom] = smoothed
    return full_offsets


@lru_cache(maxsize=512)
def carrier_column_geometry(
    left: int,
    right: int,
    anchor_xs: tuple[int, ...] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if anchor_xs is not None:
        anchor_count = len(anchor_xs)
        if anchor_count not in (3, 4):
            raise ValueError(f"expected 3 or 4 sync anchors, got {anchor_xs}")
        anchor_values = np.array(anchor_xs, dtype=np.float64)
        repeat_width = (
            float(np.median(np.diff(anchor_values)))
            if np.all(np.diff(anchor_values) > 0)
            else (right - left) / float(anchor_count)
        )
        group_edges = np.concatenate((anchor_values, np.array([anchor_values[-1] + repeat_width], dtype=np.float64)))
        column_lefts: list[float] = []
        column_rights: list[float] = []
        for repeat_index in range(anchor_count):
            repeat_column_edges = np.linspace(
                group_edges[repeat_index], group_edges[repeat_index + 1], 12, dtype=np.float64
            )
            column_lefts.extend(repeat_column_edges[:-1].tolist())
            column_rights.extend(repeat_column_edges[1:].tolist())
        return (
            np.array(column_lefts, dtype=np.float64),
            np.array(column_rights, dtype=np.float64),
            np.array(group_edges, dtype=np.float64),
        )

    base_edges = np.linspace(left, right, BYTES_PER_LINE + 1, dtype=np.float64)
    column_lefts: list[float] = []
    column_rights: list[float] = []
    group_edges: list[float] = [float(base_edges[0] + _SEGMENT_X_OFFSETS[0])]
    start = 0
    for segment_index, segment_width in enumerate(_SEGMENT_WIDTHS):
        stop = start + segment_width
        shifted_edges = np.linspace(
            base_edges[start] + _SEGMENT_X_OFFSETS[segment_index],
            base_edges[stop] + _SEGMENT_X_OFFSETS[segment_index],
            segment_width + 1,
            dtype=np.float64,
        )
        column_lefts.extend(shifted_edges[:-1].tolist())
        column_rights.extend(shifted_edges[1:].tolist())
        if segment_index < len(_SEGMENT_WIDTHS) - 1:
            group_edges.append(float(shifted_edges[-1]))
        start = stop
    group_edges.append(float(base_edges[-1] + _SEGMENT_X_OFFSETS[-1]))
    return (
        np.array(column_lefts, dtype=np.float64),
        np.array(column_rights, dtype=np.float64),
        np.array(group_edges, dtype=np.float64),
    )


@lru_cache(maxsize=512)
def _sampling_column_indices(
    image_width: int,
    left: int,
    right: int,
    sample_points: tuple[tuple[float, float], ...],
    anchor_xs: tuple[int, int, int, int] | None = None,
) -> tuple[np.ndarray, ...]:
    column_lefts_arr, column_rights_arr, _ = carrier_column_geometry(left, right, anchor_xs)
    column_widths = column_rights_arr - column_lefts_arr
    indices: list[np.ndarray] = []
    for x_rel, _ in sample_points:
        x_idx = np.floor(column_lefts_arr + column_widths * x_rel).astype(np.int32)
        x_idx = np.clip(x_idx, left, right - 1)
        x_idx = np.clip(x_idx, 0, image_width - 1)
        indices.append(x_idx)
    return tuple(indices)


def _logical_row_capacity(
    mask: np.ndarray,
    bbox: tuple[int, int, int, int],
    y_factor: float,
    sample_points: tuple[tuple[float, float], ...],
) -> int:
    _, top, _, _ = bbox
    image_height = mask.shape[0]
    max_probe_y = max(y_rel for _, y_rel in sample_points)
    max_source_y = math.nextafter(float(image_height), float("-inf"))
    max_row_index = math.floor((max_source_y - top - y_factor * max_probe_y) / y_factor)
    return max(0, max_row_index + 1)


def _sample_bitplane_rows_from_mask(  # noqa: PLR0913
    mask: np.ndarray,
    bbox: tuple[int, int, int, int],
    x_factor: float,
    y_factor: float,
    sample_points: tuple[tuple[float, float], ...],
    start_row: int,
    row_count: int,
    row_phase: int = 0,
    *,
    anchor_xs: tuple[int, ...] | None = None,
    sample_y_shift: float = 0.0,
    row_x_offsets: np.ndarray | None = None,
    white_segment_start_columns: tuple[int, ...] = _KNOWN_WHITE_SEGMENT_START_COLUMNS,
    options: _BitplaneSamplingOptions | None = None,
    level_image: np.ndarray | None = None,
) -> np.ndarray:
    sampling_options = (
        _BitplaneSamplingOptions(
            row_phase=row_phase,
            anchor_xs=anchor_xs,
            sample_y_shift=sample_y_shift,
            row_x_offsets=row_x_offsets,
            white_segment_start_columns=white_segment_start_columns,
            level_image=level_image,
        )
        if options is None
        else options
    )
    return _sample_bitplane_rows_from_mask_impl(
        mask,
        bbox,
        x_factor,
        y_factor,
        sample_points,
        start_row,
        row_count,
        sampling_options,
    )


def _sample_bitplane_rows_from_mask_impl(
    mask: np.ndarray,
    bbox: tuple[int, int, int, int],
    x_factor: float,
    y_factor: float,
    sample_points: tuple[tuple[float, float], ...],
    start_row: int,
    row_count: int,
    options: _BitplaneSamplingOptions,
) -> np.ndarray:
    """Sample logical VBS rows directly from the source frame.

    The decoder keeps the original frame untouched and projects carrier cells directly
    onto the source bbox using ``x_factor``/``y_factor``.

    ``row_phase`` shifts the probe positions relative to the fixed logical 17-row block
    windows. Unlike the old resize-based path, this changes sampling phase without moving
    block boundaries, so a positive alignment phase does not inherently drop the first
    visual block.
    """
    if row_count == 0:
        return np.zeros((0, BYTES_PER_LINE), dtype=np.uint8)

    left, top, right, _ = bbox
    image_height, image_width = mask.shape
    logical_rows = start_row + np.arange(row_count, dtype=np.float64) - float(options.row_phase)
    min_probe_y = min(y_rel + options.sample_y_shift for _, y_rel in sample_points)
    max_probe_y = max(y_rel + options.sample_y_shift for _, y_rel in sample_points)
    min_source_y = top + (float(start_row) - float(options.row_phase) + min_probe_y) * y_factor
    max_source_y = top + (float(start_row + row_count - 1) - float(options.row_phase) + max_probe_y) * y_factor
    if min_source_y < 0 or max_source_y >= image_height:
        raise ValueError(
            f"requested logical rows {start_row}:{start_row + row_count} "
            f"with row_phase={options.row_phase} exceed source bounds"
        )
    x_indices = _sampling_column_indices(image_width, left, right, sample_points, options.anchor_xs)

    y_indices: list[np.ndarray] = []
    for _, y_rel in sample_points:
        y_idx = np.floor(top + (logical_rows + y_rel + options.sample_y_shift) * y_factor).astype(np.int32)
        y_indices.append(np.clip(y_idx, 0, image_height - 1))

    # Binary probing counts white probes; raw probing sums carrier levels (0..8) of the probes.
    source = mask if options.level_image is None else options.level_image
    votes = np.zeros((row_count, BYTES_PER_LINE), dtype=np.uint16)
    if options.row_x_offsets is None:
        for y_idx, x_idx in zip(y_indices, x_indices, strict=True):
            votes += source[y_idx[:, None], x_idx[None, :]].astype(np.uint16)
    else:
        for y_idx, x_idx in zip(y_indices, x_indices, strict=True):
            row_offsets = options.row_x_offsets[y_idx].astype(np.int32)
            sample_x_idx = np.clip(x_idx[None, :] + row_offsets[:, None], 0, image_width - 1)
            votes += source[y_idx[:, None], sample_x_idx].astype(np.uint16)

    # Map raw vote counts (or summed levels) onto the 0..8 confidence LUT domain regardless of
    # how many source probes were used for this sample effort.
    full_scale = float(len(sample_points)) * (1.0 if options.level_image is None else _CARRIER_LEVEL_MAX)
    confidence = np.rint(votes.astype(np.float32) * (8.0 / full_scale)).astype(np.int32)
    confidence = np.clip(confidence, 0, 8)
    mono = _CARRIER_CONFIDENCE_TO_BYTE[confidence]
    mono[:, list(options.white_segment_start_columns)] = 0xFF
    if mono.shape != (row_count, BYTES_PER_LINE):
        raise ValueError(f"unexpected bitplane shape {mono.shape}")
    return mono


def _sample_frame_from_mask(
    mask: np.ndarray,
    bbox: tuple[int, int, int, int],
    path: Path,
    sample_effort: int = 1,
    include_bitplane: bool = True,
    anchor_xs: tuple[int, ...] | None = None,
    tbc: bool = False,
    row_x_offsets: np.ndarray | None = None,
    tbc_slot_indices: tuple[int, ...] | None = None,
    level_image: np.ndarray | None = None,
) -> LoadedFrame:
    left, top, right, bottom = _validate_bbox(mask.view(np.uint8), bbox)
    x_factor = (right - left) / BYTES_PER_LINE
    y_factor = (bottom - top) / _constants.FRAME_HEIGHT
    sample_points = logical_pixel_sample_points(sample_effort)
    logical_row_capacity = _logical_row_capacity(mask, bbox, y_factor, sample_points)
    if row_x_offsets is None and tbc:
        row_x_offsets = detect_tbc_row_x_offsets(mask, bbox, anchor_xs, tbc_slot_indices)
    if include_bitplane:
        # Forcibly set the first column of each repeat group to 0xFF so the
        # sync carrier columns are treated as all-white by downstream decoders.
        white_cols = _KNOWN_WHITE_SEGMENT_START_COLUMNS
        bitplane = _sample_bitplane_rows_from_mask(
            mask,
            bbox,
            x_factor,
            y_factor,
            sample_points,
            0,
            _constants.FRAME_HEIGHT,
            anchor_xs=anchor_xs,
            row_x_offsets=row_x_offsets,
            white_segment_start_columns=white_cols,
            level_image=level_image,
        )
    else:
        bitplane = np.zeros((0, BYTES_PER_LINE), dtype=np.uint8)
    return LoadedFrame(
        path=path,
        bbox=bbox,
        bitplane=bitplane,
        mask=mask,
        x_factor=x_factor,
        y_factor=y_factor,
        logical_row_capacity=logical_row_capacity,
        sample_points=sample_points,
        anchor_xs=anchor_xs,
        row_x_offsets=row_x_offsets,
        level_image=level_image,
    )


def load_frame(
    path: Path,
    bbox: tuple[int, int, int, int] | None = None,
    sample_effort: int = 1,
    include_bitplane: bool = True,
) -> LoadedFrame:
    gray = _load_gray_image(path)
    if bbox is None:
        bbox = find_active_bbox(path)

    return _sample_frame_from_mask(
        _gray_to_mask(gray), bbox, path, sample_effort=sample_effort, include_bitplane=include_bitplane
    )


def _load_frame_from_gray(
    gray: np.ndarray,
    path: Path,
    bbox: tuple[int, int, int, int],
    sample_effort: int = 1,
    include_bitplane: bool = True,
    anchor_xs: tuple[int, int, int, int] | None = None,
    *,
    already_binary: bool = False,
    tbc: bool = False,
    tbc_slot_indices: tuple[int, ...] | None = None,
    level_image: np.ndarray | None = None,
) -> LoadedFrame:
    """Build a :class:`LoadedFrame` from a full-resolution grayscale ``(H, W)`` uint8 array.

    Used by :class:`VideoFileSource` and array-based variants of sync-scan helpers. With
    ``level_image`` the bitplane cells come from carrier levels instead of the binary mask.
    """
    return _sample_frame_from_mask(
        _mask_from_gray(gray, already_binary=already_binary),
        bbox,
        path,
        sample_effort=sample_effort,
        include_bitplane=include_bitplane,
        anchor_xs=anchor_xs,
        tbc=tbc,
        tbc_slot_indices=tbc_slot_indices,
        level_image=level_image,
    )


def _lru_put(cache: OrderedDict, key: tuple[str, int], value: object) -> None:
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > _LEVEL_IMAGE_CACHE_SIZE:
        cache.popitem(last=False)


def _level_image_matching_frame(level_image: np.ndarray | None, gray: np.ndarray) -> np.ndarray | None:
    """Level image in the geometry of ``gray``; a field's levels are line-doubled like ``load_gray``."""
    if level_image is None or level_image.shape == gray.shape:
        return level_image
    if level_image.shape[1] == gray.shape[1] and level_image.shape[0] * 2 == gray.shape[0]:
        return np.repeat(level_image, 2, axis=0)
    raise ValueError(f"level image shape {level_image.shape} does not match frame shape {gray.shape}")


def _interlaced_display_bbox_to_field_bbox(bbox: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    left, top, right, bottom = bbox
    return (left, (top + 1) // 2, right, (bottom + 1) // 2)


class FrameSource:
    """Abstract source of video frames backed by a PNG directory or a video file."""

    def frame_numbers(self) -> list[int]:
        raise NotImplementedError

    def has_frame(self, n: int) -> bool:
        raise NotImplementedError

    def load_gray(self, n: int) -> np.ndarray:
        """Return full-resolution grayscale frame *n* as a ``(H, W)`` uint8 array."""
        raise NotImplementedError

    def load_frame(self, n: int, bbox: tuple[int, int, int, int]) -> LoadedFrame:
        raise NotImplementedError

    def build_loaded_frame(
        self,
        n: int,
        gray: np.ndarray,
        bbox: tuple[int, int, int, int],
        *,
        anchor_xs: tuple[int, int, int, int] | None = None,
        already_binary: bool = False,
        tbc: bool = False,
        tbc_slot_indices: tuple[int, ...] | None = None,
    ) -> LoadedFrame:
        """Build a :class:`LoadedFrame` from an already-loaded gray array and apply damage.

        This is the single canonical place for constructing a LoadedFrame from a gray
        image when the source is already known. All callers that hold both a *source*
        and a *gray* array should use this method instead of calling
        ``_load_frame_from_gray`` directly.
        """
        try:
            frame_path = Path(self.label(n))
        except NotImplementedError:
            frame_path = Path(str(n))
        if tbc:
            mask = _mask_from_gray(gray, already_binary=already_binary)
            row_x_offsets = self._cached_tbc_row_x_offsets(n, mask, bbox, anchor_xs, tbc_slot_indices)
            return _sample_frame_from_mask(
                mask,
                bbox,
                frame_path,
                anchor_xs=anchor_xs,
                row_x_offsets=row_x_offsets,
                tbc_slot_indices=tbc_slot_indices,
            )
        loaded = _load_frame_from_gray(
            gray,
            frame_path,
            bbox,
            anchor_xs=anchor_xs,
            already_binary=already_binary,
            tbc=tbc,
        )
        return loaded

    def _cached_tbc_row_x_offsets(
        self,
        n: int,
        mask: np.ndarray,
        bbox: tuple[int, int, int, int],
        anchor_xs: tuple[int, ...] | None,
        slot_indices: tuple[int, ...] | None,
    ) -> np.ndarray | None:
        if anchor_xs is None:
            return None
        cache = getattr(self, "_tbc_row_x_offsets_cache", None)
        if cache is None:
            cache = OrderedDict()
            self._tbc_row_x_offsets_cache = cache
        slot_key = None if slot_indices is None else tuple(int(slot_index) for slot_index in slot_indices)
        key = (int(n), bbox, tuple(int(anchor_x) for anchor_x in anchor_xs), slot_key)
        if key in cache:
            row_x_offsets = cache.pop(key)
            cache[key] = row_x_offsets
            return row_x_offsets
        row_x_offsets = detect_tbc_row_x_offsets(mask, bbox, anchor_xs, slot_indices)
        cache[key] = row_x_offsets
        while len(cache) > TBC_ROW_OFFSET_CACHE_SIZE:
            cache.popitem(last=False)
        return row_x_offsets

    def set_tbc_enabled(self, enabled: bool) -> None:
        self._tbc_enabled = bool(enabled)
        if not enabled:
            getattr(self, "_tbc_row_x_offsets_cache", {}).clear()

    @property
    def tbc_enabled(self) -> bool:
        return bool(getattr(self, "_tbc_enabled", False))

    def set_sync_anchor_xs(self, anchor_xs: tuple[int, int, int, int] | None) -> None:
        self._sync_anchor_xs = anchor_xs

    @property
    def sync_anchor_xs(self) -> tuple[int, int, int, int] | None:
        return getattr(self, "_sync_anchor_xs", None)

    @sync_anchor_xs.setter
    def sync_anchor_xs(self, anchor_xs: tuple[int, int, int, int] | None) -> None:
        self._sync_anchor_xs = anchor_xs

    def label(self, n: int) -> str:
        raise NotImplementedError

    def video_dir(self) -> Path:  # type: ignore[return]
        raise NotImplementedError

    @property
    def source_path(self) -> Path:
        return self.video_dir

    @property
    def supports_time_range(self) -> bool:
        return False

    @property
    def frame_count(self) -> int:
        return len(self.frame_numbers())

    @property
    def duration_seconds(self) -> float | None:
        return None

    @property
    def source_fps(self) -> float | None:
        """Frame rate of the underlying container stream used for clip splitting."""
        return None

    def display_frame_id(self, n: int) -> str:
        """Human-readable identifier for frame *n* used in log output."""
        return str(n)

    def video_time_seconds(self, n: int) -> float | None:
        """Return the video-file timestamp (in seconds) for frame *n*, or None if unavailable."""
        return None

    def frame_index_from_seconds(self, seconds: float) -> int:
        raise ValueError("time-based scan ranges are only supported for video inputs")

    def source_frame_span(self, first_frame: int, last_frame: int) -> tuple[int, int]:
        raise ValueError("source-frame spans are only supported for video inputs")

    @property
    def scan_mode(self) -> str | None:
        return None

    def set_scan_mode(self, scan_mode: str) -> None:
        raise ValueError(f"scan-mode switching is not supported for {type(self).__name__}")

    def prepare_scan_start(self, start_frame: int | None) -> None:
        return None

    def rewind(self) -> None:
        raise ValueError(f"rewind is not supported for {type(self).__name__}")


class VideoFileSource(FrameSource):
    """Frame source backed by a video file read with OpenCV."""

    def __init__(
        self,
        video_path: Path,
        *,
        sample_effort: int = 1,
        levels: tuple[int, int] | None = None,
        tbc: bool = False,
        probing: str = PROBING_BINARY,
    ) -> None:
        import cv2

        self._path = video_path
        self._sample_effort = validate_sample_effort(sample_effort)
        self._probing = validate_probing(probing)
        self._raw_frames: OrderedDict[tuple[str, int], np.ndarray] = OrderedDict()
        self._binary_mask_cache: tuple[np.ndarray, np.ndarray] | None = None
        self._level_images: OrderedDict[tuple[str, int], np.ndarray] = OrderedDict()
        self._sync_anchor_xs: tuple[int, int, int, int] | None = None
        self._tbc_enabled = bool(tbc)
        self._levels = validate_levels_range(levels) if levels is not None else None
        self._cap = cv2.VideoCapture(str(video_path))
        if not self._cap.isOpened():
            raise ValueError(f"cannot open video file: {video_path}")
        if not self._cap.set(cv2.CAP_PROP_CONVERT_RGB, 0):
            raise ValueError(f"video backend does not support direct luminance: {video_path}")
        self._frame_height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        _acquire_opencv_logging(cv2)
        self._opencv_logging_acquired = True
        self._fps = float(self._cap.get(cv2.CAP_PROP_FPS))
        self._total = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._next: int = 0
        self._last_hard_seek_frame: int = 0

    def frame_numbers(self) -> list[int]:
        return list(range(self._total))

    def has_frame(self, n: int) -> bool:
        return 0 <= n < self._total

    def _read_raw_gray_frame(self, n: int) -> np.ndarray:
        """Read one frame as raw grayscale (height×width uint8, not binarized or normalized)."""
        import cv2

        should_hard_seek = False
        if n != self._next:
            if n > self._next and n - self._next <= SMALL_FORWARD_FRAME_SKIP:
                while self._next < n:
                    if not self._cap.grab():
                        raise ValueError(f"could not skip frame {self._next} from {self._path}")
                    self._next += 1
            else:
                should_hard_seek = True
        elif n - getattr(self, "_last_hard_seek_frame", 0) >= SEQUENTIAL_VIDEO_RESEEK_INTERVAL:
            # Long sequential reads on some OpenCV/codec combinations can drift
            # enough to perturb later frame classification. Periodic hard seeks
            # bound that drift without paying the cost on every frame.
            should_hard_seek = True
        if should_hard_seek:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, n)
            self._last_hard_seek_frame = n
        ret, frame = self._cap.read()
        if not ret:
            raise ValueError(f"could not read frame {n} from {self._path}")
        timestamp_property = getattr(cv2, "CAP_PROP_POS_MSEC", None)
        previous_position = getattr(self, "_last_timestamp_position", None)
        if timestamp_property is not None and getattr(self, "_fps", 0) > 0:
            timestamp = self._cap.get(timestamp_property)
            if not should_hard_seek and previous_position is not None:
                previous_frame, previous_timestamp = previous_position
                expected_delta = (n - previous_frame) * 1000.0 / self._fps
                if timestamp - previous_timestamp > expected_delta + 500.0 / self._fps:
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, n)
                    ret, frame = self._cap.read()
                    if not ret:
                        raise ValueError(f"could not read frame {n} from {self._path}")
                    timestamp = self._cap.get(timestamp_property)
                    self._last_hard_seek_frame = n
            self._last_timestamp_position = (n, timestamp)
        self._next = n + 1
        if frame.ndim != 2 or frame.shape[0] < self._frame_height:
            raise ValueError(f"video backend returned unsupported raw frame shape {frame.shape}: {self._path}")
        return frame[: self._frame_height]

    def load_gray(self, n: int) -> np.ndarray:
        raw = self._read_raw_gray_frame(n)
        self._remember_raw_frame(n, raw)
        return _binarize_video_gray(raw, self._levels)

    @property
    def probing(self) -> str:
        return self._probing

    def _level_image_key(self, n: int) -> tuple[str, int]:
        return (getattr(self, "_scan_mode", "p"), n)

    def _remember_raw_frame(self, n: int, raw: np.ndarray) -> None:
        """Keep the raw frame behind a binary image; its levels are computed only if it is sampled."""
        if self._probing != PROBING_RAW:
            return
        _lru_put(self._raw_frames, self._level_image_key(n), raw)

    def _raw_gray_for_levels(self, n: int) -> np.ndarray:
        return self._read_raw_gray_frame(n)

    def _level_image_for(self, n: int) -> np.ndarray | None:
        """Carrier levels of the frame whose binary image the decoder samples; ``None`` for binary probing."""
        if self._probing != PROBING_RAW:
            return None
        key = self._level_image_key(n)
        level_image = self._level_images.get(key)
        if level_image is None:
            raw = self._raw_frames.get(key)
            if raw is None:
                raw = self._raw_gray_for_levels(n)
            level_image = _video_level_image(raw, self._levels)
        _lru_put(self._level_images, key, level_image)
        return level_image

    def build_loaded_frame(
        self,
        n: int,
        gray: np.ndarray,
        bbox: tuple[int, int, int, int],
        *,
        anchor_xs: tuple[int, int, int, int] | None = None,
        already_binary: bool = False,
        tbc: bool = False,
        tbc_slot_indices: tuple[int, ...] | None = None,
    ) -> LoadedFrame:
        resolved_anchor_xs = anchor_xs if anchor_xs is not None else self._sync_anchor_xs
        level_image = _level_image_matching_frame(self._level_image_for(n), gray)
        mask = self._binary_mask_for(gray)
        row_x_offsets = (
            self._cached_tbc_row_x_offsets(n, mask, bbox, resolved_anchor_xs, tbc_slot_indices) if tbc else None
        )
        return _sample_frame_from_mask(
            mask,
            bbox,
            Path(self.label(n)),
            sample_effort=self._sample_effort,
            anchor_xs=resolved_anchor_xs,
            row_x_offsets=row_x_offsets,
            tbc_slot_indices=tbc_slot_indices,
            level_image=level_image,
        )

    def _binary_mask_for(self, gray: np.ndarray) -> np.ndarray:
        """Mask of a binary video image; geometry variants of one frame share it instead of rebuilding it."""
        cached = getattr(self, "_binary_mask_cache", None)
        if cached is not None and cached[0] is gray:
            return cached[1]
        mask = gray != 0
        self._binary_mask_cache = (gray, mask)
        return mask

    def load_frame(self, n: int, bbox: tuple[int, int, int, int]) -> LoadedFrame:
        return self.build_loaded_frame(n, self.load_gray(n), bbox)

    def label(self, n: int) -> str:
        return f"frame{n:04d}"

    @property
    def video_dir(self) -> Path:
        return self._path.parent

    @property
    def source_path(self) -> Path:
        return self._path

    @property
    def supports_time_range(self) -> bool:
        return True

    @property
    def frame_count(self) -> int:
        return self._total

    @property
    def duration_seconds(self) -> float | None:
        if self._fps <= 0:
            return None
        return self._total / self._fps

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def source_fps(self) -> float:
        return self._fps

    def frame_index_from_seconds(self, seconds: float) -> int:
        if self._fps <= 0:
            raise ValueError(f"video file does not report a usable frame rate: {self._path}")
        return math.floor(seconds * self._fps)

    def source_frame_span(self, first_frame: int, last_frame: int) -> tuple[int, int]:
        if first_frame < 0 or last_frame < first_frame:
            raise ValueError(f"invalid frame span: {first_frame}..{last_frame}")
        return first_frame, last_frame + 1

    def video_time_seconds(self, n: int) -> float | None:
        if self._fps <= 0:
            return None
        return n / self._fps

    def prepare_scan_start(self, start_frame: int | None) -> None:
        if start_frame is None:
            return
        # Each logical scan should begin with a fresh hard seek rather than
        # inheriting sequential-read continuity from a previous backup scan.
        self._next = -(SMALL_FORWARD_FRAME_SKIP + 1)
        self._last_hard_seek_frame = 0
        self._sync_anchor_xs = None
        for attr_name in ("_header_search_gray", "_sequence_sync_gray"):
            if hasattr(self, attr_name):
                delattr(self, attr_name)

    def close(self) -> None:
        import cv2

        self._cap.release()
        if getattr(self, "_opencv_logging_acquired", False):
            _release_opencv_logging(cv2)
            self._opencv_logging_acquired = False

    def rewind(self) -> None:
        import cv2

        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self._next = 0
        self._last_hard_seek_frame = 0
        self._sync_anchor_xs = None

    @property
    def video_info(self) -> str:
        import cv2

        def _fourcc_str(v: int) -> str:
            s = "".join(chr((v >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00")
            return s if s.isprintable() and s.strip() else f"0x{v:08X}"

        width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = self._fps
        nframes = self._total
        duration = nframes / fps if fps else 0.0

        fourcc = _fourcc_str(int(self._cap.get(cv2.CAP_PROP_FOURCC)))

        bitrate = self._cap.get(cv2.CAP_PROP_BITRATE)  # kbits/s; 0 if unknown
        sar_num = int(self._cap.get(cv2.CAP_PROP_SAR_NUM))
        sar_den = int(self._cap.get(cv2.CAP_PROP_SAR_DEN))
        rotation = int(self._cap.get(cv2.CAP_PROP_ORIENTATION_META))

        parts = [
            f"{width}x{height}",
            f"{fps:.2f} fps",
            f"codec: {fourcc.upper()}",
        ]
        if bitrate > 0:
            parts.append(f"bitrate: {bitrate:.0f} kbps")
        if sar_num > 0 and sar_den > 0 and (sar_num, sar_den) != (1, 1):
            parts.append(f"SAR: {sar_num}/{sar_den}")
        if rotation:
            parts.append(f"rotation: {rotation}°")
        parts += [f"{nframes} frames", _fmt_elapsed(duration)]
        return ", ".join(parts)


class InterlacedVideoFileSource(VideoFileSource):
    """Splits each interlaced video frame into its two fields.

    Each original frame N produces two synthetic frames 2N (first field)
    and 2N+1 (second field).  For TFF (Top Field First) the first field
    contains even rows (0, 2, 4, ...) and the second contains odd rows
    (1, 3, 5, ...).  BFF reverses the assignment.

    Each field is reconstructed as a full-height progressive frame by
    line-doubling (nearest-neighbour vertical 2× upscale) for display,
    while decode paths operate on the native half-height field geometry.
    """

    repeated_field_parity: int | None = None

    def __init__(
        self,
        video_path: Path,
        *,
        field_order: str = "tff",
        sample_effort: int = 1,
        levels: tuple[int, int] | None = None,
        tbc: bool = False,
        probing: str = PROBING_BINARY,
    ) -> None:
        super().__init__(
            video_path,
            sample_effort=sample_effort,
            levels=levels,
            tbc=tbc,
            probing=probing,
        )
        if field_order not in ("tff", "bff"):
            raise ValueError(f"field_order must be 'tff' or 'bff', got {field_order!r}")
        self._field_order = field_order
        self._scan_mode = "i"
        self.repeated_field_parity: int | None = None
        self._raw_cache: np.ndarray | None = None
        self._raw_cache_n: int = -1

    @property
    def scan_mode(self) -> str:
        return self._scan_mode

    def set_scan_mode(self, scan_mode: str) -> None:
        if scan_mode not in ("i", "p"):
            raise ValueError(f"scan_mode must be 'i' or 'p', got {scan_mode!r}")
        self._scan_mode = scan_mode

    def to_progressive_frame_number(self, frame_nr: int) -> int:
        if self._scan_mode == "p" or self.repeated_field_parity is not None:
            return int(frame_nr)
        return int(frame_nr) // 2

    def to_interlaced_frame_pair_base(self, frame_nr: int) -> int:
        if self.repeated_field_parity is not None:
            return int(frame_nr)
        return int(frame_nr) * 2

    def expand_to_interlaced_frame_numbers(self, frame_nr: int) -> tuple[int, int]:
        pair_base = self.to_interlaced_frame_pair_base(frame_nr)
        return (pair_base, pair_base + 1)

    # ------------------------------------------------------------------
    # FrameSource interface
    # ------------------------------------------------------------------

    def frame_numbers(self) -> list[int]:
        if self._scan_mode == "p" or self.repeated_field_parity is not None:
            return super().frame_numbers()
        return list(range(self._total * 2))

    def has_frame(self, n: int) -> bool:
        if self._scan_mode == "p" or self.repeated_field_parity is not None:
            return super().has_frame(n)
        return 0 <= n < self._total * 2

    @property
    def frame_count(self) -> int:
        if self._scan_mode == "p" or self.repeated_field_parity is not None:
            return self._total
        return self._total * 2

    @property
    def fps(self) -> float:
        if self._scan_mode == "p" or self.repeated_field_parity is not None:
            return self._fps
        # Two synthetic frames per original interlaced frame → double the nominal rate.
        return self._fps * 2

    @property
    def source_fps(self) -> float:
        return self._fps

    @property
    def field_order(self) -> str:
        return self._field_order

    def frame_index_from_seconds(self, seconds: float) -> int:
        if self._scan_mode == "p" or self.repeated_field_parity is not None:
            return super().frame_index_from_seconds(seconds)
        if self._fps <= 0:
            raise ValueError(f"video file does not report a usable frame rate: {self._path}")
        return math.floor(seconds * self._fps * 2)

    def source_frame_span(self, first_frame: int, last_frame: int) -> tuple[int, int]:
        if self._scan_mode == "p" or self.repeated_field_parity is not None:
            return super().source_frame_span(first_frame, last_frame)
        if first_frame < 0 or last_frame < first_frame:
            raise ValueError(f"invalid frame span: {first_frame}..{last_frame}")
        return first_frame // 2, (last_frame // 2) + 1

    @property
    def duration_seconds(self) -> float | None:
        if self._fps <= 0:
            return None
        return self._total / self._fps

    def _get_field_rows(self, n: int) -> np.ndarray:
        """Return the raw (non-binarized) field rows for synthetic frame *n* as a (H/2)×W array.

        The frame keeps its native container geometry; every other row is extracted
        so decode paths work directly against the underlying field pixels.
        """
        if self.repeated_field_parity is not None:
            orig_n = n
            row_start = (n % 2) ^ self.repeated_field_parity
        else:
            orig_n = n // 2
            field_parity = n % 2
            row_start = field_parity if self._field_order == "tff" else 1 - field_parity
        # Cache the raw frame so that field 0 and field 1 of the same original
        # frame share one video read, avoiding an expensive backward seek.
        if self._raw_cache_n == orig_n and self._raw_cache is not None:
            raw = self._raw_cache
        else:
            raw = self._read_raw_gray_frame(orig_n)  # H×W uint8 (interlaced)
            self._raw_cache = raw
            self._raw_cache_n = orig_n
        return raw[row_start::2, :]  # (H/2)×W

    def load_gray_field(self, n: int) -> np.ndarray:
        """Return the configured binarized field as a (H/2)×W uint8 array (no line-doubling)."""
        field = self._get_field_rows(n)
        self._remember_raw_frame(n, field)
        return _binarize_video_gray(field, self._levels)

    def _raw_gray_for_levels(self, n: int) -> np.ndarray:
        if self._scan_mode == "p":
            return self._read_raw_gray_frame(n)
        return self._get_field_rows(n)

    def load_gray(self, n: int) -> np.ndarray:
        if self._scan_mode == "p":
            return VideoFileSource.load_gray(self, n)
        """Return the configured binarized field line-doubled to full height, for GUI display."""
        binary = self.load_gray_field(n)
        return np.repeat(binary, 2, axis=0)  # (H)×W

    def load_frame(self, n: int, bbox: tuple[int, int, int, int]) -> LoadedFrame:
        if self._scan_mode == "p":
            return VideoFileSource.load_frame(self, n, bbox)
        # Map display-space bbox coordinates back to native field rows while preserving
        # the same logical sampling as the legacy line-doubled path.
        return self.build_loaded_frame(n, self.load_gray_field(n), _interlaced_display_bbox_to_field_bbox(bbox))

    def display_frame_id(self, n: int) -> str:
        if self._scan_mode == "p" or self.repeated_field_parity is not None:
            return str(n)
        return f"{n // 2}{'A' if n % 2 == 0 else 'B'}"

    def video_time_seconds(self, n: int) -> float | None:
        if self._scan_mode == "p" or self.repeated_field_parity is not None:
            return super().video_time_seconds(n)
        if self._fps <= 0:
            return None
        return (n // 2) / self._fps

    def label(self, n: int) -> str:
        if self._scan_mode == "p" or self.repeated_field_parity is not None:
            return VideoFileSource.label(self, n)
        return f"frame{n // 2:04d}f{n % 2}"

    @property
    def video_info(self) -> str:
        base = super().video_info
        if self._scan_mode == "p":
            return base
        return f"{base}, interlaced ({self._field_order.upper()})"

    def prepare_scan_start(self, start_frame: int | None) -> None:
        super().prepare_scan_start(start_frame)
        self._raw_cache = None
        self._raw_cache_n = -1

    def rewind(self) -> None:
        super().rewind()
        self._raw_cache = None
        self._raw_cache_n = -1
