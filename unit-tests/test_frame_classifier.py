"""Unit tests for frame_classifier.py — grid-based frame classification.

Tests the classifier's own capabilities without importing external detection
modules.  Bboxes for the grid path are derived from image content only
(non-zero pixel bounding box), not from sync_scan or header_decode.

Fixture groups:
  sync/          – whole-frame sync patterns (TRACKSYNC, ERRORSYNC, etc.)
  header/        – header frames with BACKUPSYNC + TRACKSYNC marker slots
  data-frames/   – data frames with carrier column groups

Image geometries in fixtures:
  Progressive full:    768×574, 752×572, 768×576     (y_scale ≈ 2.0)
  Interlaced full:     768×576, 720×576               (y_scale ≈ 2.0, line-doubled)
  Half-height field:   720×288                         (y_scale ≈ 1.0)
"""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

import numpy as np
import pytest
from PIL import Image

from vbsdecode.constants import (
    CENTER_CROP_2X_HEIGHT,
    CENTER_CROP_2X_WIDTH,
)
from vbsdecode.frame_classifier import (
    ClassifierGrid,
    ClassifyResult,
    FrameKind,
    SyncProbeResult,
    classify_grid_sample,
    format_classify_result,
    make_classifier_grid,
    probe_sync_full_frame,
    sample_binary_frame,
)

# ---------------------------------------------------------------------------
# Helpers — no external modules, only frame_classifier + constants + PIL/numpy
# ---------------------------------------------------------------------------


def _fixture_dir(name: str) -> Path:
    return Path(__file__).resolve().parent / "fixtures" / name


# Near-binary threshold: fixture PNGs have very few distinct gray levels.
# When unique levels ≤ 8, treat as near-binary and threshold at > 0.
# This matches the production _gray_to_mask behaviour.
_NEAR_BINARY_UNIQUE_LEVELS = 8


def _load_binary(path: Path) -> np.ndarray:
    """Load a fixture PNG and binarize it, returning uint8 (0 or 255).

    Fixture images are typically near-binary (≤8 unique gray levels).
    Some sync fixtures are stored with a dark non-zero background, so a raw
    ``> 0`` threshold would turn the whole frame white.  Use a dynamic
    midpoint between the darkest and brightest observed levels instead.
    For truly grayscale images, fall back to a fixed midpoint.
    """
    gray = np.array(Image.open(path).convert("L"), dtype=np.uint8)
    unique_count = int(np.count_nonzero(np.bincount(gray.ravel())))
    if unique_count <= _NEAR_BINARY_UNIQUE_LEVELS:
        lo = int(gray.min())
        hi = int(gray.max())
        threshold = lo if lo == hi else (lo + hi) // 2
        return np.where(gray > threshold, 255, 0).astype(np.uint8)
    # Grayscale fallback: midpoint threshold
    return np.where(gray >= 128, 255, 0).astype(np.uint8)


def _content_bbox(binary: np.ndarray) -> tuple[int, int, int, int] | None:
    """Derive a content bounding box from a binary image (non-zero region)."""
    ys, xs = np.where(binary > 0)
    if len(xs) == 0 or len(ys) == 0:
        return None
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def _analysis_bbox_from_content(
    binary: np.ndarray,
) -> tuple[int, int, int, int]:
    """Build an analysis_bbox from image content, clamped to standard VBS size.

    For full-height images (≥400 px tall), target CENTER_CROP_2X dimensions.
    For half-height fields (<400 px), use the full image height.
    """
    h, w = binary.shape
    content = _content_bbox(binary)
    if content is None:
        # Fallback: center crop
        left = max(0, (w - CENTER_CROP_2X_WIDTH) // 2)
        top = max(0, (h - CENTER_CROP_2X_HEIGHT) // 2)
        return (left, top, min(left + CENTER_CROP_2X_WIDTH, w), min(top + CENTER_CROP_2X_HEIGHT, h))

    cx_left, cy_top, cx_right, cy_bottom = content

    # Target dimensions
    is_field = h < 400
    tgt_w = round(CENTER_CROP_2X_WIDTH * (720.0 / 768.0)) if w == 720 else CENTER_CROP_2X_WIDTH
    tgt_h = h if is_field else CENTER_CROP_2X_HEIGHT

    # Center horizontally on content, anchor bottom
    center_x = (cx_left + cx_right) // 2
    left = max(0, min(center_x - tgt_w // 2, w - tgt_w))
    top = max(0, min(cy_bottom - tgt_h, h - tgt_h))
    right = min(left + tgt_w, w)
    bottom = min(top + tgt_h, h)
    return (left, top, right, bottom)


def _classify_fixture(path: Path) -> tuple[ClassifyResult, ClassifierGrid]:
    """Load, binarize, build grid from content bbox, classify."""
    binary = _load_binary(path)
    bbox = _analysis_bbox_from_content(binary)
    grid = make_classifier_grid(bbox)
    sample = sample_binary_frame(binary, grid)
    result = classify_grid_sample(sample, grid)
    return result, grid


# ---------------------------------------------------------------------------
# Fixture discovery
# ---------------------------------------------------------------------------


def _sync_fixtures() -> list[Path]:
    return sorted(_fixture_dir("sync").glob("*.png"))


def _header_fixtures() -> list[Path]:
    return sorted(_fixture_dir("header").glob("*.png"))


def _data_fixtures() -> list[Path]:
    return sorted(_fixture_dir("data-frames").glob("*.png"))


def _visual_header_fixtures() -> list[Path]:
    return sorted(path for path in _fixture_dir("visual-headers").glob("*.png") if "2117" not in path.name)


# ---------------------------------------------------------------------------
# probe_sync_full_frame tests (no bbox, no external info)
# ---------------------------------------------------------------------------


class TestProbeSyncFullFrame:
    """Test the pre-bbox sync probe on all fixture types."""

    @pytest.mark.parametrize("path", _sync_fixtures(), ids=lambda p: p.name)
    def test_sync_fixtures_detected(self, path: Path):
        binary = _load_binary(path)
        result = probe_sync_full_frame(binary)
        assert result is not None, f"probe_sync_full_frame returned None for {path.name}"
        assert result.kind in ("track", "error", "firstblock", "backup")
        assert result.row_repeat_ratio >= 0.88
        assert 0.20 <= result.white_ratio <= 0.80
        assert result.transition_count >= 10

    @pytest.mark.parametrize(
        "fixture_name, expected_kind",
        [
            ("VBS1-normal-errorsync.png", "error"),
        ],
    )
    def test_errorsync_classified_as_error(self, fixture_name: str, expected_kind: str):
        path = _fixture_dir("sync") / fixture_name
        if not path.exists():
            pytest.skip(f"fixture {fixture_name} not found")
        binary = _load_binary(path)
        result = probe_sync_full_frame(binary)
        assert result is not None
        assert result.kind == expected_kind

    @pytest.mark.parametrize(
        "fixture_name",
        [
            "1__s337240__168620A.png",
            "frame_0253.png",
            "vbs1-normal__942B_sync.png",
        ],
    )
    def test_tracksync_classified_as_track(self, fixture_name: str):
        path = _fixture_dir("sync") / fixture_name
        if not path.exists():
            pytest.skip(f"fixture {fixture_name} not found")
        binary = _load_binary(path)
        result = probe_sync_full_frame(binary)
        assert result is not None
        assert result.kind == "track"

    @pytest.mark.parametrize("path", _header_fixtures(), ids=lambda p: p.name)
    def test_header_fixtures_not_detected_as_sync(self, path: Path):
        binary = _load_binary(path)
        result = probe_sync_full_frame(binary)
        assert result is None, f"header fixture {path.name} was misdetected as sync: {result.kind}"

    @pytest.mark.parametrize("path", _data_fixtures(), ids=lambda p: p.name)
    def test_data_fixtures_not_detected_as_sync(self, path: Path):
        binary = _load_binary(path)
        result = probe_sync_full_frame(binary)
        assert result is None, f"data fixture {path.name} was misdetected as sync: {result.kind}"

    @pytest.mark.parametrize("path", _visual_header_fixtures(), ids=lambda p: p.name)
    def test_visual_header_fixtures_not_detected_as_sync(self, path: Path):
        binary = _load_binary(path)
        result = probe_sync_full_frame(binary)
        assert result is None, f"visual-header fixture {path.name} was misdetected as sync: {result.kind}"

    def test_empty_frame_returns_none(self):
        binary = np.zeros((576, 768), dtype=np.uint8)
        result = probe_sync_full_frame(binary)
        assert result is None

    def test_timings_recorded(self):
        binary = np.zeros((576, 768), dtype=np.uint8)
        timings: dict = {}
        probe_sync_full_frame(binary, timings=timings)
        assert "probe_sync_us" in timings
        assert isinstance(timings["probe_sync_us"], int)


# ---------------------------------------------------------------------------
# classify_grid_sample tests (needs bbox → derived from content)
# ---------------------------------------------------------------------------


class TestClassifyGridSample:
    """Test grid-based classification using content-derived bboxes."""

    @pytest.mark.parametrize("path", _sync_fixtures(), ids=lambda p: p.name)
    def test_sync_fixtures_not_classified_as_header_or_empty(self, path: Path):
        result, _ = _classify_fixture(path)
        assert result.kind not in (
            FrameKind.HEADER,
            FrameKind.EMPTY,
        ), f"{path.name}: unexpected kind {result.kind.value}"

    @pytest.mark.parametrize("path", _data_fixtures(), ids=lambda p: p.name)
    def test_data_fixtures_classified_as_data_or_unknown(self, path: Path):
        result, _ = _classify_fixture(path)
        assert result.kind in (
            FrameKind.DATA_4COL,
            FrameKind.DATA_3COL,
            FrameKind.UNKNOWN,
        ), f"{path.name}: expected data/unknown, got {result.kind.value}"

    @pytest.mark.parametrize("path", _data_fixtures(), ids=lambda p: p.name)
    def test_data_fixtures_not_classified_as_sync_or_empty(self, path: Path):
        result, _ = _classify_fixture(path)
        assert result.kind not in (
            FrameKind.TRACKSYNC,
            FrameKind.ERRORSYNC,
            FrameKind.FIRSTBLOCKSYNC,
            FrameKind.EMPTY,
        ), f"{path.name}: should not be {result.kind.value}"

    @pytest.mark.parametrize("path", _header_fixtures(), ids=lambda p: p.name)
    def test_header_fixtures_not_classified_as_sync_or_empty(self, path: Path):
        result, _ = _classify_fixture(path)
        assert result.kind not in (
            FrameKind.TRACKSYNC,
            FrameKind.ERRORSYNC,
            FrameKind.FIRSTBLOCKSYNC,
            FrameKind.EMPTY,
        ), f"{path.name}: should not be {result.kind.value}"


# ---------------------------------------------------------------------------
# Grid geometry / make_classifier_grid tests
# ---------------------------------------------------------------------------


class TestMakeClassifierGrid:
    def test_standard_2x_bbox(self):
        bbox = (32, 16, 736, 560)  # 704×544, y_scale=2.0
        grid = make_classifier_grid(bbox)
        assert grid.bbox == bbox
        assert grid.xs[0] == 32
        assert grid.ys[0] == 16
        assert grid.byte_width_px == pytest.approx(704 / 44, abs=0.01)
        assert grid.y_scale == pytest.approx(2.0, abs=0.01)
        assert grid.header_bs_rows.size > 0, "BACKUPSYNC slot rows must be non-empty"
        assert grid.header_ts_rows.size > 0, "TRACKSYNC slot rows must be non-empty"

    def test_field_height_bbox(self):
        """Half-height field: 660×272, y_scale≈1.0 — grid still computable."""
        bbox = (30, 0, 690, 272)  # 660×272
        grid = make_classifier_grid(bbox)
        assert grid.y_scale == pytest.approx(1.0, abs=0.01)
        assert grid.header_bs_rows.size > 0
        assert grid.header_ts_rows.size > 0

    def test_720px_wide_bbox(self):
        """720px-wide capture with SAR correction."""
        tgt_w = round(CENTER_CROP_2X_WIDTH * (720.0 / 768.0))
        bbox = (30, 16, 30 + tgt_w, 560)
        grid = make_classifier_grid(bbox)
        assert len(grid.xs) > 0
        assert len(grid.ys) > 0

    def test_pattern_arrays_are_bool(self):
        bbox = (32, 16, 736, 560)
        grid = make_classifier_grid(bbox)
        assert grid.pat_tracksync.dtype == bool
        assert grid.pat_errorsync.dtype == bool
        assert grid.pat_backupsync.dtype == bool
        assert grid.pat_firstblock.dtype == bool

    def test_patterns_differ(self):
        bbox = (32, 16, 736, 560)
        grid = make_classifier_grid(bbox)
        # TRACKSYNC and ERRORSYNC patterns must not be identical
        assert not np.array_equal(grid.pat_tracksync, grid.pat_errorsync)
        assert not np.array_equal(grid.pat_tracksync, grid.pat_backupsync)


# ---------------------------------------------------------------------------
# sample_binary_frame tests
# ---------------------------------------------------------------------------


class TestSampleBinaryFrame:
    def test_all_white_sample(self):
        binary = np.full((576, 768), 255, dtype=np.uint8)
        grid = make_classifier_grid((32, 16, 736, 560))
        sample = sample_binary_frame(binary, grid)
        assert sample.dtype == bool
        assert sample.all()

    def test_all_black_sample(self):
        binary = np.zeros((576, 768), dtype=np.uint8)
        grid = make_classifier_grid((32, 16, 736, 560))
        sample = sample_binary_frame(binary, grid)
        assert not sample.any()

    def test_timings_recorded(self):
        binary = np.zeros((576, 768), dtype=np.uint8)
        grid = make_classifier_grid((32, 16, 736, 560))
        timings: dict = {}
        sample_binary_frame(binary, grid, timings=timings)
        assert "grid_sample_us" in timings
        assert isinstance(timings["grid_sample_us"], int)

    def test_shape_matches_grid(self):
        binary = np.zeros((576, 768), dtype=np.uint8)
        grid = make_classifier_grid((32, 16, 736, 560))
        sample = sample_binary_frame(binary, grid)
        assert sample.shape == (len(grid.ys), len(grid.xs))


# ---------------------------------------------------------------------------
# Synthetic frame classification tests
# ---------------------------------------------------------------------------


class TestClassifySynthetic:
    def test_empty_frame(self):
        binary = np.zeros((576, 768), dtype=np.uint8)
        grid = make_classifier_grid((32, 16, 736, 560))
        sample = sample_binary_frame(binary, grid)
        result = classify_grid_sample(sample, grid)
        assert result.kind == FrameKind.EMPTY

    def test_all_white_frame_not_empty(self):
        binary = np.full((576, 768), 255, dtype=np.uint8)
        grid = make_classifier_grid((32, 16, 736, 560))
        sample = sample_binary_frame(binary, grid)
        result = classify_grid_sample(sample, grid)
        assert result.kind != FrameKind.EMPTY

    def test_tracksync_synthetic(self):
        """Build a synthetic TRACKSYNC frame and verify classification."""
        from vbsdecode.constants import TRACKSYNC_LINE

        binary, gen_bbox = _build_sync_frame(TRACKSYNC_LINE, 768, 576)
        grid = make_classifier_grid(gen_bbox)
        sample = sample_binary_frame(binary, grid)
        result = classify_grid_sample(sample, grid)
        assert result.kind == FrameKind.TRACKSYNC

    def test_errorsync_synthetic(self):
        """Build a synthetic ERRORSYNC frame and verify classification."""
        from vbsdecode.constants import ERRORSYNC_LINE

        binary, gen_bbox = _build_sync_frame(ERRORSYNC_LINE, 768, 576)
        grid = make_classifier_grid(gen_bbox)
        sample = sample_binary_frame(binary, grid)
        result = classify_grid_sample(sample, grid)
        assert result.kind == FrameKind.ERRORSYNC

    def test_firstblock_synthetic(self):
        """Build a synthetic FIRSTBLOCK frame and verify explicit classification."""
        from vbsdecode.constants import FIRSTBLOCK_LINE

        binary, gen_bbox = _build_sync_frame(FIRSTBLOCK_LINE, 768, 576)
        grid = make_classifier_grid(gen_bbox)
        sample = sample_binary_frame(binary, grid)
        result = classify_grid_sample(sample, grid)
        assert result.kind == FrameKind.FIRSTBLOCKSYNC

    def test_backupsync_synthetic(self):
        """Build a synthetic BACKUPSYNC-like frame and verify it stays non-sync."""
        from vbsdecode.constants import BACKUPSYNC_LINE

        binary, gen_bbox = _build_sync_frame(BACKUPSYNC_LINE, 768, 576)
        grid = make_classifier_grid(gen_bbox)
        sample = sample_binary_frame(binary, grid)
        result = classify_grid_sample(sample, grid)
        assert result.kind == FrameKind.UNKNOWN

    def test_classify_timings_recorded(self):
        binary = np.zeros((576, 768), dtype=np.uint8)
        grid = make_classifier_grid((32, 16, 736, 560))
        sample = sample_binary_frame(binary, grid)
        timings: dict = {}
        classify_grid_sample(sample, grid, timings=timings)
        assert "classify_us" in timings


# ---------------------------------------------------------------------------
# Half-height field handling tests
# ---------------------------------------------------------------------------


class TestHalfHeightField:
    """Verify classifier handles 720×288 half-height field images."""

    def test_field_probe_sync_does_not_crash(self):
        """A half-height field should not crash probe_sync even though
        content_h < 50 (the minimum for sync detection)."""
        # 720×288 with some white content
        binary = np.zeros((288, 720), dtype=np.uint8)
        binary[10:278, 30:690] = 128
        result = probe_sync_full_frame(binary)
        # Half-height field likely fails the content_h >= 50 check (28 rows at step 10)
        # This is expected — sync detection needs full frames.
        # No crash is the requirement.
        assert result is None or isinstance(result, SyncProbeResult)

    def test_field_header_fixture(self):
        """The fotaq_3 field fixture should not crash and should not be sync."""
        path = _fixture_dir("header") / "fotaq_3__frame0101A_field.png"
        if not path.exists():
            pytest.skip("fixture not found")
        binary = _load_binary(path)
        assert binary.shape[0] < 400, "expected half-height field"
        # Probe sync should return None (not a sync frame)
        probe = probe_sync_full_frame(binary)
        assert probe is None
        # Grid classification should not crash
        bbox = _analysis_bbox_from_content(binary)
        grid = make_classifier_grid(bbox)
        sample = sample_binary_frame(binary, grid)
        result = classify_grid_sample(sample, grid)
        assert result.kind != FrameKind.EMPTY


# ---------------------------------------------------------------------------
# format_classify_result tests
# ---------------------------------------------------------------------------


class TestFormatClassifyResult:
    def test_sync_format(self):
        r = ClassifyResult(
            kind=FrameKind.TRACKSYNC,
            row_repeat_ratio=0.95,
            white_ratio=0.45,
            transition_count=30,
            sync_pattern_match=0.88,
        )
        s = format_classify_result(r)
        assert "tracksync" in s
        assert "repeat=" in s
        assert "pat_match=" in s

    def test_header_format(self):
        r = ClassifyResult(
            kind=FrameKind.HEADER,
            backupsync_slot_match=0.92,
            tracksync_slot_match=0.88,
        )
        s = format_classify_result(r)
        assert "header" in s
        assert "bs_match=" in s

    def test_data_format(self):
        r = ClassifyResult(
            kind=FrameKind.DATA_4COL,
            carrier_peak_count=4,
            carrier_peak_width_avg=3.2,
        )
        s = format_classify_result(r)
        assert "data_4col" in s
        assert "peaks=" in s

    def test_empty_format(self):
        r = ClassifyResult(kind=FrameKind.EMPTY)
        s = format_classify_result(r)
        assert s == "empty"

    def test_unknown_format(self):
        r = ClassifyResult(kind=FrameKind.UNKNOWN)
        s = format_classify_result(r)
        assert s == "unknown"


# ---------------------------------------------------------------------------
# Performance tests
# ---------------------------------------------------------------------------

MAX_PROBE_SYNC_SECONDS = 0.02
MAX_GRID_CLASSIFY_SECONDS = 0.005


class TestPerformance:
    @pytest.mark.parametrize("path", _sync_fixtures(), ids=lambda p: p.name)
    def test_probe_sync_is_fast(self, path: Path):
        binary = _load_binary(path)
        t0 = perf_counter()
        probe_sync_full_frame(binary)
        elapsed = perf_counter() - t0
        assert elapsed < MAX_PROBE_SYNC_SECONDS, f"probe_sync took {elapsed:.3f}s for {path.name}"

    @pytest.mark.parametrize("path", _sync_fixtures(), ids=lambda p: p.name)
    def test_grid_classify_is_fast(self, path: Path):
        binary = _load_binary(path)
        bbox = _analysis_bbox_from_content(binary)
        grid = make_classifier_grid(bbox)
        sample = sample_binary_frame(binary, grid)
        t0 = perf_counter()
        classify_grid_sample(sample, grid)
        elapsed = perf_counter() - t0
        assert elapsed < MAX_GRID_CLASSIFY_SECONDS, f"classify_grid_sample took {elapsed:.3f}s for {path.name}"


# ---------------------------------------------------------------------------
# Synthetic frame builder
# ---------------------------------------------------------------------------


def _build_sync_frame(
    line_pattern: bytes,
    width: int = 768,
    height: int = 576,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Build a synthetic full-frame sync image from a 44-byte line pattern.

    Uses the same pixel → byte_index mapping as ``make_classifier_grid`` so
    that the grid samples match the precomputed patterns exactly::

        byte_index = (x - left) * BYTES_PER_LINE // bbox_width

    The pattern is tiled vertically across all rows within a typical content
    area (leaving small black borders).

    Returns (frame, generation_bbox) where generation_bbox is the exact bbox
    used during expansion — this should be passed to ``make_classifier_grid``
    for synthetic tests to avoid alignment drift.
    """
    from vbsdecode.constants import BYTES_PER_LINE

    logical_row = np.frombuffer(line_pattern, dtype=np.uint8)
    border_left = 32
    border_right = width - 32
    border_top = 16
    border_bottom = height - 16
    bbox_width = border_right - border_left

    # Expand using the same mapping as make_classifier_grid
    expanded_row = np.zeros(width, dtype=np.uint8)
    for x in range(border_left, border_right):
        byte_idx = min((x - border_left) * BYTES_PER_LINE // max(1, bbox_width), len(logical_row) - 1)
        expanded_row[x] = logical_row[byte_idx]

    # Build full frame with black borders
    frame = np.zeros((height, width), dtype=np.uint8)
    for y in range(border_top, border_bottom):
        frame[y, border_left:border_right] = expanded_row[border_left:border_right]

    gen_bbox = (border_left, border_top, border_right, border_bottom)
    return frame, gen_bbox
