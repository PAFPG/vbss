"""
Unit tests for sync_scan.py — detect_sync_window.

Covers:
- Empty scan list → all SyncWindow fields None
- Only firstblock frames → firstblock window set, no data frame
- Firstblock + track + data sequence → full SyncWindow populated
- Multiple sync runs — first valid run used
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from vbsdecode.constants import FIRSTBLOCK_LINE, FRAME_HEIGHT
from vbsdecode.sync_scan import (
    FrameScan,
    PatternScore,
    SyncWindow,
    _classify_sampled_sync_row,
    _derive_analysis_bbox_core,
    _mask_bbox,
    _seed_analysis_bbox,
    detect_sync_anchor_xs_from_array,
    detect_sync_window,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _pattern(name: str, avg: float, best: int = 0) -> PatternScore:
    return PatternScore(name=name, average_matches=avg, best_line_matches=best)


def _scan(
    frame_number: int,
    dominant: str = "data",
    firstblock: float = 0.0,
    track: float = 0.0,
    backup: float = 0.0,
    data: float = 0.0,
    unique_rows: int = 100,
    unique_blocks: int = 16,
) -> FrameScan:
    scores = (
        _pattern("firstblock", firstblock),
        _pattern("track", track),
        _pattern("backup", backup),
        _pattern("data", data),
    )
    return FrameScan(
        frame_number=frame_number,
        path=Path(f"output_frame{frame_number:04d}.png"),
        bbox=(0, 0, 704, 544),
        marker_bbox=None,
        pattern_scores=scores,
        block_labels=(),
        dominant_pattern=dominant,
        unique_row_count=unique_rows,
        unique_block_count=unique_blocks,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestDetectSyncWindow:
    def test_empty_returns_all_none(self):
        result = detect_sync_window([])
        assert result == SyncWindow(
            firstblock_start=None,
            firstblock_stop=None,
            track_start=None,
            track_stop=None,
            first_data_frame=None,
        )

    def test_firstblock_run_detected(self):
        scans = [
            _scan(1, dominant="firstblock", firstblock=35.0, unique_rows=1),
            _scan(2, dominant="firstblock", firstblock=35.0, unique_rows=1),
            _scan(3, dominant="firstblock", firstblock=35.0, unique_rows=1),
        ]
        result = detect_sync_window(scans)
        assert result.firstblock_start == 1
        assert result.firstblock_stop == 3

    def test_full_sequence_gives_first_data_frame(self):
        scans = [
            # firstblock sync
            _scan(10, dominant="firstblock", firstblock=35.0, unique_rows=1),
            _scan(11, dominant="firstblock", firstblock=35.0, unique_rows=1),
            # track sync (low unique_rows, some track score)
            _scan(12, dominant="track", track=10.0, unique_rows=2),
            _scan(13, dominant="track", track=10.0, unique_rows=2),
            # first data frame (many unique rows)
            _scan(14, dominant="data", unique_rows=50),
        ]
        result = detect_sync_window(scans)
        assert result.firstblock_start == 10
        assert result.firstblock_stop == 11
        assert result.track_start == 12
        assert result.first_data_frame == 14

    def test_no_firstblock_no_data_frame(self):
        scans = [
            _scan(1, dominant="data", unique_rows=50),
            _scan(2, dominant="data", unique_rows=50),
        ]
        result = detect_sync_window(scans)
        assert result.firstblock_start is None
        assert result.first_data_frame is None

    def test_firstblock_without_track_no_data_frame(self):
        scans = [
            _scan(1, dominant="firstblock", firstblock=35.0, unique_rows=1),
            _scan(2, dominant="firstblock", firstblock=35.0, unique_rows=1),
            # data immediately — no track_sync in between
            _scan(3, dominant="data", unique_rows=50),
        ]
        result = detect_sync_window(scans)
        # Data frame shouldn't be detected because there was no track sync after firstblock
        assert result.first_data_frame is None

    def test_track_sync_requires_low_unique_rows(self):
        # A "track" dominant frame with high unique_row_count should not count as track sync
        scans = [
            _scan(1, dominant="firstblock", firstblock=35.0, unique_rows=1),
            # "track" dominant but many unique rows — should be treated as data
            _scan(2, dominant="track", track=10.0, unique_rows=100),
            _scan(3, dominant="data", unique_rows=50),
        ]
        result = detect_sync_window(scans)
        # First data frame should not be found because track sync was not detected
        assert result.first_data_frame is None


def test_derive_analysis_bbox_projects_sync_bbox_without_bruteforce():
    bbox = _seed_analysis_bbox(
        image_width=768,
        image_height=574,
        active_bbox=(63, 20, 737, 554),
    )

    assert bbox == (48, 10, 752, 554)


def test_derive_analysis_bbox_refines_sync_seed_from_mask():
    expected_bbox = (16, 15, 720, 559)
    mask = np.zeros((574, 768), dtype=bool)
    logical_row = (np.frombuffer(FIRSTBLOCK_LINE, dtype=np.uint8) != 0).astype(np.uint8)
    expanded = np.repeat(np.repeat(logical_row[np.newaxis, :], FRAME_HEIGHT, axis=0), 2, axis=0)
    expanded = np.repeat(expanded, 16, axis=1)
    left, top, right, bottom = expected_bbox
    mask[top:bottom, left:right] = expanded.astype(bool)

    bbox = _derive_analysis_bbox_core(
        image_width=768,
        image_height=574,
        active_bbox=(17, 28, 705, 560),
        mask=mask,
        source_label="synthetic-sync",
    )

    for actual, expected in zip(bbox, expected_bbox, strict=True):
        assert abs(actual - expected) <= 1


def test_detect_sync_anchor_xs_recovers_clipped_first_white_carriers():
    gray = np.zeros((48, 180), dtype=np.uint8)
    analysis_bbox = (10, 8, 150, 40)
    actual_starts = (10, 44, 78, 112)
    narrow_width = 4
    wide_width = 8
    gap = 2
    clipped_prefix = 3

    for y in (16, 24, 32):
        for actual_start in actual_starts:
            gray[y, actual_start + clipped_prefix : actual_start + narrow_width] = 255
            gray[y, actual_start + narrow_width + gap : actual_start + 2 * narrow_width + gap] = 255
            gray[y, actual_start + 2 * (narrow_width + gap) : actual_start + 3 * narrow_width + 2 * gap] = 255
            gray[y, actual_start + 3 * (narrow_width + gap) : actual_start + 4 * narrow_width + 3 * gap] = 255
            wide_start = actual_start + 4 * narrow_width + 4 * gap
            gray[y, wide_start : wide_start + wide_width] = 255

    anchors = detect_sync_anchor_xs_from_array(gray, analysis_bbox)

    assert anchors == actual_starts


def test_classify_sampled_sync_row_rejects_near_tie_error_false_positive():
    sampled_row = bytes.fromhex(
        "ff00ffff00ffff00ffffffffff0000ff0000ff0000ffff00ff0000ffff00ffffffffff00ffff00ffff00ffff"
    )

    assert _classify_sampled_sync_row(sampled_row) != "error"


def test_mask_bbox_matches_white_pixel_extent() -> None:
    mask = np.zeros((40, 60), dtype=bool)
    assert _mask_bbox(mask) is None

    mask[5, 7] = True
    mask[30, 2] = True
    mask[12, 58] = True
    assert _mask_bbox(mask) == (2, 5, 59, 31)

    ys, xs = np.nonzero(mask)
    assert _mask_bbox(mask) == (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
