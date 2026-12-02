from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from vbsdecode import _auto_scan_mode as auto_scan_mode
from vbsdecode._auto_scan_mode import _AutoScanModeDetectionContext
from vbsdecode.frame_classifier import FrameKind


def test_repeated_field_detection_identifies_new_row_parity():
    class Source:
        source_fps = 50.0
        frame_count = 24

        def _read_raw_gray_frame(self, n):
            result = np.zeros((16, 16), dtype=np.uint8)
            result[::2] = ((n + 1) // 2) * 10
            result[1::2] = (n // 2) * 10
            return result

    assert auto_scan_mode._detect_repeated_field_parity(Source(), 2) == 1


def test_repeated_field_detection_rejects_progressive_changes():
    class Source:
        source_fps = 50.0
        frame_count = 24

        def _read_raw_gray_frame(self, n):
            return np.full((16, 16), n * 10, dtype=np.uint8)

    assert auto_scan_mode._detect_repeated_field_parity(Source(), 2) is None


def test_repeated_field_source_uses_one_new_field_per_source_frame():
    from vbsdecode.png_input import InterlacedVideoFileSource

    source = object.__new__(InterlacedVideoFileSource)
    source._scan_mode = "i"
    source._total = 4
    source._fps = 50.0
    source._raw_cache = None
    source._raw_cache_n = -1
    source.repeated_field_parity = 1
    source._read_raw_gray_frame = lambda n: np.tile(np.arange(4, dtype=np.uint8)[:, None] + n * 10, (1, 2))

    assert source.frame_count == 4
    assert source.fps == 50.0
    assert source._get_field_rows(0)[:, 0].tolist() == [1, 3]
    assert source._get_field_rows(1)[:, 0].tolist() == [10, 12]
    assert source.source_frame_span(1, 2) == (1, 3)


def test_auto_scan_mode_precheck_skips_ambiguous_data_frame_and_uses_next_strong_sample():
    class FakeSource:
        scan_mode = "p"

        @property
        def frame_count(self) -> int:
            return 120

        @property
        def duration_seconds(self) -> float:
            return 100.0

        def frame_index_from_seconds(self, seconds: float) -> int:
            return int(seconds)

        def load_gray(self, n: int) -> np.ndarray:
            gray = np.zeros((576, 720), dtype=np.uint8)
            gray[0, : n + 1] = 255
            return gray

        def display_frame_id(self, n: int) -> str:
            return str(n)

    def fake_classify_grid_sample(sample, _grid):
        frame_nr = int(sample[0, 0])
        if frame_nr in (20, 40):
            return SimpleNamespace(kind=FrameKind.DATA_4COL)
        return SimpleNamespace(kind=FrameKind.UNKNOWN)

    def fake_detect_progressive_raw_frame(gray, bbox):
        frame_nr = int(np.count_nonzero(gray)) - 1
        if frame_nr == 20:
            return SimpleNamespace(is_progressive=False, duplicated_pair_ratio=0.45, evaluated_pairs=48)
        if frame_nr == 40:
            return SimpleNamespace(is_progressive=False, duplicated_pair_ratio=0.05, evaluated_pairs=48)
        return SimpleNamespace(is_progressive=False, duplicated_pair_ratio=0.50, evaluated_pairs=0)

    result = auto_scan_mode._detect_auto_scan_mode_from_sampled_data_frames(
        FakeSource(),
        context=_AutoScanModeDetectionContext(
            interlaced_video_source_type=FakeSource,
            content_bbox_from_gray=lambda gray: (0, 0, gray.shape[1], gray.shape[0]),
            analysis_bbox_from_content_bbox=lambda bbox, _shape: bbox,
            refine_bbox_top_to_first_white_row=lambda gray, bbox, already_binary=True: bbox,
            make_classifier_grid=lambda bbox: bbox,
            sample_binary_frame=lambda binary, grid: np.array([[int(binary.sum()) - 1]], dtype=np.int32),
            classify_grid_sample=fake_classify_grid_sample,
            detect_progressive_raw_frame=fake_detect_progressive_raw_frame,
            frame_kind_data_3col=FrameKind.DATA_3COL,
            frame_kind_data_4col=FrameKind.DATA_4COL,
        ),
    )

    assert result is not None
    assert result.scan_mode == "i"
    assert result.sampled_data_frame_ids == ("20", "40")


def test_auto_scan_mode_precheck_samples_shorter_clips_dense_enough_to_find_later_progressive_data():
    sampled_frames: list[int] = []

    class FakeSource:
        scan_mode = "p"

        @property
        def frame_count(self) -> int:
            return 1500

        @property
        def duration_seconds(self) -> float:
            return 28.78

        def frame_index_from_seconds(self, seconds: float) -> int:
            return int(round(seconds))

        def load_gray(self, n: int) -> np.ndarray:
            gray = np.zeros((576, 720), dtype=np.uint8)
            gray[0, : n + 1] = 255
            return gray

        def display_frame_id(self, n: int) -> str:
            return str(n)

    def fake_classify_grid_sample(sample, _grid):
        frame_nr = int(sample[0, 0])
        sampled_frames.append(frame_nr)
        if frame_nr == 12:
            return SimpleNamespace(kind=FrameKind.DATA_3COL)
        return SimpleNamespace(kind=FrameKind.UNKNOWN)

    def fake_detect_progressive_raw_frame(gray, bbox):
        frame_nr = int(np.count_nonzero(gray)) - 1
        if frame_nr == 12:
            return SimpleNamespace(is_progressive=True, duplicated_pair_ratio=1.0, evaluated_pairs=32)
        return SimpleNamespace(is_progressive=False, duplicated_pair_ratio=0.50, evaluated_pairs=0)

    result = auto_scan_mode._detect_auto_scan_mode_from_sampled_data_frames(
        FakeSource(),
        context=_AutoScanModeDetectionContext(
            interlaced_video_source_type=FakeSource,
            content_bbox_from_gray=lambda gray: (0, 0, gray.shape[1], gray.shape[0]),
            analysis_bbox_from_content_bbox=lambda bbox, _shape: bbox,
            refine_bbox_top_to_first_white_row=lambda gray, bbox, already_binary=True: bbox,
            make_classifier_grid=lambda bbox: bbox,
            sample_binary_frame=lambda binary, grid: np.array([[int(binary.sum()) - 1]], dtype=np.int32),
            classify_grid_sample=fake_classify_grid_sample,
            detect_progressive_raw_frame=fake_detect_progressive_raw_frame,
            frame_kind_data_3col=FrameKind.DATA_3COL,
            frame_kind_data_4col=FrameKind.DATA_4COL,
        ),
    )

    assert result is not None
    assert result.scan_mode == "p"
    assert sampled_frames[:2] == [6, 12]
    assert result.sampled_data_frame_ids == ("12",)
