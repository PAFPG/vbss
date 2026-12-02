from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vbsdecode.block_decode import decode_frame_blocks
from vbsdecode.constants import BYTES_PER_LINE, FRAME_HEIGHT
from vbsdecode.png_input import (
    _SEGMENT_X_OFFSETS,
    SEQUENTIAL_VIDEO_RESEEK_INTERVAL,
    InterlacedVideoFileSource,
    VideoFileSource,
    _acquire_opencv_logging,
    _binarize_video_gray,
    _BitplaneSamplingOptions,
    _interlaced_display_bbox_to_field_bbox,
    _level_image_matching_frame,
    _load_frame_from_gray,
    _release_opencv_logging,
    _sample_bitplane_rows_from_mask,
    _video_level_image,
    detect_progressive_raw_frame,
    detect_vbs_top_white_marker_shift,
    logical_pixel_sample_points,
    validate_sample_effort,
)


def _force_known_white_segment_starts(carriers: np.ndarray) -> np.ndarray:
    result = carriers.copy()
    result[:, (0, 10, 22, 32)] = 1
    return result


def _render_segment_shifted_gray(
    logical: np.ndarray,
    *,
    bbox: tuple[int, int, int, int],
    image_shape: tuple[int, int],
) -> np.ndarray:
    gray = np.zeros(image_shape, dtype=np.uint8)
    left, top, right, bottom = bbox

    base_x_edges = np.linspace(left, right, BYTES_PER_LINE + 1, dtype=np.float64)
    segment_widths = (10, 12, 10, 12)
    column_lefts: list[float] = []
    column_rights: list[float] = []
    start = 0
    for segment_index, segment_width in enumerate(segment_widths):
        stop = start + segment_width
        shifted_edges = np.linspace(
            base_x_edges[start] + _SEGMENT_X_OFFSETS[segment_index],
            base_x_edges[stop] + _SEGMENT_X_OFFSETS[segment_index],
            segment_width + 1,
            dtype=np.float64,
        )
        column_lefts.extend(shifted_edges[:-1].tolist())
        column_rights.extend(shifted_edges[1:].tolist())
        start = stop

    row_edges = np.linspace(top, bottom, FRAME_HEIGHT + 1, dtype=np.float64)
    for row_index in range(FRAME_HEIGHT):
        y0 = max(0, int(np.floor(row_edges[row_index])))
        y1 = min(image_shape[0], int(np.ceil(row_edges[row_index + 1])))
        if y0 >= y1:
            continue
        for column_index in range(BYTES_PER_LINE):
            x0 = max(0, int(np.floor(column_lefts[column_index])))
            x1 = min(image_shape[1], int(np.ceil(column_rights[column_index])))
            if x0 >= x1:
                continue
            gray[y0:y1, x0:x1] = int(logical[row_index, column_index]) * 255
    return gray


def test_validate_sample_effort_requires_positive_odd_values():
    assert validate_sample_effort(1) == 1
    assert validate_sample_effort(5) == 5

    for invalid in (0, -1, 2, 6):
        try:
            validate_sample_effort(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {invalid}")


def test_interlaced_source_converts_user_frame_to_field_pair_base():
    source = object.__new__(InterlacedVideoFileSource)
    source._scan_mode = "i"

    assert source.to_interlaced_frame_pair_base(240_000) == 480_000
    assert source.to_progressive_frame_number(480_001) == 240_000


def test_logical_pixel_sample_points_spreads_probes_evenly_on_horizontal_axis():
    assert logical_pixel_sample_points(1) == ((0.5, 0.5),)
    assert logical_pixel_sample_points(3) == (
        (0.25, 0.5),
        (0.5, 0.5),
        (0.75, 0.5),
    )
    spacing = 1.0 / 6.0
    assert logical_pixel_sample_points(5) == tuple(((index + 1) * spacing, 0.5) for index in range(5))


def test_sample_bitplane_rows_from_mask_vertical_probe_shift_changes_sampled_source_row():
    mask = np.zeros((10, BYTES_PER_LINE), dtype=bool)
    mask[1, :] = True

    sampled_default = _sample_bitplane_rows_from_mask(
        mask,
        (0, 0, BYTES_PER_LINE, 10),
        1.0,
        1.6,
        ((0.5, 0.5),),
        0,
        1,
        options=_BitplaneSamplingOptions(white_segment_start_columns=()),
    )
    sampled_shifted = _sample_bitplane_rows_from_mask(
        mask,
        (0, 0, BYTES_PER_LINE, 10),
        1.0,
        1.6,
        ((0.5, 0.5),),
        0,
        1,
        options=_BitplaneSamplingOptions(sample_y_shift=0.25, white_segment_start_columns=()),
    )

    assert np.count_nonzero(sampled_default) == 0
    assert np.count_nonzero(sampled_shifted) == BYTES_PER_LINE


def test_load_frame_from_gray_recovers_two_by_two_expanded_logical_grid():
    logical = np.fromfunction(
        lambda y, x: ((x // 3) + (y // 13)) % 2,
        (FRAME_HEIGHT, BYTES_PER_LINE),
        dtype=int,
    ).astype(np.uint8)
    logical = _force_known_white_segment_starts(logical)
    bbox = (48, 10, 752, 554)
    gray = _render_segment_shifted_gray(logical, bbox=bbox, image_shape=(600, 800))

    loaded = _load_frame_from_gray(gray, Path("synthetic"), bbox)
    expected = logical * 255

    assert loaded.bitplane.shape == (FRAME_HEIGHT, BYTES_PER_LINE)
    assert np.array_equal(loaded.bitplane, expected)


def test_decode_frame_blocks_from_loaded_frame_keeps_16_blocks_with_row_offset():
    gray = np.zeros((600, 800), dtype=np.uint8)
    bbox = (48, 10, 752, 554)
    gray[10:588, 48:752] = 255

    loaded = _load_frame_from_gray(gray, Path("synthetic-full"), bbox)

    assert len(decode_frame_blocks(loaded, row_offset=2)) == 16


def test_load_frame_from_gray_preserves_perfect_grid_with_five_probe_sampling():
    logical = np.fromfunction(
        lambda y, x: ((x // 2) + (y // 11)) % 2,
        (FRAME_HEIGHT, BYTES_PER_LINE),
        dtype=int,
    ).astype(np.uint8)
    logical = _force_known_white_segment_starts(logical)
    bbox = (48, 10, 752, 554)
    gray = _render_segment_shifted_gray(logical, bbox=bbox, image_shape=(600, 800))

    loaded = _load_frame_from_gray(gray, Path("synthetic-five"), bbox, sample_effort=5)
    expected = logical * 255

    assert np.array_equal(loaded.bitplane, expected)


def test_video_level_image_keeps_threshold_decision_and_never_ties():
    gray = np.array([[40, 110, 120, 130, 200]], dtype=np.uint8)

    levels = _video_level_image(gray, levels=(40, 200))

    # Threshold is 120: at or below it the level stays 0..3, above it 5..8.
    assert levels.tolist() == [[0, 3, 3, 5, 8]]


def test_video_level_image_otsu_mapping_is_monotonic_without_level_four():
    gradient = np.tile(np.arange(256, dtype=np.uint8), (8, 1))
    gradient[:4] = 30
    gradient[4:6] = 220

    levels = _video_level_image(gradient)[6]

    assert 4 not in levels.tolist()
    assert np.all(np.diff(levels.astype(np.int16)) >= 0)
    assert levels[0] == 0
    assert levels[-1] == 8


def test_raw_probing_samples_carrier_levels_and_marks_uncertain_bits():
    logical = np.fromfunction(
        lambda y, x: ((x // 3) + (y // 13)) % 2,
        (FRAME_HEIGHT, BYTES_PER_LINE),
        dtype=int,
    ).astype(np.uint8)
    logical = _force_known_white_segment_starts(logical)
    bbox = (48, 10, 752, 554)
    gray = _render_segment_shifted_gray(logical, bbox=bbox, image_shape=(600, 800))
    # Data row 1, column 12 carries bit 0 of data byte 1 (ODD8 segment, cell offset 2).
    single_cell = np.zeros_like(logical)
    single_cell[1, 12] = 1
    cell_pixels = _render_segment_shifted_gray(single_cell, bbox=bbox, image_shape=(600, 800)) == 255
    gray[cell_pixels] = 128
    binary_gray = _binarize_video_gray(gray)

    binary = _load_frame_from_gray(binary_gray, Path("binary"), bbox, already_binary=True)
    raw = _load_frame_from_gray(
        binary_gray,
        Path("raw"),
        bbox,
        already_binary=True,
        level_image=_video_level_image(gray),
    )

    assert set(np.unique(binary.bitplane).tolist()) <= {0x00, 0xFF}
    assert 0x00 < raw.bitplane[1, 12] < 0xFF
    other_cells = np.ones_like(raw.bitplane, dtype=bool)
    other_cells[1, 12] = False
    assert np.array_equal(raw.bitplane[other_cells], binary.bitplane[other_cells])
    assert decode_frame_blocks(binary)[0].uncertain_bits == ()
    assert decode_frame_blocks(raw)[0].uncertain_bits == (1 * 8 + 0,)


def test_interlaced_display_bbox_to_field_bbox_preserves_line_doubled_sampling():
    field_carriers = (
        np.fromfunction(
            lambda y, x: ((x // 5) + (y // 7)) % 2,
            (288, BYTES_PER_LINE),
            dtype=int,
        ).astype(np.uint8)
        * 255
    )
    field = np.zeros((288, 720), dtype=np.uint8)
    field[:, 39:699] = np.repeat(field_carriers, 15, axis=1)
    display = np.repeat(field, 2, axis=0)
    display_bbox = (39, 15, 699, 559)

    loaded_from_display = _load_frame_from_gray(display, Path("display"), display_bbox)
    loaded_from_field = _load_frame_from_gray(
        field,
        Path("field"),
        _interlaced_display_bbox_to_field_bbox(display_bbox),
    )

    assert np.array_equal(loaded_from_field.bitplane, loaded_from_display.bitplane)


def test_load_frame_from_gray_already_binary_matches_generic_gray_path():
    carriers = np.fromfunction(
        lambda y, x: ((x // 3) + (y // 11)) % 2,
        (FRAME_HEIGHT, BYTES_PER_LINE),
        dtype=int,
    ).astype(np.uint8)
    carriers = _force_known_white_segment_starts(carriers)
    bbox = (48, 10, 752, 554)
    gray = _render_segment_shifted_gray(carriers, bbox=bbox, image_shape=(600, 800))

    loaded_from_gray = _load_frame_from_gray(gray, Path("carrier-gray"), bbox)
    loaded_from_binary = _load_frame_from_gray(
        gray,
        Path("carrier-binary"),
        bbox,
        already_binary=True,
    )

    assert np.array_equal(loaded_from_gray.bitplane, carriers * 255)
    assert np.array_equal(loaded_from_binary.bitplane, carriers * 255)


def test_load_frame_from_gray_forces_segment_start_carriers_to_white():
    carriers = np.zeros((FRAME_HEIGHT, BYTES_PER_LINE), dtype=np.uint8)
    bbox = (48, 10, 752, 554)
    gray = _render_segment_shifted_gray(carriers, bbox=bbox, image_shape=(600, 800))

    loaded = _load_frame_from_gray(gray, Path("forced-white"), bbox)

    assert np.all(loaded.bitplane[:, (0, 10, 22, 32)] == 255)


def test_load_frame_from_gray_accepts_full_height_sampling_at_bottom_edge():
    bbox = (30, 8, 690, 288)
    gray = np.zeros((288, 720), dtype=np.uint8)
    gray[:, bbox[0] : bbox[2]] = 255

    loaded = _load_frame_from_gray(gray, Path("truncated-capacity"), bbox)

    assert loaded.logical_row_capacity == FRAME_HEIGHT
    assert loaded.bitplane.shape == (FRAME_HEIGHT, BYTES_PER_LINE)
    assert np.all(loaded.bitplane[:, (0, 10, 22, 32)] == 255)
    sampled = loaded.sample_rows(0, FRAME_HEIGHT)
    assert np.array_equal(sampled, loaded.bitplane)


def test_detect_vbs_top_white_marker_shift_requires_dark_rows_after_bright_top_edge():
    gray = np.zeros((40, 220), dtype=np.uint8)
    bbox = (20, 10, 180, 30)
    gray[10, 20:180] = 255

    assert detect_vbs_top_white_marker_shift(gray, bbox, already_binary=True) == 2

    gray[11, 20:180] = 255
    assert detect_vbs_top_white_marker_shift(gray, bbox, already_binary=True) == 0


def test_video_file_source_uses_grab_for_small_forward_skips(monkeypatch):
    class FakeCapture:
        def __init__(self):
            self.grab_calls = 0
            self.set_calls: list[tuple[int, int]] = []

        def grab(self) -> bool:
            self.grab_calls += 1
            return True

        def set(self, prop: int, value: int) -> bool:
            self.set_calls.append((prop, value))
            return True

        def read(self):
            return True, np.zeros((2, 2), dtype=np.uint8)

    fake_cv2 = SimpleNamespace(
        CAP_PROP_POS_FRAMES=1,
        utils=SimpleNamespace(
            logging=SimpleNamespace(
                LOG_LEVEL_ERROR=2,
                getLogLevel=lambda: 3,
                setLogLevel=lambda _level: None,
            )
        ),
    )
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    source = VideoFileSource.__new__(VideoFileSource)
    source._cap = FakeCapture()
    source._next = 10
    source._frame_height = 2
    source._path = Path("synthetic.mp4")

    gray = source._read_raw_gray_frame(13)

    assert gray.shape == (2, 2)
    assert source._cap.grab_calls == 3
    assert source._cap.set_calls == []
    assert source._next == 14


def test_video_file_source_configures_direct_luminance_and_restores_logging(monkeypatch):
    log_levels: list[int] = []

    class FakeCapture:
        def __init__(self, path: str):
            self.path = path
            self.released = False
            self.set_calls: list[tuple[int, int]] = []

        def isOpened(self) -> bool:
            return True

        def set(self, prop: int, value: int) -> bool:
            self.set_calls.append((prop, value))
            return True

        def get(self, prop: int) -> float:
            return {
                fake_cv2.CAP_PROP_FRAME_HEIGHT: 2,
                fake_cv2.CAP_PROP_FPS: 25,
                fake_cv2.CAP_PROP_FRAME_COUNT: 10,
            }[prop]

        def read(self):
            return True, np.array([[1, 2], [3, 4], [5, 6]], dtype=np.uint8)

        def release(self) -> None:
            self.released = True

    fake_cv2 = SimpleNamespace(
        CAP_PROP_CONVERT_RGB=1,
        CAP_PROP_FRAME_HEIGHT=2,
        CAP_PROP_FPS=3,
        CAP_PROP_FRAME_COUNT=4,
        VideoCapture=FakeCapture,
        utils=SimpleNamespace(
            logging=SimpleNamespace(
                LOG_LEVEL_ERROR=2,
                getLogLevel=lambda: 3,
                setLogLevel=log_levels.append,
            )
        ),
    )
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    source = VideoFileSource(Path("synthetic.mp4"))
    gray = source._read_raw_gray_frame(0)
    source.close()

    assert source._cap.set_calls == [(fake_cv2.CAP_PROP_CONVERT_RGB, 0)]
    assert np.array_equal(gray, np.array([[1, 2], [3, 4]], dtype=np.uint8))
    assert source._cap.released is True
    assert log_levels == [fake_cv2.utils.logging.LOG_LEVEL_ERROR, 3]


def test_opencv_logging_stays_suppressed_until_last_source_closes():
    log_levels: list[int] = []
    fake_cv2 = SimpleNamespace(
        utils=SimpleNamespace(
            logging=SimpleNamespace(
                LOG_LEVEL_ERROR=2,
                getLogLevel=lambda: 3,
                setLogLevel=log_levels.append,
            )
        )
    )

    _acquire_opencv_logging(fake_cv2)
    _acquire_opencv_logging(fake_cv2)
    _release_opencv_logging(fake_cv2)

    assert log_levels == [fake_cv2.utils.logging.LOG_LEVEL_ERROR]

    _release_opencv_logging(fake_cv2)

    assert log_levels == [fake_cv2.utils.logging.LOG_LEVEL_ERROR, 3]


def test_opencv_logging_tracks_backends_independently():
    first_log_levels: list[int] = []
    second_log_levels: list[int] = []
    first_cv2 = SimpleNamespace(
        utils=SimpleNamespace(
            logging=SimpleNamespace(
                LOG_LEVEL_ERROR=2,
                getLogLevel=lambda: 3,
                setLogLevel=first_log_levels.append,
            )
        )
    )
    second_cv2 = SimpleNamespace(
        utils=SimpleNamespace(
            logging=SimpleNamespace(
                LOG_LEVEL_ERROR=2,
                getLogLevel=lambda: 4,
                setLogLevel=second_log_levels.append,
            )
        )
    )

    _acquire_opencv_logging(first_cv2)
    _acquire_opencv_logging(second_cv2)
    _release_opencv_logging(first_cv2)
    _release_opencv_logging(second_cv2)

    assert first_log_levels == [2, 3]
    assert second_log_levels == [2, 4]


def test_video_file_source_periodically_reseeks_long_sequential_reads(monkeypatch):
    class FakeCapture:
        def __init__(self):
            self.grab_calls = 0
            self.set_calls: list[tuple[int, int]] = []

        def grab(self) -> bool:
            self.grab_calls += 1
            return True

        def set(self, prop: int, value: int) -> bool:
            self.set_calls.append((prop, value))
            return True

        def read(self):
            return True, np.zeros((2, 2), dtype=np.uint8)

    fake_cv2 = SimpleNamespace(
        CAP_PROP_POS_FRAMES=1,
        utils=SimpleNamespace(
            logging=SimpleNamespace(
                LOG_LEVEL_ERROR=2,
                getLogLevel=lambda: 3,
                setLogLevel=lambda _level: None,
            )
        ),
    )
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    source = VideoFileSource.__new__(VideoFileSource)
    source._cap = FakeCapture()
    source._next = SEQUENTIAL_VIDEO_RESEEK_INTERVAL
    source._last_hard_seek_frame = 0
    source._frame_height = 2
    source._path = Path("synthetic.mp4")

    gray = source._read_raw_gray_frame(SEQUENTIAL_VIDEO_RESEEK_INTERVAL)

    assert gray.shape == (2, 2)
    assert source._cap.grab_calls == 0
    assert source._cap.set_calls == [(fake_cv2.CAP_PROP_POS_FRAMES, SEQUENTIAL_VIDEO_RESEEK_INTERVAL)]
    assert source._next == SEQUENTIAL_VIDEO_RESEEK_INTERVAL + 1
    assert source._last_hard_seek_frame == SEQUENTIAL_VIDEO_RESEEK_INTERVAL


def test_video_source_reseeks_when_dropped_frames_advance_timestamp(monkeypatch):
    class FakeCapture:
        def __init__(self):
            self.timestamps = iter((440.0, 400.0))
            self.set_calls = []

        def read(self):
            return True, np.zeros((2, 2), dtype=np.uint8)

        def get(self, _prop):
            return next(self.timestamps)

        def set(self, prop, value):
            self.set_calls.append((prop, value))
            return True

    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace(CAP_PROP_POS_FRAMES=1, CAP_PROP_POS_MSEC=2))
    source = VideoFileSource.__new__(VideoFileSource)
    source._cap = FakeCapture()
    source._next = 10
    source._fps = 25.0
    source._frame_height = 2
    source._path = Path("dropped.avi")
    source._last_timestamp_position = (9, 360.0)

    source._read_raw_gray_frame(10)

    assert source._cap.set_calls == [(1, 10)]
    assert source._last_timestamp_position == (10, 400.0)
    assert source._next == 11


def test_video_file_source_prepare_scan_start_forces_next_read_to_seek(monkeypatch):
    class FakeCapture:
        def __init__(self):
            self.grab_calls = 0
            self.set_calls: list[tuple[int, int]] = []

        def grab(self) -> bool:
            self.grab_calls += 1
            return True

        def set(self, prop: int, value: int) -> bool:
            self.set_calls.append((prop, value))
            return True

        def read(self):
            return True, np.zeros((2, 2), dtype=np.uint8)

    fake_cv2 = SimpleNamespace(
        CAP_PROP_POS_FRAMES=1,
        utils=SimpleNamespace(
            logging=SimpleNamespace(
                LOG_LEVEL_ERROR=2,
                getLogLevel=lambda: 3,
                setLogLevel=lambda _level: None,
            )
        ),
    )
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    source = VideoFileSource.__new__(VideoFileSource)
    source._cap = FakeCapture()
    source._next = 120
    source._last_hard_seek_frame = 96
    source._frame_height = 2
    source._sync_anchor_xs = (1, 2, 3, 4)
    source._header_search_gray = (100, np.zeros((2, 2), dtype=np.uint8))
    source._sequence_sync_gray = (100, np.zeros((2, 2), dtype=np.uint8), (0, 0, 1, 1), (0, 0, 1, 1))
    source._path = Path("synthetic.mp4")

    source.prepare_scan_start(240)
    gray = source._read_raw_gray_frame(240)

    assert gray.shape == (2, 2)
    assert source._cap.grab_calls == 0
    assert source._cap.set_calls == [(fake_cv2.CAP_PROP_POS_FRAMES, 240)]
    assert source._next == 241
    assert source._sync_anchor_xs is None
    assert not hasattr(source, "_header_search_gray")
    assert not hasattr(source, "_sequence_sync_gray")


def test_video_file_source_reports_absolute_video_timestamp_from_frame_number():
    source = VideoFileSource.__new__(VideoFileSource)
    source._fps = 25.0

    assert source.video_time_seconds(48300) == 1932.0


def test_video_file_source_video_info_formats_duration_and_uppercases_codec(monkeypatch):
    class FakeCapture:
        def get(self, prop: int) -> float:
            values = {
                fake_cv2.CAP_PROP_FRAME_WIDTH: 720,
                fake_cv2.CAP_PROP_FRAME_HEIGHT: 576,
                fake_cv2.CAP_PROP_FOURCC: ord("h") | (ord("2") << 8) | (ord("6") << 16) | (ord("4") << 24),
                fake_cv2.CAP_PROP_BITRATE: 2649,
                fake_cv2.CAP_PROP_SAR_NUM: 1,
                fake_cv2.CAP_PROP_SAR_DEN: 1,
                fake_cv2.CAP_PROP_ORIENTATION_META: 0,
            }
            return values[prop]

    fake_cv2 = SimpleNamespace(
        CAP_PROP_FRAME_WIDTH=1,
        CAP_PROP_FRAME_HEIGHT=2,
        CAP_PROP_FOURCC=3,
        CAP_PROP_BITRATE=4,
        CAP_PROP_SAR_NUM=5,
        CAP_PROP_SAR_DEN=6,
        CAP_PROP_ORIENTATION_META=7,
    )
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    source = VideoFileSource.__new__(VideoFileSource)
    source._cap = FakeCapture()
    source._fps = 25.0
    source._total = 277493

    assert source.video_info == "720x576, 25.00 fps, codec: H264, bitrate: 2649 kbps, 277493 frames, 03:04:59.720s"


def test_binarize_video_gray_can_use_levels_instead_of_otsu(monkeypatch):
    gray = np.array(
        [
            [20, 80, 120],
            [160, 220, 250],
        ],
        dtype=np.uint8,
    )

    fake_cv2 = SimpleNamespace(
        THRESH_BINARY=0,
        THRESH_OTSU=0,
        threshold=lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("Otsu path should not run")),
    )
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    binary = _binarize_video_gray(gray, (50, 230))

    assert np.array_equal(
        binary,
        np.array(
            [
                [0, 0, 0],
                [255, 255, 255],
            ],
            dtype=np.uint8,
        ),
    )


def test_detect_progressive_raw_frame_accepts_duplicated_line_pairs():
    rng = np.random.default_rng(1234)
    bbox = (20, 10, 180, 110)
    gray = np.zeros((128, 200), dtype=np.uint8)
    base_rows = rng.integers(0, 256, size=((bbox[3] - bbox[1]) // 2, bbox[2] - bbox[0]), dtype=np.uint8)
    duplicated = np.repeat(base_rows, 2, axis=0).astype(np.int16)
    duplicated += rng.integers(-3, 4, size=duplicated.shape, dtype=np.int16)
    gray[bbox[1] : bbox[3], bbox[0] : bbox[2]] = np.clip(duplicated, 0, 255).astype(np.uint8)

    detection = detect_progressive_raw_frame(gray, bbox)

    assert detection.is_progressive is True
    assert detection.duplicated_pair_ratio >= 0.9
    assert detection.evaluated_pairs >= 24


def test_detect_progressive_raw_frame_rejects_non_duplicated_adjacent_lines():
    rng = np.random.default_rng(4321)
    bbox = (20, 10, 180, 110)
    gray = np.zeros((128, 200), dtype=np.uint8)
    even_rows = rng.integers(0, 256, size=((bbox[3] - bbox[1]) // 2, bbox[2] - bbox[0]), dtype=np.uint8)
    odd_rows = np.roll(even_rows, 11, axis=1).astype(np.int16)
    odd_rows += 40
    interleaved = np.empty((bbox[3] - bbox[1], bbox[2] - bbox[0]), dtype=np.uint8)
    interleaved[0::2] = even_rows
    interleaved[1::2] = np.clip(odd_rows, 0, 255).astype(np.uint8)
    gray[bbox[1] : bbox[3], bbox[0] : bbox[2]] = interleaved

    detection = detect_progressive_raw_frame(gray, bbox)

    assert detection.is_progressive is False
    assert detection.duplicated_pair_ratio <= 0.2


def test_detect_progressive_raw_frame_uses_active_content_inside_bbox():
    rng = np.random.default_rng(2468)
    bbox = (10, 10, 190, 118)
    inner_bbox = (40, 42, 160, 78)
    gray = np.zeros((128, 200), dtype=np.uint8)
    base_rows = rng.integers(
        0, 256, size=((inner_bbox[3] - inner_bbox[1]) // 2, inner_bbox[2] - inner_bbox[0]), dtype=np.uint8
    )
    duplicated = np.repeat(base_rows, 2, axis=0).astype(np.int16)
    duplicated += rng.integers(-2, 3, size=duplicated.shape, dtype=np.int16)
    gray[inner_bbox[1] : inner_bbox[3], inner_bbox[0] : inner_bbox[2]] = np.clip(duplicated, 0, 255).astype(np.uint8)

    detection = detect_progressive_raw_frame(gray, bbox)

    assert detection.is_progressive is True
    assert detection.duplicated_pair_ratio >= 0.9
    assert detection.evaluated_pairs >= 12


def test_detect_progressive_raw_frame_accepts_small_progressive_band():
    rng = np.random.default_rng(1357)
    bbox = (20, 10, 180, 40)
    gray = np.zeros((64, 200), dtype=np.uint8)
    base_rows = rng.integers(0, 256, size=((bbox[3] - bbox[1]) // 2, bbox[2] - bbox[0]), dtype=np.uint8)
    duplicated = np.repeat(base_rows, 2, axis=0).astype(np.int16)
    duplicated += rng.integers(-2, 3, size=duplicated.shape, dtype=np.int16)
    gray[bbox[1] : bbox[3], bbox[0] : bbox[2]] = np.clip(duplicated, 0, 255).astype(np.uint8)

    detection = detect_progressive_raw_frame(gray, bbox)

    assert detection.is_progressive is True
    assert detection.duplicated_pair_ratio >= 0.9
    assert detection.evaluated_pairs >= 12


def test_detect_progressive_raw_frame_rejects_sync_like_vertical_stripes():
    bbox = (20, 10, 180, 110)
    gray = np.zeros((128, 200), dtype=np.uint8)
    stripe = (np.arange(bbox[2] - bbox[0], dtype=np.uint8) % 8 < 4).astype(np.uint8) * 255
    gray[bbox[1] : bbox[3], bbox[0] : bbox[2]] = np.tile(stripe, (bbox[3] - bbox[1], 1))

    detection = detect_progressive_raw_frame(gray, bbox)

    assert detection.is_progressive is False
    assert detection.evaluated_pairs == 0


def test_level_image_of_field_is_line_doubled_to_match_display_gray():
    field_levels = np.arange(6, dtype=np.uint8).reshape(3, 2)

    doubled = _level_image_matching_frame(field_levels, np.zeros((6, 2), dtype=np.uint8))

    assert np.array_equal(doubled, np.repeat(field_levels, 2, axis=0))
    assert _level_image_matching_frame(field_levels, np.zeros((3, 2), dtype=np.uint8)) is field_levels
    assert _level_image_matching_frame(None, np.zeros((6, 2), dtype=np.uint8)) is None
    with pytest.raises(ValueError, match="does not match"):
        _level_image_matching_frame(field_levels, np.zeros((5, 2), dtype=np.uint8))
