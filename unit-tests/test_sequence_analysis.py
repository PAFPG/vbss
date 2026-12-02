from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vbsdecode.block_decode import DecodedBlock, MatchResult
from vbsdecode.header_decode import HeaderFrameDetection, HeaderParse, header_detection_is_acceptable
from vbsdecode.png_input import FrameSource
from vbsdecode.sequence_analysis import (
    DataDecodeAlignment,
    _adjust_bbox_for_vbs_top_white_marker,
    _classify_frame_type,
    _decode_track_quality,
    _find_header_detection_from_source,
    _iter_data_decode_bboxes,
    _refine_floppy_first_data_frame,
    _retune_data_only_first_data_frame,
    find_data_decode_alignment,
)
from vbsdecode.sync_scan import detect_data_band_anchor_xs_from_array


def _header_parse(
    *,
    type_code: int,
    type_name: str,
    name: str,
    date_text: str | None = None,
    date_is_zero: bool = False,
) -> HeaderParse:
    return HeaderParse(
        type_code=type_code,
        type_name=type_name,
        name=name,
        raw_name=name.encode("latin-1", errors="ignore"),
        date_days=0,
        date_minutes=0,
        date_ticks=0,
        date_is_zero=date_is_zero,
        date_text=date_text,
    )


def _detection(
    *,
    score: int,
    block_indices: tuple[int, ...],
    parsed: HeaderParse,
    verified_block_count: int = 0,
) -> HeaderFrameDetection:
    return HeaderFrameDetection(
        sync_frame=521,
        header_frame=522,
        anchor_xs=(10, 186, 362, 538),
        y0=7,
        y1=551,
        row_offset=4,
        variant="raw",
        parsed=parsed,
        block_indices=block_indices,
        score=score,
        verified_block_count=verified_block_count,
    )


class TestHeaderDetectionAcceptance:
    def test_accepts_modern_multi_block_header(self):
        parsed = _header_parse(
            type_code=2,
            type_name="AmigaDOS Floppy",
            name="Copy_of_Workbench1.3",
            date_text="1993-01-01 12:00:00",
        )
        detection = _detection(score=320, block_indices=(3, 5), parsed=parsed, verified_block_count=2)
        assert header_detection_is_acceptable(detection) is True

    def test_accepts_strong_single_block_legacy_header(self):
        parsed = _header_parse(
            type_code=2,
            type_name="AmigaDOS Floppy",
            name="PD Pack #3",
            date_text=None,
            date_is_zero=True,
        )
        detection = _detection(score=170, block_indices=(3,), parsed=parsed, verified_block_count=1)
        assert header_detection_is_acceptable(detection) is True

    def test_rejects_single_block_without_verified_checksum(self):
        parsed = _header_parse(
            type_code=2,
            type_name="AmigaDOS Floppy",
            name="PD Pack #3",
            date_text=None,
            date_is_zero=True,
        )
        detection = _detection(score=169, block_indices=(3,), parsed=parsed, verified_block_count=0)
        assert header_detection_is_acceptable(detection) is False

    def test_accepts_single_verified_block_regardless_of_name_shape(self):
        parsed = _header_parse(type_code=2, type_name="AmigaDOS Floppy", name="NDOS")
        detection = _detection(score=186, block_indices=(3,), parsed=parsed, verified_block_count=1)
        assert header_detection_is_acceptable(detection) is True

    def test_rejects_unknown_single_block_false_positive(self):
        parsed = _header_parse(type_code=0, type_name="Unknown", name='D*E"A!^', date_text=None)
        detection = _detection(score=188, block_indices=(5,), parsed=parsed, verified_block_count=1)
        assert header_detection_is_acceptable(detection) is False


def test_data_decode_alignment_uses_stored_bbox_when_present():
    alignment = DataDecodeAlignment(
        start_frame=266,
        anchor_xs=(29, 222, 414, 607),
        y0=18,
        y1=562,
        row_offset=0,
        frames=1,
        present_blocks=tuple(range(94)),
        missing_blocks=(),
        checksum_blocks=94,
        bbox=(0, 18, 720, 562),
    )

    assert alignment.to_analysis_bbox() == (0, 18, 720, 562)


def test_refine_floppy_first_data_frame_keeps_earliest_expected_track_sequence(monkeypatch, tmp_path):
    source = SimpleNamespace(video_dir=tmp_path / "startech")
    starts = (407, 425, 443)
    alignments = {
        start: DataDecodeAlignment(
            start_frame=start,
            anchor_xs=(24, 191, 358, 525),
            y0=16,
            y1=560,
            row_offset=0,
            frames=6,
            present_blocks=tuple(range(94)),
            missing_blocks=(),
            checksum_blocks=checksum_blocks,
        )
        for start, checksum_blocks in ((407, 87), (425, 93), (443, 92))
    }
    track_numbers = {407: (11, (1,)), 425: (11, (0,)), 443: (11, (3,))}
    events: list[tuple[int, str]] = []

    monkeypatch.setattr(
        "vbsdecode.sequence_analysis.find_data_decode_alignment", lambda **kwargs: alignments[kwargs["start_frame"]]
    )
    monkeypatch.setattr(
        "vbsdecode.sequence_analysis._decode_track_quality",
        lambda source, start_frame, alignment, frame_count=None: track_numbers[start_frame],
    )

    first_frame, alignment = _refine_floppy_first_data_frame(
        source,
        first_data_frame=starts[0],
        analysis_bbox=(24, 16, 693, 560),
        preferred_row_offset=0,
        max_frame_number=500,
        emit_event=lambda frame_nr, message: events.append((frame_nr, message)),
    )

    assert first_frame == 407
    assert alignment is alignments[407]
    assert not any("Adjusted first data frame" in message for _, message in events)


def _refine_with_track_quality(monkeypatch, tmp_path, track_quality):
    starts = tuple(sorted(track_quality))
    alignments = {
        start: DataDecodeAlignment(
            start_frame=start,
            anchor_xs=(24, 191, 358, 525),
            y0=16,
            y1=560,
            row_offset=0,
            frames=6,
            present_blocks=tuple(range(46)),
            missing_blocks=tuple(range(46, 94)),
            checksum_blocks=46,
        )
        for start in starts
    }
    monkeypatch.setattr(
        "vbsdecode.sequence_analysis.find_data_decode_alignment", lambda **kwargs: alignments[kwargs["start_frame"]]
    )
    monkeypatch.setattr(
        "vbsdecode.sequence_analysis._decode_track_quality",
        lambda source, start_frame, alignment, frame_count=None: track_quality[start_frame],
    )
    first_frame, _alignment = _refine_floppy_first_data_frame(
        SimpleNamespace(video_dir=tmp_path / "lemmings"),
        first_data_frame=starts[0],
        analysis_bbox=(24, 16, 693, 560),
        preferred_row_offset=0,
        max_frame_number=starts[-1] + 100,
        emit_event=lambda frame_nr, message: None,
    )
    return first_frame


def test_refine_floppy_first_data_frame_keeps_first_track_of_weak_probe_in_track_order(monkeypatch, tmp_path):
    # Lemmings (AdamZeku tape): the raw probe decodes only 46/94 blocks, so the good sector count
    # of T00.1 (3) is lower than that of T00.0 (5) although the track order 1 -> 0 -> 3 is intact.
    first_frame = _refine_with_track_quality(
        monkeypatch, tmp_path, {71431: (3, (1,)), 71449: (5, (0,)), 71467: (3, (3,))}
    )

    assert first_frame == 71431


def test_refine_floppy_first_data_frame_skips_candidate_outside_track_order(monkeypatch, tmp_path):
    first_frame = _refine_with_track_quality(monkeypatch, tmp_path, {407: (2, ()), 425: (4, (1,)), 443: (3, (0,))})

    assert first_frame == 425


def test_retune_data_only_first_data_frame_prefers_earliest_expected_stride_phase(monkeypatch, tmp_path):
    source = SimpleNamespace(video_dir=tmp_path / "q37")
    probe_kwargs: list[tuple[int, int, int | None]] = []
    probe_alignments = {
        485: DataDecodeAlignment(485, (35, 203, 371, 538), 16, 560, 0, 1, tuple(range(16)), tuple(range(16, 94)), 16),
        503: DataDecodeAlignment(503, (35, 203, 371, 538), 16, 560, 0, 1, tuple(range(15)), tuple(range(15, 94)), 15),
        520: DataDecodeAlignment(520, (35, 203, 371, 538), 16, 560, 0, 1, tuple(range(14)), tuple(range(14, 94)), 13),
        521: DataDecodeAlignment(521, (35, 203, 371, 538), 16, 560, 0, 1, tuple(range(16)), tuple(range(16, 94)), 16),
    }
    full_alignment = DataDecodeAlignment(485, (35, 203, 371, 538), 16, 560, 0, 6, tuple(range(94)), (), 87)
    events: list[tuple[int, str]] = []

    def fake_find_data_decode_alignment(**kwargs):
        start_frame = kwargs["start_frame"]
        max_frames = kwargs.get("max_frames")
        if max_frames == 1:
            probe_kwargs.append((kwargs["max_top_shift"], kwargs["max_x_shift"], max_frames))
            if start_frame not in probe_alignments:
                raise ValueError("no alignment")
            return probe_alignments[start_frame]
        assert start_frame == 485
        return full_alignment

    def fake_decode_track_quality(source, start_frame, alignment, frame_count=None):
        track_quality = {
            485: (11, (10,)),
            503: (11, (13,)),
            520: (10, (12, 13)),
            521: (11, (12,)),
        }
        return track_quality[start_frame]

    monkeypatch.setattr("vbsdecode.sequence_analysis.find_data_decode_alignment", fake_find_data_decode_alignment)
    monkeypatch.setattr("vbsdecode.sequence_analysis._decode_track_quality", fake_decode_track_quality)

    first_frame, alignment = _retune_data_only_first_data_frame(
        source,
        first_data_frame=520,
        analysis_bbox=(35, 16, 691, 560),
        preferred_row_offset=0,
        min_frame_number=480,
        max_frame_number=560,
        emit_event=lambda frame_nr, message: events.append((frame_nr, message)),
    )

    assert first_frame == 485
    assert alignment is full_alignment
    assert events == [(485, "Adjusted first data frame: 520 -> 485")]
    assert probe_kwargs
    assert all(kwargs == (0, 0, 1) for kwargs in probe_kwargs)


def test_decode_track_quality_does_not_run_repair(monkeypatch):
    gray = np.zeros((40, 40), dtype=np.uint8)
    assemble_calls: list[bool] = []

    source = SimpleNamespace(
        supports_time_range=False,
        load_gray=lambda frame_number: gray,
        build_loaded_frame=lambda frame_number, _frame_gray, bbox, anchor_xs, already_binary: SimpleNamespace(),
    )
    alignment = DataDecodeAlignment(
        start_frame=100,
        anchor_xs=(24, 191, 358, 525),
        y0=16,
        y1=560,
        row_offset=0,
        frames=6,
        present_blocks=(),
        missing_blocks=(),
        checksum_blocks=0,
    )

    monkeypatch.setattr(
        "vbsdecode.sequence_analysis.refine_bbox_top_to_first_white_row", lambda gray, bbox, already_binary=False: bbox
    )
    monkeypatch.setattr("vbsdecode.sequence_analysis.decode_frame_blocks", lambda loaded, row_offset=0: ())

    def fake_assemble_track_from_blocks(
        blocks, *, repair=True, desperate_repair=False, repair_progress_prefix="", quiet_repair=False
    ):
        assemble_calls.append(repair)
        return SimpleNamespace(raw_track=b"")

    monkeypatch.setattr("vbsdecode.sequence_analysis.assemble_track_from_blocks", fake_assemble_track_from_blocks)
    monkeypatch.setattr("vbsdecode.sequence_analysis.decode_track_sectors", lambda raw_track, **_kwargs: ())

    assert _decode_track_quality(source, start_frame=100, alignment=alignment, frame_count=1) == (0, ())
    assert assemble_calls == [False]


def test_detect_data_band_anchor_xs_from_array_returns_band_starts():
    gray = np.zeros((80, 220), dtype=np.uint8)
    gray[10:70, 10:42] = 255
    gray[10:70, 58:90] = 255
    gray[10:70, 108:140] = 255
    gray[10:70, 160:192] = 255

    assert detect_data_band_anchor_xs_from_array(gray, (0, 0, 220, 80)) == (10, 58, 108, 160)


def test_find_data_decode_alignment_prefers_data_band_anchor_xs_when_sync_anchor_detection_fails(monkeypatch):
    gray = np.zeros((80, 220), dtype=np.uint8)
    gray[10:70, 10:42] = 255
    gray[10:70, 58:90] = 255
    gray[10:70, 108:140] = 255
    gray[10:70, 160:192] = 255
    recorded_anchor_xs: list[tuple[int, int, int, int] | None] = []

    class FakeSource(FrameSource):
        supports_time_range = False
        sync_anchor_xs = None
        video_dir = Path("test-video")

        def load_gray(self, frame_nr: int) -> np.ndarray:
            return gray

        def build_loaded_frame(self, frame_nr, _frame_gray, bbox, anchor_xs=None, already_binary=False):
            recorded_anchor_xs.append(anchor_xs)
            return SimpleNamespace()

    monkeypatch.setattr(
        "vbsdecode.sequence_analysis.detect_sync_anchor_xs_from_array", lambda gray, analysis_bbox: None
    )
    monkeypatch.setattr(
        "vbsdecode.sequence_analysis.refine_bbox_top_to_first_white_row", lambda gray, bbox, already_binary=False: bbox
    )
    monkeypatch.setattr("vbsdecode.sequence_analysis.decode_frame_blocks", lambda loaded, row_offset=0: ())

    alignment = find_data_decode_alignment(
        source=FakeSource(),
        start_frame=0,
        analysis_bbox=(0, 0, 220, 80),
        max_frames=1,
        row_offsets=(0,),
        preferred_row_offset=0,
    )

    assert alignment.anchor_xs == (10, 58, 108, 160)
    assert recorded_anchor_xs == [(10, 58, 108, 160), (10, 58, 108, 160)]


def test_find_data_decode_alignment_raises_when_anchor_xs_cannot_be_detected(monkeypatch):
    gray = np.zeros((80, 220), dtype=np.uint8)

    class FakeSource(FrameSource):
        supports_time_range = False
        sync_anchor_xs = None
        video_dir = Path("test-video")

        def load_gray(self, frame_nr: int) -> np.ndarray:
            return gray

        def build_loaded_frame(self, frame_nr, _frame_gray, bbox, anchor_xs=None, already_binary=False):
            raise AssertionError("build_loaded_frame should not be called without detected anchor_xs")

    monkeypatch.setattr(
        "vbsdecode.sequence_analysis.detect_sync_anchor_xs_from_array", lambda gray, analysis_bbox: None
    )
    monkeypatch.setattr(
        "vbsdecode.sequence_analysis.detect_data_band_anchor_xs_from_array", lambda gray, analysis_bbox: None
    )

    with pytest.raises(ValueError, match="could not detect anchor_xs"):
        find_data_decode_alignment(
            source=FakeSource(),
            start_frame=0,
            analysis_bbox=(0, 0, 220, 80),
            max_frames=1,
            row_offsets=(0,),
            preferred_row_offset=0,
        )


class TestAnalysisHelpers:
    def test_adjust_bbox_for_vbs_top_white_marker_shifts_y0_for_video_source(self):
        class FakeSource(FrameSource):
            supports_time_range = True

        gray = np.zeros((60, 200), dtype=np.uint8)
        gray[10, 20:180] = 255
        events: list[tuple[int, str]] = []

        bbox, shift = _adjust_bbox_for_vbs_top_white_marker(
            FakeSource(),
            gray,
            (20, 10, 180, 30),
            frame_nr=17,
            apply_shift=True,
            emit_event=lambda frame_nr, message: events.append((frame_nr, message)),
        )

        assert bbox == (20, 12, 180, 32)
        assert shift == 2
        assert events == [(17, "Detected VBS top white marker: shifting y0 by +2 px")]

    def test_classify_frame_uses_scanned_first_white_row_as_y0(self, monkeypatch):
        class FakeSource(FrameSource):
            def load_frame(self, n: int, bbox):
                return SimpleNamespace(bbox=bbox)

        gray = np.zeros((40, 30), dtype=np.uint8)
        gray[23:, 10:20] = 255

        def fake_decode_frame_blocks(loaded, row_offset=0):
            if loaded.bbox[1] != 23 or row_offset != 0:
                return ()
            return tuple(
                DecodedBlock(
                    header_sync=MatchResult(0x02, 0),
                    checksum=MatchResult(index & 0xFF, 0),
                    block_high=MatchResult(0, 0),
                    block_low=MatchResult(index, 0),
                    data=b"\x00" * 64,
                    data_distances=(0,) * 64,
                )
                for index in range(8)
            )

        monkeypatch.setattr("vbsdecode.sequence_analysis.detect_fast_sync_from_array", lambda gray: None)
        monkeypatch.setattr("vbsdecode.sequence_analysis.decode_frame_blocks", fake_decode_frame_blocks)

        classification = _classify_frame_type(FakeSource(), 0, gray=gray, analysis_bbox=(10, 20, 20, 30))

        assert classification.kind == "data"
        assert classification.row_offset == 0

    def test_find_data_decode_alignment_refines_y0_for_each_frame(self, monkeypatch):
        class FakeSource(FrameSource):
            sync_anchor_xs = (10, 13, 16, 19)
            video_dir = None

            def load_gray(self, n: int):
                gray = np.zeros((60, 40), dtype=np.uint8)
                gray[(21 + n) :, 10:20] = 255
                return gray

            def label(self, n: int) -> str:
                return f"{n:04d}"

        def make_block(block_number: int) -> DecodedBlock:
            return DecodedBlock(
                header_sync=MatchResult(0x02, 0),
                checksum=MatchResult(block_number & 0xFF, 0),
                block_high=MatchResult(0, 0),
                block_low=MatchResult(block_number, 0),
                data=b"\x00" * 64,
                data_distances=(0,) * 64,
            )

        def fake_decode_frame_blocks(loaded, row_offset=0):
            frame_index = int(str(loaded.path))
            expected_top = 21 + frame_index
            if loaded.bbox[1] != expected_top or row_offset != 0:
                return ()
            start = 47 * frame_index
            stop = 94 if frame_index == 1 else 47
            return tuple(make_block(index) for index in range(start, stop))

        monkeypatch.setattr("vbsdecode.sequence_analysis.decode_frame_blocks", fake_decode_frame_blocks)

        alignment = find_data_decode_alignment(
            source=FakeSource(),
            start_frame=0,
            analysis_bbox=(10, 20, 20, 30),
            max_frames=2,
            max_top_shift=0,
            max_x_shift=0,
            row_offsets=(0,),
        )

        assert alignment.y0 == 21
        assert alignment.y1 == 31
        assert len(alignment.present_blocks) == 94
        assert alignment.checksum_blocks == 94

    def test_iter_data_decode_bboxes_clamps_to_image_bounds(self):
        boxes = tuple(
            _iter_data_decode_bboxes(
                (45, 16, 749, 560),
                max_top_shift=0,
                max_x_shift=4,
                gray_shape=(572, 752),
            )
        )

        assert boxes[0] == (45, 16, 749, 560)
        assert (48, 16, 752, 560) in boxes
        assert all(0 <= left < right <= 752 for left, _top, right, _bottom in boxes)
        assert all(0 <= top < bottom <= 572 for _left, top, _right, bottom in boxes)


def test_find_header_detection_from_source_uses_secondary_plan_before_fallback(monkeypatch):
    observed: dict[str, object] = {}
    detection = HeaderFrameDetection(
        sync_frame=1,
        header_frame=2,
        anchor_xs=(48, 224, 400, 576),
        y0=13,
        y1=557,
        row_offset=0,
        variant="raw",
        parsed=_header_parse(
            type_code=2, type_name="AmigaDOS Floppy", name="HeaderDisk", date_text=None, date_is_zero=True
        ),
        block_indices=(3, 5, 7, 9),
        score=900,
        verified_block_count=4,
    )

    def fake_find(**kwargs):
        observed.update(kwargs)
        return detection

    monkeypatch.setattr("vbsdecode.sequence_analysis.find_header_detection_near_bbox_from_source", fake_find)

    result = _find_header_detection_from_source(
        source=object(), frame_nr=2, sync_frame_nr=1, analysis_bbox=(48, 9, 752, 553)
    )

    assert result is detection
    assert observed["frame_nr"] == 2
    assert observed["sync_frame_nr"] == 1
    assert observed["analysis_bbox"] == (48, 9, 752, 553)
    assert observed["accept"] is not None
    assert observed["stop_on"] is not None


def test_find_header_detection_from_source_returns_first_verified_plan(monkeypatch):
    weak_detection = HeaderFrameDetection(
        sync_frame=1,
        header_frame=2,
        anchor_xs=(48, 224, 400, 576),
        y0=11,
        y1=555,
        row_offset=0,
        variant="raw",
        parsed=_header_parse(type_code=2, type_name="AmigaDOS Floppy", name="6", date_text=None, date_is_zero=True),
        block_indices=(3, 5, 7, 9),
        score=616,
        verified_block_count=1,
    )

    monkeypatch.setattr(
        "vbsdecode.sequence_analysis.find_header_detection_near_bbox_from_source", lambda **kwargs: weak_detection
    )

    result = _find_header_detection_from_source(
        source=object(), frame_nr=446, sync_frame_nr=445, analysis_bbox=(48, 11, 752, 555)
    )

    assert result is weak_detection


def test_find_header_detection_passes_strong_stop_callback(monkeypatch):
    observed: dict[str, object] = {}

    def fake_find(**kwargs):
        observed["stop_on"] = kwargs["stop_on"]
        observed["accept"] = kwargs["accept"]
        return None

    monkeypatch.setattr("vbsdecode.sequence_analysis.find_header_detection_near_bbox_from_source", fake_find)

    _find_header_detection_from_source(source=object(), frame_nr=2, sync_frame_nr=1, analysis_bbox=(48, 9, 752, 553))

    assert observed["stop_on"] is not None
    assert observed["accept"] is not None


def test_find_header_detection_returns_primary_verified_result_without_x_scan(monkeypatch):
    primary_detection = HeaderFrameDetection(
        sync_frame=1,
        header_frame=2,
        anchor_xs=(48, 224, 400, 576),
        y0=13,
        y1=557,
        row_offset=0,
        variant="raw",
        parsed=_header_parse(
            type_code=2, type_name="AmigaDOS Floppy", name="HeaderDisk", date_text=None, date_is_zero=True
        ),
        block_indices=(3,),
        score=220,
        verified_block_count=1,
    )
    calls: list[dict[str, object]] = []

    def fake_find(**kwargs):
        calls.append(kwargs)
        return primary_detection

    monkeypatch.setattr("vbsdecode.sequence_analysis.find_header_detection_near_bbox_from_source", fake_find)

    result = _find_header_detection_from_source(
        source=object(), frame_nr=2, sync_frame_nr=1, analysis_bbox=(48, 9, 752, 553)
    )

    assert result is primary_detection
    assert len(calls) == 1
    assert calls[0]["accept"] is not None
    assert calls[0]["stop_on"] is not None
