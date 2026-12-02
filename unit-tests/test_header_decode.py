"""Unit tests for header_decode.py."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import vbsdecode.constants as constants_module
from vbsdecode.block_decode import DecodedBlock, MatchResult
from vbsdecode.constants import BACKUPSYNC_LINE, HEADERSYNC0
from vbsdecode.header_decode import (
    BACKUP_TYPE_NAMES,
    HEADER_ADJACENT_COPY_INDEX,
    HeaderCandidate,
    _detections_for_loaded_header_frame,
    _find_best_sync_marker_alignment,
    _is_strong_header_detection,
    _score_candidate,
    _score_detection_group,
    decode_header_candidates_from_source,
    find_best_header_frame_detection_for_still_from_source,
    header_detection_is_acceptable,
    header_marker_gate_from_source,
    parse_header_payload,
)
from vbsdecode.png_input import _load_frame_from_gray

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_payload(
    type_code: int = 2,
    name: str = "TestBackup",
    date_days: int = 0,
    date_minutes: int = 0,
    date_ticks: int = 0,
) -> bytes:
    """Build a 64-byte header payload by hand."""
    name_bytes = name.encode("latin-1")[:51].ljust(51, b"\x00")
    date_bytes = struct.pack(">III", date_days, date_minutes, date_ticks)
    payload = bytes([type_code]) + name_bytes + date_bytes
    # Should be exactly 64 bytes: 1 + 51 + 12 = 64
    assert len(payload) == 64, f"unexpected payload length {len(payload)}"
    return payload


class _SingleFrameSource:
    def __init__(self, gray: np.ndarray, label: str) -> None:
        self._gray = gray
        self._label = label

    def load_gray(self, n: int) -> np.ndarray:
        return self._gray

    def label(self, n: int) -> str:
        return self._label

    def load_frame(self, n: int, bbox: tuple[int, int, int, int]):
        return _load_frame_from_gray(self._gray, Path(self._label), bbox, include_bitplane=False)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestParseHeaderPayload:
    def test_valid_type2_returns_parse(self):
        p = _make_payload(type_code=2, name="Copy_of_WB13")
        result = parse_header_payload(p)
        assert result is not None
        assert result.type_code == 2
        assert result.type_name == "AmigaDOS Floppy"
        assert result.name == "Copy_of_WB13"

    def test_type5_filesystemfast(self):
        p = _make_payload(type_code=5, name="Backup")
        result = parse_header_payload(p)
        assert result is not None
        assert result.type_name == "FileSystem FAST"

    def test_all_known_type_codes_accepted(self):
        for code, _name_str in BACKUP_TYPE_NAMES.items():
            if code == 0:
                continue  # type 0 is "Unknown" — check separately
            p = _make_payload(type_code=code, name="Test")
            assert parse_header_payload(p) is not None, f"type_code {code} rejected"

    def test_unknown_type_code_returns_none(self):
        p = _make_payload(type_code=99, name="Test")
        assert parse_header_payload(p) is None

    def test_empty_name_returns_none(self):
        p = _make_payload(type_code=2, name="")
        assert parse_header_payload(p) is None

    def test_non_ascii_name_returns_none(self):
        # Build payload manually with a control character (0x01) in name
        name_bytes = bytes([0x01, 0x00]) + b"\x00" * 49
        date_bytes = b"\x00" * 12
        payload = bytes([2]) + name_bytes + date_bytes
        assert parse_header_payload(payload) is None

    def test_wrong_length_returns_none(self):
        assert parse_header_payload(bytes(63)) is None
        assert parse_header_payload(bytes(65)) is None

    def test_date_zero_is_treated_as_missing(self):
        p = _make_payload(type_code=2, name="X", date_days=0, date_minutes=0, date_ticks=0)
        result = parse_header_payload(p)
        assert result is not None
        assert result.date_is_zero is True
        assert result.date_text is None

    def test_date_fields_are_ignored_even_when_present(self):
        p = _make_payload(type_code=1, name="X", date_days=1, date_minutes=60, date_ticks=0)
        result = parse_header_payload(p)
        assert result is not None
        assert result.date_days == 0
        assert result.date_minutes == 0
        assert result.date_ticks == 0
        assert result.date_is_zero is True
        assert result.date_text is None

    def test_floppy_backup_date_is_never_interpreted(self):
        p = _make_payload(type_code=2, name="NDOS", date_days=1, date_minutes=60, date_ticks=50)
        result = parse_header_payload(p)
        assert result is not None
        assert result.date_text is None

    def test_msdos_floppy_backup_date_is_never_interpreted(self):
        p = _make_payload(type_code=3, name="DOS", date_days=1, date_minutes=60, date_ticks=50)
        result = parse_header_payload(p)
        assert result is not None
        assert result.date_text is None

    def test_name_with_dot_and_extension(self):
        p = _make_payload(type_code=2, name="Copy_of_Workbench1.3")
        result = parse_header_payload(p)
        assert result is not None
        assert result.name == "Copy_of_Workbench1.3"

    def test_name_truncated_at_null(self):
        # Name contains null terminator before end
        name_bytes = b"Hello\x00ignored_suffix" + b"\x00" * 31
        date_bytes = b"\x00" * 12
        payload = bytes([2]) + name_bytes + date_bytes
        result = parse_header_payload(payload)
        assert result is not None
        assert result.name == "Hello"


def test_decode_header_candidates_from_source_loads_gray_once(monkeypatch):
    payload = _make_payload(type_code=2, name="HeaderDisk")
    decoded = DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 0),
        checksum=MatchResult(0, 0),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(0, 0),
        data=payload,
        data_distances=(0,) * 64,
    )

    class FakeSource:
        def __init__(self):
            self.load_frame_calls: list[tuple[int, int, int, int]] = []

        def load_gray(self, n: int):
            raise AssertionError("load_gray should not be used")

        def load_frame(self, n: int, bbox):
            self.load_frame_calls.append(bbox)
            return np.zeros((0, 44), dtype=np.uint8)

        def label(self, n: int) -> str:
            return f"frame{n:04d}"

    monkeypatch.setattr(
        "vbsdecode.header_decode._decode_block_at",
        lambda bitplane, block_index, row_offset: decoded if block_index == 3 and row_offset == 0 else None,
    )

    source = FakeSource()
    _, candidates = decode_header_candidates_from_source(
        frame_nr=10,
        sync_frame_nr=9,
        source=source,
        analysis_bbox=(42, 13, 746, 557),
        radius=1,
        row_offsets=(0,),
    )

    assert len(source.load_frame_calls) == 9
    assert candidates


def test_find_best_sync_marker_alignment_limits_scan_to_first_three_slots():
    pattern = np.frombuffer(BACKUPSYNC_LINE, dtype=np.uint8)

    class FakeLoaded:
        def __init__(self):
            self.bbox = (16, 15, 720, 559)
            self.calls: list[tuple[int, int, int]] = []

        def sample_rows(self, start_row: int, row_count: int, row_phase: int = 0):
            block_index = start_row // 17
            self.calls.append((block_index, row_phase, row_count))
            rows = np.full((17, 44), 0xAA, dtype=np.uint8)
            if block_index == 1 and row_phase == 4:
                rows[:] = pattern
            return rows

    loaded = FakeLoaded()
    alignment = _find_best_sync_marker_alignment(loaded, pattern)

    assert alignment is not None
    assert alignment.block_index == 1
    assert alignment.row_offset == 4
    assert all(block_index in (0, 1, 2) for block_index, _, _ in loaded.calls)
    assert len(loaded.calls) <= 36


def test_header_marker_gate_from_source_uses_marker_thresholds(monkeypatch):
    gray = np.zeros((60, 80), dtype=np.uint8)

    class FakeSource:
        def load_gray(self, n: int):
            assert n == 11
            return gray

        def label(self, n: int) -> str:
            return f"frame{n:04d}"

    monkeypatch.setattr(
        "vbsdecode.header_decode._load_frame_from_source_gray",
        lambda *args, **kwargs: type("Loaded", (), {"bbox": (4, 5, 44, 45)})(),
    )
    monkeypatch.setattr("vbsdecode.header_decode._candidate_header_bboxes", lambda *args, **kwargs: ((4, 5, 44, 45),))
    monkeypatch.setattr(
        "vbsdecode.header_decode._detect_header_frame_anchor_xs_by_scan", lambda gray, bbox: (4, 14, 24, 34)
    )
    monkeypatch.setattr("vbsdecode.header_decode._detect_header_frame_anchor_xs", lambda gray, bbox: (4, 14, 24, 34))
    monkeypatch.setattr(
        "vbsdecode.header_decode._find_best_sync_marker_alignment",
        lambda loaded, pattern: type("Marker", (), {"average_matches": 21.0, "peak_matches": 24})(),
    )

    assert header_marker_gate_from_source(FakeSource(), 11, (4, 5, 44, 45)) is True

    monkeypatch.setattr(
        "vbsdecode.header_decode._find_best_sync_marker_alignment",
        lambda loaded, pattern: type("Marker", (), {"average_matches": 19.0, "peak_matches": 24})(),
    )

    assert header_marker_gate_from_source(FakeSource(), 11, (4, 5, 44, 45)) is False


def test_header_marker_gate_from_source_requires_header_tracksync_confirmation(monkeypatch):
    gray = np.zeros((60, 80), dtype=np.uint8)

    class FakeSource:
        def load_gray(self, n: int):
            assert n == 11
            return gray

        def label(self, n: int) -> str:
            return f"frame{n:04d}"

    monkeypatch.setattr(
        "vbsdecode.header_decode._load_frame_from_source_gray",
        lambda *args, **kwargs: type("Loaded", (), {"bbox": (4, 5, 44, 45)})(),
    )
    monkeypatch.setattr("vbsdecode.header_decode._candidate_header_bboxes", lambda *args, **kwargs: ((4, 5, 44, 45),))
    monkeypatch.setattr(
        "vbsdecode.header_decode._detect_header_frame_anchor_xs_by_scan", lambda gray, bbox: (4, 14, 24, 34)
    )
    monkeypatch.setattr(
        "vbsdecode.header_decode._find_best_sync_marker_alignment",
        lambda loaded, pattern: type("Marker", (), {"average_matches": 21.0, "peak_matches": 24})(),
    )
    monkeypatch.setattr("vbsdecode.header_decode._detect_header_frame_anchor_xs", lambda gray, bbox: None)
    monkeypatch.setattr("vbsdecode.header_decode._detections_for_loaded_header_frame", lambda *args, **kwargs: [])

    assert header_marker_gate_from_source(FakeSource(), 11, (4, 5, 44, 45)) is False

    monkeypatch.setattr("vbsdecode.header_decode._detect_header_frame_anchor_xs", lambda gray, bbox: (4, 14, 24, 34))

    assert header_marker_gate_from_source(FakeSource(), 11, (4, 5, 44, 45)) is True


def test_header_marker_gate_from_source_accepts_verified_header_fixture_without_tracksync_confirmation():
    fixture_path = Path(__file__).resolve().parent / "fixtures" / "header" / "vbs1-ntsc-in-pal__noisy-rabbit__501A.png"
    gray = np.array(Image.open(fixture_path).convert("L"), dtype=np.uint8)
    source = _SingleFrameSource(gray, fixture_path.name)
    original_video_system = constants_module.VIDEO_SYSTEM
    try:
        constants_module.set_video_system("ntsc")
        assert header_marker_gate_from_source(source, 0, (48, 15, 752, 457)) is True
    finally:
        constants_module.set_video_system(original_video_system)


def test_header_marker_gate_from_source_skips_marker_sweep_without_anchor_scan(monkeypatch):
    gray = np.zeros((60, 80), dtype=np.uint8)

    class FakeSource:
        def load_gray(self, n: int):
            assert n == 11
            return gray

        def label(self, n: int) -> str:
            return f"frame{n:04d}"

    monkeypatch.setattr("vbsdecode.header_decode._detect_header_frame_anchor_xs_by_scan", lambda gray, bbox: None)
    monkeypatch.setattr(
        "vbsdecode.header_decode._find_best_sync_marker_alignment",
        lambda loaded, pattern: (_ for _ in ()).throw(
            AssertionError("marker sweep should not run without anchor confirmation")
        ),
    )

    assert header_marker_gate_from_source(FakeSource(), 11, (4, 5, 44, 45)) is False


def test_score_candidate_does_not_bonus_normalized_variant():
    payload = _make_payload(type_code=2, name="PD Pack #3")
    parsed = parse_header_payload(payload)
    assert parsed is not None

    decoded = DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0 << 1, 0),
        checksum=MatchResult(0, 0),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(0, 0),
        data=bytes(value << 1 for value in payload),
        data_distances=(0,) * 64,
    )

    assert decoded.needs_bit_shift_fix is True
    assert _score_candidate(decoded, "raw", parsed) == _score_candidate(decoded, "normalized", parsed)


def test_score_detection_group_prefers_verified_block_over_two_unverified_blocks():
    verified_payload = _make_payload(type_code=1, name="VBS")
    verified_parsed = parse_header_payload(verified_payload)
    assert verified_parsed is not None

    verified_decoded = DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 0),
        checksum=MatchResult(sum(verified_payload) & 0xFF, 0),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(0, 0),
        data=verified_payload,
        data_distances=(0,) * 64,
    )
    verified_candidate = HeaderCandidate(
        score=_score_candidate(verified_decoded, "raw", verified_parsed),
        bbox=(0, 0, 10, 10),
        row_offset=0,
        block_index=3,
        variant="raw",
        decoded=verified_decoded,
        payload=verified_payload,
        parsed=verified_parsed,
    )

    weak_payload = _make_payload(type_code=2, name="HeaderDisk")
    weak_parsed = parse_header_payload(weak_payload)
    assert weak_parsed is not None
    weak_decoded = DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 0),
        checksum=MatchResult(0xFF, 1),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(0, 0),
        data=weak_payload,
        data_distances=(0,) * 64,
    )
    weak_candidates = [
        HeaderCandidate(
            score=_score_candidate(weak_decoded, "raw", weak_parsed),
            bbox=(0, 0, 10, 10),
            row_offset=0,
            block_index=block_index,
            variant="raw",
            decoded=weak_decoded,
            payload=weak_payload,
            parsed=weak_parsed,
        )
        for block_index in (3, 5)
    ]

    verified_blocks, verified_verified_count, verified_score = _score_detection_group([verified_candidate])
    weak_blocks, weak_verified_count, weak_score = _score_detection_group(weak_candidates)

    assert verified_blocks == (3,)
    assert weak_blocks == (3, 5)
    assert verified_verified_count == 1
    assert weak_verified_count == 0
    assert verified_score > weak_score


def test_header_detection_accepts_verified_header_with_invalid_name_as_unknown(monkeypatch):
    raw_name = bytes([0x03, 0xE0, 0x03]) + (b"\x00" * 48)
    payload = bytes([2]) + raw_name + (b"\x00" * 12)
    decoded = DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 0),
        checksum=MatchResult(sum(payload) & 0xFF, 0),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(0, 0),
        data=payload,
        data_distances=(0,) * 64,
    )

    class FakeSource:
        def __init__(self):
            self.gray = np.full((576, 720), 255, dtype=np.uint8)

        def load_gray(self, n: int) -> np.ndarray:
            return self.gray

        def label(self, n: int) -> str:
            return "frame0000"

    def fake_decode_block_at(bitplane, block_index: int, row_offset: int):
        if row_offset == 0 and block_index in (3, 5, 7, 9):
            return decoded
        return None

    monkeypatch.setattr("vbsdecode.header_decode._decode_block_at", fake_decode_block_at)

    source = FakeSource()
    detection = find_best_header_frame_detection_for_still_from_source(
        frame_nr=0,
        source=source,
        row_offsets=(0,),
    )

    assert detection is not None
    assert detection.parsed.type_code == 2
    assert detection.parsed.type_name == "AmigaDOS Floppy"
    assert detection.parsed.name == "unknown"
    assert detection.verified_block_count == 4
    assert detection.block_indices == (3, 5, 7, 9)
    assert header_detection_is_acceptable(detection) is True


def _verified_header_block(payload: bytes) -> DecodedBlock:
    return DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 0),
        checksum=MatchResult(sum(payload) & 0xFF, 0),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(0, 0),
        data=payload,
        data_distances=(0,) * 64,
    )


def _detections_with_header_slots(monkeypatch, header_slots: set[int]) -> tuple[list, list[int]]:
    decoded = _verified_header_block(_make_payload(name="fotaq_3"))
    probed: list[int] = []

    def fake_decode_block_at(bitplane, block_index: int, row_offset: int):
        probed.append(block_index)
        return decoded if block_index in header_slots else None

    monkeypatch.setattr("vbsdecode.header_decode._decode_block_at", fake_decode_block_at)
    detections = _detections_for_loaded_header_frame(
        object(),
        bbox=(0, 0, 720, 576),
        row_offset=0,
        anchor_xs=None,
        sync_frame_nr=0,
        header_frame_nr=0,
    )
    return detections, probed


def test_header_detection_counts_vbs1_adjacent_copy_in_slot_four(monkeypatch):
    detections, probed = _detections_with_header_slots(monkeypatch, {3, 4})

    assert probed == [3, 4, 5, 7, 9]
    assert detections[0].block_indices == (3, 4)
    assert detections[0].verified_block_count == 2
    assert _is_strong_header_detection(detections[0]) is True


def test_header_detection_skips_slot_four_without_slot_three_header(monkeypatch):
    # A VBS 2.x+ frame aligned one block too high shows its slot 3 copy in slot 4.
    detections, probed = _detections_with_header_slots(monkeypatch, {4, 6, 8, 10})

    assert HEADER_ADJACENT_COPY_INDEX not in probed
    assert detections == []


def test_find_best_header_frame_detection_for_still_uses_marker_probe_before_active_bbox(monkeypatch):
    import vbsdecode.header_decode as header_decode_module

    class FakeSource:
        def __init__(self):
            self.gray = np.zeros((576, 768), dtype=np.uint8)

        def load_gray(self, n: int) -> np.ndarray:
            return self.gray

        def label(self, n: int) -> str:
            return "frame0000"

    good_detection = header_decode_module.HeaderFrameDetection(
        sync_frame=0,
        header_frame=0,
        anchor_xs=(37, 216, 395, 574),
        y0=15,
        y1=559,
        row_offset=0,
        variant="raw",
        parsed=header_decode_module.HeaderParse(
            type_code=2,
            type_name="AmigaDOS Floppy",
            name="fotaq_3",
            raw_name=b"fotaq_3" + b"\x00" * 44,
            date_days=0,
            date_minutes=0,
            date_ticks=0,
            date_is_zero=True,
            date_text=None,
        ),
        block_indices=(3,),
        score=575,
        verified_block_count=1,
    )
    monkeypatch.setattr(header_decode_module, "_find_active_bbox_from_gray", lambda gray: (0, 0, 768, 576))
    monkeypatch.setattr(
        header_decode_module, "_detect_header_frame_anchor_xs_by_scan", lambda gray, bbox: (37, 216, 395, 574)
    )
    monkeypatch.setattr(
        header_decode_module,
        "find_best_header_frame_detection_from_source",
        lambda **kwargs: good_detection if kwargs["analysis_bbox"] == (0, 0, 768, 576) else None,
    )
    monkeypatch.setattr(
        header_decode_module,
        "find_header_detection_near_bbox_from_source",
        lambda *args, **kwargs: pytest.fail("quick marker probe should accept the still header"),
    )

    result = find_best_header_frame_detection_for_still_from_source(
        frame_nr=0,
        source=FakeSource(),
        row_offsets=(0,),
    )

    assert result is not None
    assert result.parsed.type_code == 2
    assert result.parsed.name == "fotaq_3"
