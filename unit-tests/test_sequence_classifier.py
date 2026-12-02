from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vbsdecode.frame_classifier import FrameKind, SyncProbeResult
from vbsdecode.header_decode import HeaderFrameDetection, HeaderParse
from vbsdecode.png_input import InterlacedVideoFileSource, _gray_to_mask
from vbsdecode.sequence_analysis import DataDecodeAlignment, SequenceAnalysisResult
from vbsdecode.sequence_classifier import (
    DataStartCandidate,
    FrameProbe,
    ObservedGeometry,
    ScanPhase,
    SequenceOutcome,
    SequenceScanConfig,
    SequenceScanDraft,
    SyncKind,
    SyncRun,
    _handle_seek_header_phase,
    _SequenceScanContext,
    _SequenceScanEmitter,
    _SequenceScanRuntimeState,
    _SequenceScanStartOptions,
    align_data_start,
    build_sequence_result,
    derive_observed_geometry_from_sync,
    detect_data_only_start,
    detect_data_start_candidate,
    detect_firstblock_sync_phase,
    detect_header_phase,
    detect_post_header_tracksync_phase,
    probe_frame,
    scan_sequence_start,
    select_frame_numbers,
)


class FakeSource:
    def __init__(self, frames: list[int]):
        self._frames = frames
        self._gray = None
        self.supports_time_range = False
        self.sync_anchor_xs = None

    def frame_numbers(self) -> list[int]:
        return list(self._frames)

    def load_gray(self, frame_nr: int):
        if self._gray is None:
            raise AssertionError("test source gray frame not configured")
        return self._gray

    def label(self, frame_nr: int) -> str:
        return f"frame{frame_nr:04d}"

    def set_sync_anchor_xs(self, anchor_xs) -> None:
        self.sync_anchor_xs = anchor_xs


class FixtureImageSource:
    def __init__(self, path: Path):
        self.path = path
        self.supports_time_range = False
        self.sync_anchor_xs = None
        gray = np.array(Image.open(path).convert("L"), dtype=np.uint8)
        self._gray = np.where(_gray_to_mask(gray), 255, 0).astype(np.uint8)

    def load_gray(self, frame_nr: int) -> np.ndarray:
        return self._gray

    def label(self, frame_nr: int) -> str:
        return self.path.name


def _header_parse(name: str = "Disk", type_code: int = 2, type_name: str = "AmigaDOS Floppy") -> HeaderParse:
    return HeaderParse(
        type_code=type_code,
        type_name=type_name,
        name=name,
        raw_name=name.encode("ascii", errors="ignore"),
        date_days=0,
        date_minutes=0,
        date_ticks=0,
        date_is_zero=True,
        date_text=None,
    )


def _header_detection() -> HeaderFrameDetection:
    return HeaderFrameDetection(
        sync_frame=10,
        header_frame=11,
        anchor_xs=(10, 186, 362, 538),
        y0=7,
        y1=551,
        row_offset=4,
        variant="raw",
        parsed=_header_parse(),
        block_indices=(3, 5, 7, 9),
        score=320,
        verified_block_count=4,
    )


def test_select_frame_numbers_filters_inclusively():
    source = FakeSource([0, 1, 2, 3, 4, 5])

    assert select_frame_numbers(source, 2, 4) == (2, 3, 4)
    assert select_frame_numbers(source, None, 2) == (0, 1, 2)
    assert select_frame_numbers(source, 4, None) == (4, 5)


def test_detect_firstblock_sync_phase_appends_sync_kinds_only():
    first_probe = FrameProbe(
        frame_nr=7,
        frame_label="frame0007",
        kind=FrameKind.FIRSTBLOCKSYNC,
        sync_kind=SyncKind.FIRSTBLOCK,
        content_bbox=None,
    )
    second_probe = FrameProbe(
        frame_nr=8,
        frame_label="frame0008",
        kind=FrameKind.TRACKSYNC,
        sync_kind=SyncKind.TRACK,
        content_bbox=None,
    )
    non_sync_probe = FrameProbe(
        frame_nr=9,
        frame_label="frame0009",
        kind=FrameKind.UNKNOWN,
        sync_kind=None,
        content_bbox=None,
    )

    sync_run = detect_firstblock_sync_phase(first_probe, None)
    sync_run = detect_firstblock_sync_phase(second_probe, sync_run)
    unchanged = detect_firstblock_sync_phase(non_sync_probe, sync_run)

    assert sync_run is not None
    assert sync_run.frames == (7, 8)
    assert sync_run.kinds == (SyncKind.FIRSTBLOCK, SyncKind.TRACK)
    assert unchanged == sync_run


def test_detect_post_header_tracksync_phase_keeps_only_tracksync_frames():
    current = (20,)
    backup_probe = FrameProbe(
        frame_nr=21,
        frame_label="frame0021",
        kind=FrameKind.UNKNOWN,
        sync_kind=SyncKind.BACKUP,
        content_bbox=None,
    )
    track_probe = FrameProbe(
        frame_nr=22,
        frame_label="frame0022",
        kind=FrameKind.TRACKSYNC,
        sync_kind=SyncKind.TRACK,
        content_bbox=None,
    )

    assert detect_post_header_tracksync_phase(backup_probe, current) == (20,)
    assert detect_post_header_tracksync_phase(track_probe, current) == (20, 22)


def test_probe_frame_preserves_tracksync_sync_kind_in_data_phase(monkeypatch):
    source = FakeSource([30])
    source._gray = np.zeros((20, 24), dtype=np.uint8)
    geometry = ObservedGeometry(
        content_bbox=(2, 1, 22, 19),
        analysis_bbox=(2, 1, 22, 19),
        anchor_xs=(4, 8, 12, 16),
    )

    monkeypatch.setattr("vbsdecode.sequence_analysis._fast_header_frame_kind", lambda gray, bbox: FrameKind.TRACKSYNC)

    probe = probe_frame(source, 30, geometry, phase=ScanPhase.SEEK_POST_HEADER_TRACKSYNC)

    assert probe.kind is FrameKind.TRACKSYNC
    assert probe.sync_kind is SyncKind.TRACK


def _blurry_sync_frame(line: bytes, *, pitch: float = 15.25, left: int = 27, widen: int = 2) -> np.ndarray:
    """Whole-frame sync pattern as captured on a blurry VCR: 15.25 px bytes, white stripes widened."""
    bits = np.frombuffer(line, dtype=np.uint8) > 0
    byte_index = np.floor((np.arange(720) - left) / pitch).astype(int)
    inside = (byte_index >= 0) & (byte_index < len(bits))
    row = np.zeros(720, dtype=bool)
    row[inside] = bits[byte_index[inside]]
    widened = row.copy()
    for shift in range(1, widen + 1):
        widened[shift:] |= row[:-shift]
        widened[:-shift] |= row[shift:]
    frame = np.zeros((576, 720), dtype=np.uint8)
    frame[18:562, :] = np.where(widened, 255, 0)
    return frame


@pytest.mark.parametrize(
    ("line_name", "expected_kind", "expected_sync_kind"),
    [("TRACKSYNC_LINE", FrameKind.TRACKSYNC, SyncKind.TRACK), ("ERRORSYNC_LINE", FrameKind.ERRORSYNC, SyncKind.ERROR)],
)
def test_probe_frame_reads_sync_kind_at_full_resolution_in_data_phase(line_name, expected_kind, expected_sync_kind):
    """The bbox misses the trailing black byte, so the grid aliases these patterns to FIRSTBLOCKSYNC."""
    from vbsdecode import constants
    from vbsdecode.sequence_analysis import _fast_header_frame_kind

    source = FakeSource([30])
    source._gray = _blurry_sync_frame(getattr(constants, line_name))
    bbox = (26, 18, 686, 562)
    geometry = ObservedGeometry(content_bbox=bbox, analysis_bbox=bbox, anchor_xs=(27, 194, 362, 529))
    assert _fast_header_frame_kind(source._gray, bbox) is FrameKind.FIRSTBLOCKSYNC

    probe = probe_frame(source, 30, geometry, phase=ScanPhase.SEEK_POST_HEADER_TRACKSYNC)

    assert probe.kind is expected_kind
    assert probe.sync_kind is expected_sync_kind


def test_detect_data_candidates_accept_only_data_frames():
    data_probe = FrameProbe(
        frame_nr=30,
        frame_label="frame0030",
        kind=FrameKind.DATA_4COL,
        sync_kind=None,
        content_bbox=(1, 2, 3, 4),
        present_blocks=12,
        checksum_blocks=9,
    )
    other_probe = FrameProbe(
        frame_nr=31,
        frame_label="frame0031",
        kind=FrameKind.HEADER,
        sync_kind=None,
        content_bbox=(1, 2, 3, 4),
    )

    candidate = detect_data_start_candidate(FakeSource([30]), data_probe, geometry=None, consecutive_non_sync_frames=1)  # type: ignore[arg-type]
    data_only = detect_data_only_start(FakeSource([30]), data_probe)

    assert candidate == DataStartCandidate(
        frame_nr=30, row_offset=None, present_blocks=12, checksum_blocks=9, kind=FrameKind.DATA_4COL
    )
    assert data_only == DataStartCandidate(
        frame_nr=30, row_offset=None, present_blocks=12, checksum_blocks=9, kind=FrameKind.DATA_4COL
    )
    assert (
        detect_data_start_candidate(FakeSource([31]), other_probe, geometry=None, consecutive_non_sync_frames=1) is None
    )  # type: ignore[arg-type]
    assert detect_data_only_start(FakeSource([31]), other_probe) is None


def test_probe_frame_detects_real_fast_headers_without_unknown_bypass():
    fixture_dir = Path(__file__).resolve().parent / "fixtures" / "header"
    geometry = ObservedGeometry(
        content_bbox=(47, 13, 751, 557),
        analysis_bbox=(47, 13, 751, 557),
        anchor_xs=(47, 223, 399, 575),
    )

    for fixture_name in (
        "3.2-files_68020-fast__classes__f0262.png",
        "3.2-files_68020-compr__classes__f0247.png",
    ):
        probe = probe_frame(
            FixtureImageSource(fixture_dir / fixture_name),
            0,
            geometry,
            phase=ScanPhase.SEEK_HEADER,
            use_fast_header_prefilter=True,
        )
        assert probe.kind is FrameKind.HEADER


def test_probe_frame_detects_real_fast_payloads_as_data_3col():
    fixture_dir = Path(__file__).resolve().parent / "fixtures" / "data-frames"
    geometry = ObservedGeometry(
        content_bbox=(49, 13, 753, 557),
        analysis_bbox=(49, 13, 753, 557),
        anchor_xs=(49, 225, 401, 577),
    )

    for fixture_name in ("classes-fast.png", "classes-fast-comp.png"):
        probe = probe_frame(
            FixtureImageSource(fixture_dir / fixture_name),
            0,
            geometry,
            phase=ScanPhase.SEEK_DATA_START,
            use_fast_header_prefilter=True,
        )
        assert probe.kind is FrameKind.DATA_3COL


def test_probe_frame_distinguishes_startech_header_and_data_fixtures():
    fixture_dir = Path(__file__).resolve().parent / "fixtures" / "sequence-classifier"
    geometry = ObservedGeometry(
        content_bbox=(23, 16, 692, 560),
        analysis_bbox=(23, 16, 692, 560),
        anchor_xs=(23, 190, 357, 525),
    )

    expected = {
        "startech-f0140.png": FrameKind.UNKNOWN,
        "startech-f0145.png": FrameKind.HEADER,
        "startech-f0407.png": FrameKind.DATA_3COL,
        "startech-f0425.png": FrameKind.DATA_4COL,
    }
    for fixture_name, expected_kind in expected.items():
        probe = probe_frame(
            FixtureImageSource(fixture_dir / fixture_name),
            0,
            geometry,
            phase=ScanPhase.SEEK_HEADER,
            use_fast_header_prefilter=True,
        )
        assert probe.kind is expected_kind


def test_probe_frame_does_not_promote_firstblocksync_to_header_via_marker_gate(monkeypatch):
    source = FakeSource([11])
    source._gray = np.zeros((20, 24), dtype=np.uint8)
    geometry = ObservedGeometry(
        content_bbox=(2, 1, 22, 19),
        analysis_bbox=(2, 1, 22, 19),
        anchor_xs=(4, 8, 12, 16),
    )

    monkeypatch.setattr(
        "vbsdecode.sequence_analysis._fast_header_frame_kind", lambda gray, bbox: FrameKind.FIRSTBLOCKSYNC
    )
    monkeypatch.setattr("vbsdecode.sequence_classifier.header_marker_gate_from_source", lambda *args, **kwargs: True)

    probe = probe_frame(
        source,
        11,
        geometry,
        phase=ScanPhase.SEEK_HEADER,
        use_fast_header_prefilter=False,
    )

    assert probe.kind is FrameKind.FIRSTBLOCKSYNC


def test_probe_frame_keeps_fast_header_result_without_marker_gate(monkeypatch):
    source = FakeSource([11])
    source._gray = np.zeros((20, 24), dtype=np.uint8)
    geometry = ObservedGeometry(
        content_bbox=(2, 1, 22, 19),
        analysis_bbox=(2, 1, 22, 19),
        anchor_xs=(4, 8, 12, 16),
    )

    monkeypatch.setattr("vbsdecode.sequence_analysis._fast_header_frame_kind", lambda gray, bbox: FrameKind.HEADER)
    monkeypatch.setattr("vbsdecode.sequence_classifier.header_marker_gate_from_source", lambda *args, **kwargs: False)

    probe = probe_frame(
        source,
        11,
        geometry,
        phase=ScanPhase.SEEK_HEADER,
        use_fast_header_prefilter=False,
    )

    assert probe.kind is FrameKind.HEADER


def test_detect_header_phase_returns_predecoded_header():
    header = _header_detection()
    probe = FrameProbe(
        frame_nr=11,
        frame_label="frame0011",
        kind=FrameKind.HEADER,
        sync_kind=None,
        content_bbox=(1, 2, 3, 4),
        header=header,
    )

    assert detect_header_phase(FakeSource([11]), probe, None, None) is header


def test_detect_header_phase_calls_existing_header_decoder(monkeypatch):
    source = FakeSource([10, 11])
    source._gray = __import__("numpy").zeros((20, 24), dtype=__import__("numpy").uint8)
    header = _header_detection()
    probe = FrameProbe(
        frame_nr=11,
        frame_label="frame0011",
        kind=FrameKind.HEADER,
        sync_kind=None,
        content_bbox=(1, 2, 3, 4),
    )
    geometry = ObservedGeometry(
        content_bbox=(2, 1, 22, 19),
        analysis_bbox=(2, 1, 22, 19),
        anchor_xs=(4, 8, 12, 16),
    )
    sync_run = SyncRun(frames=(10,), kinds=(SyncKind.TRACK,), geometry=geometry)

    monkeypatch.setattr("vbsdecode.sequence_classifier.header_marker_gate_from_source", lambda *args, **kwargs: True)
    monkeypatch.setattr(
        "vbsdecode.sequence_analysis._find_header_detection_from_source",
        lambda source, frame_nr, sync_frame_nr, analysis_bbox: header,
    )

    assert detect_header_phase(source, probe, sync_run, geometry) is header


def test_detect_header_phase_rejects_unknown_candidate_after_sync(monkeypatch):
    source = FakeSource([10, 11])
    source._gray = __import__("numpy").zeros((20, 24), dtype=__import__("numpy").uint8)
    probe = FrameProbe(
        frame_nr=11,
        frame_label="frame0011",
        kind=FrameKind.UNKNOWN,
        sync_kind=None,
        content_bbox=(1, 2, 3, 4),
    )
    geometry = ObservedGeometry(
        content_bbox=(2, 1, 22, 19),
        analysis_bbox=(2, 1, 22, 19),
        anchor_xs=(4, 8, 12, 16),
    )
    sync_run = SyncRun(frames=(10,), kinds=(SyncKind.TRACK,), geometry=geometry)

    monkeypatch.setattr("vbsdecode.sequence_classifier.header_marker_gate_from_source", lambda *args, **kwargs: True)
    monkeypatch.setattr(
        "vbsdecode.sequence_analysis._find_header_detection_from_source",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("UNKNOWN must not reach full header decode")),
    )

    assert detect_header_phase(source, probe, sync_run, geometry) is None


def test_detect_header_phase_skips_decoder_when_marker_gate_fails(monkeypatch):
    source = FakeSource([10, 11])
    probe = FrameProbe(
        frame_nr=11,
        frame_label="frame0011",
        kind=FrameKind.HEADER,
        sync_kind=None,
        content_bbox=(1, 2, 3, 4),
    )
    geometry = ObservedGeometry(
        content_bbox=(2, 1, 22, 19),
        analysis_bbox=(2, 1, 22, 19),
        anchor_xs=(4, 8, 12, 16),
    )
    sync_run = SyncRun(frames=(10,), kinds=(SyncKind.TRACK,), geometry=geometry)
    source._gray = __import__("numpy").zeros((20, 24), dtype=__import__("numpy").uint8)

    monkeypatch.setattr("vbsdecode.sequence_classifier.header_marker_gate_from_source", lambda *args, **kwargs: False)
    monkeypatch.setattr(
        "vbsdecode.sequence_analysis._find_header_detection_from_source",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("full header decode should be skipped when the cheap marker gate fails")
        ),
    )

    assert detect_header_phase(source, probe, sync_run, geometry) is None


def test_build_sequence_result_uses_existing_header():
    header = _header_detection()
    draft = SequenceScanDraft(
        video_dir=Path("video"),
        outcome=SequenceOutcome.FULL_SEQUENCE,
        sync_run=SyncRun(frames=(10,), kinds=(SyncKind.TRACK,), geometry=None),
        header=header,
        data_sync_frames=(12, 13),
        first_data_frame=14,
        data_decode=None,
        interrupted_frame=None,
    )

    result = build_sequence_result(draft)

    assert result.header is header
    assert result.sync_frames == (10,)
    assert result.first_data_frame == 14
    assert result.anchor_xs == header.anchor_xs


@pytest.mark.parametrize("gate_geometry_matches", (True, False))
def test_detect_header_phase_reuses_header_gate_result_from_probe(monkeypatch, gate_geometry_matches):
    source = FakeSource([30])
    source._gray = np.zeros((8, 8), dtype=np.uint8)
    geometry = ObservedGeometry(content_bbox=(2, 1, 22, 19), analysis_bbox=(2, 1, 22, 19), anchor_xs=(4, 8, 12, 16))
    gate_geometry = (geometry.analysis_bbox, geometry.anchor_xs) if gate_geometry_matches else ((0, 0, 9, 9), None)
    probe = FrameProbe(
        frame_nr=30,
        frame_label="frame0030",
        kind=FrameKind.HEADER,
        sync_kind=None,
        content_bbox=geometry.content_bbox,
        analysis_bbox=geometry.analysis_bbox,
        header_gate_geometry=gate_geometry,
    )
    gate_calls = []
    monkeypatch.setattr(
        "vbsdecode.sequence_classifier.header_marker_gate_from_source",
        lambda *args, **kwargs: gate_calls.append(args[1]) or True,
    )
    detection = object()
    monkeypatch.setattr("vbsdecode.sequence_analysis._find_header_detection_from_source", lambda **kwargs: detection)

    assert detect_header_phase(source, probe, None, geometry) is detection
    assert gate_calls == ([] if gate_geometry_matches else [30])


def test_align_data_start_uses_fast_filesystem_helper(monkeypatch):
    source = FakeSource([20])
    header = HeaderFrameDetection(
        sync_frame=10,
        header_frame=11,
        anchor_xs=(10, 186, 362, 538),
        y0=7,
        y1=551,
        row_offset=4,
        variant="raw",
        parsed=_header_parse(name="FAST", type_code=5, type_name="FileSystem FAST"),
        block_indices=(3, 5, 7, 9),
        score=320,
        verified_block_count=4,
    )
    geometry = ObservedGeometry(
        content_bbox=(2, 1, 22, 19),
        analysis_bbox=(2, 1, 22, 19),
        anchor_xs=(4, 8, 12, 16),
    )
    candidate = DataStartCandidate(frame_nr=20, row_offset=None, present_blocks=11, checksum_blocks=9)
    expected_alignment = DataDecodeAlignment(
        start_frame=20,
        anchor_xs=(4, 8, 12, 16),
        y0=1,
        y1=19,
        row_offset=4,
        frames=0,
        present_blocks=(),
        missing_blocks=(),
        checksum_blocks=0,
    )

    monkeypatch.setattr("vbsdecode.sequence_analysis._is_fast_filesystem_header", lambda detection: True)
    monkeypatch.setattr(
        "vbsdecode.sequence_analysis._fast_filesystem_data_decode",
        lambda **kwargs: expected_alignment,
    )

    first_frame, alignment = align_data_start(source, candidate, header, geometry, max_frame_number=100)

    assert first_frame == 20
    assert alignment is expected_alignment


def test_align_data_start_uses_floppy_refinement_when_header_row_offset_exists(monkeypatch):
    source = FakeSource([30])
    header = _header_detection()
    geometry = ObservedGeometry(
        content_bbox=(2, 1, 22, 19),
        analysis_bbox=(2, 1, 22, 19),
        anchor_xs=(4, 8, 12, 16),
    )
    candidate = DataStartCandidate(frame_nr=30, row_offset=None, present_blocks=11, checksum_blocks=9)
    expected_alignment = DataDecodeAlignment(
        start_frame=31,
        anchor_xs=header.anchor_xs,
        y0=header.y0,
        y1=header.y1,
        row_offset=header.row_offset,
        frames=18,
        present_blocks=tuple(range(94)),
        missing_blocks=(),
        checksum_blocks=94,
    )

    monkeypatch.setattr("vbsdecode.sequence_analysis._is_fast_filesystem_header", lambda detection: False)
    monkeypatch.setattr(
        "vbsdecode.sequence_analysis._refine_floppy_first_data_frame",
        lambda **kwargs: (31, expected_alignment),
    )

    first_frame, alignment = align_data_start(source, candidate, header, geometry, max_frame_number=100)

    assert first_frame == 31
    assert alignment is expected_alignment


def test_align_data_start_skips_floppy_refinement_for_strong_interlaced_candidate(monkeypatch):
    source = FakeSource([30])
    source.scan_mode = "i"
    header = _header_detection()
    geometry = ObservedGeometry(
        content_bbox=(2, 1, 22, 19),
        analysis_bbox=(2, 1, 22, 19),
        anchor_xs=None,
    )
    candidate = DataStartCandidate(
        frame_nr=30,
        row_offset=header.row_offset,
        present_blocks=11,
        checksum_blocks=9,
        kind=FrameKind.DATA_4COL,
    )
    expected_alignment = DataDecodeAlignment(
        start_frame=30,
        anchor_xs=(4, 8, 12, 16),
        y0=1,
        y1=19,
        row_offset=header.row_offset,
        frames=18,
        present_blocks=tuple(range(94)),
        missing_blocks=(),
        checksum_blocks=94,
    )

    monkeypatch.setattr("vbsdecode.sequence_analysis._is_fast_filesystem_header", lambda detection: False)
    monkeypatch.setattr(
        "vbsdecode.sequence_analysis._refine_floppy_first_data_frame",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("floppy refinement should be skipped")),
    )
    recorded_kwargs = {}

    def fake_find_data_decode_alignment(**kwargs):
        recorded_kwargs.update(kwargs)
        return expected_alignment

    monkeypatch.setattr("vbsdecode.sequence_analysis.find_data_decode_alignment", fake_find_data_decode_alignment)

    first_frame, alignment = align_data_start(source, candidate, header, geometry, max_frame_number=100)

    assert first_frame == 30
    assert alignment is expected_alignment
    assert recorded_kwargs["row_offsets"] == (header.row_offset,)
    assert recorded_kwargs["preferred_row_offset"] == header.row_offset
    assert source.sync_anchor_xs == header.anchor_xs


def test_align_data_start_skips_floppy_refinement_for_standard_filesystem_header(monkeypatch):
    source = FakeSource([30])
    header = replace(
        _header_detection(),
        parsed=_header_parse(name="Files", type_code=1, type_name="FileSystem Standard"),
    )
    geometry = ObservedGeometry(
        content_bbox=(2, 1, 22, 19),
        analysis_bbox=(2, 1, 22, 19),
        anchor_xs=(4, 8, 12, 16),
    )
    candidate = DataStartCandidate(frame_nr=30, row_offset=None, present_blocks=11, checksum_blocks=9)
    expected_alignment = DataDecodeAlignment(
        start_frame=30,
        anchor_xs=(4, 8, 12, 16),
        y0=1,
        y1=19,
        row_offset=header.row_offset,
        frames=18,
        present_blocks=tuple(range(94)),
        missing_blocks=(),
        checksum_blocks=94,
    )
    monkeypatch.setattr(
        "vbsdecode.sequence_analysis._refine_floppy_first_data_frame",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("floppy refinement should be skipped")),
    )
    recorded_kwargs = {}

    def fake_find_data_decode_alignment(**kwargs):
        recorded_kwargs.update(kwargs)
        return expected_alignment

    monkeypatch.setattr("vbsdecode.sequence_analysis.find_data_decode_alignment", fake_find_data_decode_alignment)

    first_frame, alignment = align_data_start(source, candidate, header, geometry, max_frame_number=100)

    assert first_frame == 30
    assert alignment is expected_alignment
    assert recorded_kwargs["start_frame"] == 30
    assert (recorded_kwargs["max_top_shift"], recorded_kwargs["max_x_shift"]) == (2, 16)
    assert recorded_kwargs["row_offsets"] == (header.row_offset,)


def test_align_data_start_uses_bounded_alignment_for_data_only(monkeypatch):
    source = FakeSource([40])
    geometry = ObservedGeometry(
        content_bbox=(2, 1, 22, 19),
        analysis_bbox=(2, 1, 22, 19),
        anchor_xs=(4, 8, 12, 16),
    )
    candidate = DataStartCandidate(frame_nr=40, row_offset=3, present_blocks=11, checksum_blocks=9)
    expected_alignment = DataDecodeAlignment(
        start_frame=40,
        anchor_xs=(4, 8, 12, 16),
        y0=1,
        y1=19,
        row_offset=3,
        frames=18,
        present_blocks=tuple(range(94)),
        missing_blocks=(),
        checksum_blocks=94,
    )
    recorded_kwargs: dict[str, object] = {}
    events: list[tuple[int, str]] = []

    def fake_retune_data_only_first_data_frame(**kwargs):
        recorded_kwargs.update(kwargs)
        kwargs["emit_event"](40, "Tuning data-only start...")
        return 40, expected_alignment

    monkeypatch.setattr(
        "vbsdecode.sequence_analysis._retune_data_only_first_data_frame", fake_retune_data_only_first_data_frame
    )

    first_frame, alignment = align_data_start(
        source,
        candidate,
        None,
        geometry,
        max_frame_number=100,
        emit_event=lambda frame_nr, message: events.append((frame_nr, message)),
    )

    assert first_frame == 40
    assert alignment is expected_alignment
    assert recorded_kwargs["first_data_frame"] == 40
    assert recorded_kwargs["analysis_bbox"] == geometry.analysis_bbox
    assert recorded_kwargs["preferred_row_offset"] == candidate.row_offset
    assert events == [(40, "Tuning data-only start...")]


def test_build_sequence_result_creates_data_only_header_from_alignment():
    alignment = DataDecodeAlignment(
        start_frame=40,
        anchor_xs=(42, 218, 394, 570),
        y0=13,
        y1=557,
        row_offset=0,
        frames=18,
        present_blocks=tuple(range(94)),
        missing_blocks=(),
        checksum_blocks=94,
    )
    draft = SequenceScanDraft(
        video_dir=Path("video-data-only"),
        outcome=SequenceOutcome.DATA_ONLY,
        sync_run=None,
        header=None,
        data_sync_frames=(),
        first_data_frame=40,
        data_decode=alignment,
        interrupted_frame=None,
    )

    result = build_sequence_result(draft)

    assert result.header.variant == "data-only"
    assert result.header.parsed.type_code == 0
    assert result.header.parsed.name == "unknown"
    assert result.first_data_frame == 40
    assert result.data_decode is alignment


def test_probe_frame_uses_fast_sync_probe_before_grid(monkeypatch):
    source = FakeSource([5])
    gray = __import__("numpy").zeros((12, 16), dtype=__import__("numpy").uint8)
    gray[2:10, 3:13] = 255
    source._gray = gray

    monkeypatch.setattr(
        "vbsdecode.sequence_classifier.probe_sync_full_frame",
        lambda binary: SyncProbeResult(kind="firstblock", row_repeat_ratio=0.95, white_ratio=0.5, transition_count=12),
    )
    monkeypatch.setattr(
        "vbsdecode.sequence_classifier.detect_fast_sync_from_array",
        lambda gray: type("Sync", (), {"kind": "firstblock", "bbox": (3, 2, 13, 10)})(),
    )

    probe = probe_frame(source, 5, None)

    assert probe.kind is FrameKind.FIRSTBLOCKSYNC
    assert probe.sync_kind is SyncKind.FIRSTBLOCK
    assert probe.content_bbox == (3, 2, 13, 10)


def test_probe_frame_uses_grid_classifier_when_geometry_exists(monkeypatch):
    source = FakeSource([6])
    gray = __import__("numpy").zeros((20, 24), dtype=__import__("numpy").uint8)
    gray[1:19, 2:22] = 255
    source._gray = gray
    geometry = ObservedGeometry(
        content_bbox=(2, 1, 22, 19),
        analysis_bbox=(2, 1, 22, 19),
        anchor_xs=(4, 8, 12, 16),
    )

    monkeypatch.setattr("vbsdecode.sequence_classifier.probe_sync_full_frame", lambda binary: None)
    monkeypatch.setattr("vbsdecode.sequence_classifier.detect_fast_sync_from_array", lambda gray: None)
    monkeypatch.setattr(
        "vbsdecode.sequence_analysis._classify_frame_type",
        lambda source, frame_nr, gray, analysis_bbox: type(
            "FrameClass",
            (),
            {"kind": "header", "row_offset": 3, "present_blocks": 0, "checksum_blocks": 0},
        )(),
    )

    probe = probe_frame(source, 6, geometry)

    assert probe.kind is FrameKind.HEADER
    assert probe.sync_kind is None
    assert probe.analysis_bbox == geometry.analysis_bbox
    assert probe.row_offset == 3


def test_probe_frame_uses_header_marker_path_in_seek_header(monkeypatch):
    source = FakeSource([7])
    gray = __import__("numpy").zeros((20, 24), dtype=__import__("numpy").uint8)
    gray[1:19, 2:22] = 255
    source._gray = gray
    geometry = ObservedGeometry(
        content_bbox=(2, 1, 22, 19),
        analysis_bbox=(2, 1, 22, 19),
        anchor_xs=(4, 8, 12, 16),
    )

    monkeypatch.setattr("vbsdecode.sequence_classifier.probe_sync_full_frame", lambda binary: None)
    monkeypatch.setattr(
        "vbsdecode.sequence_analysis._fast_header_frame_kind", lambda gray, analysis_bbox: FrameKind.HEADER
    )
    monkeypatch.setattr(
        "vbsdecode.sequence_analysis._classify_frame_type",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("full classification should be skipped when fast header prefilter is enabled")
        ),
    )

    probe = probe_frame(source, 7, geometry, phase=ScanPhase.SEEK_HEADER, use_fast_header_prefilter=True)

    assert probe.kind is FrameKind.HEADER
    assert probe.row_offset is None


def test_probe_frame_uses_full_classification_when_marker_path_is_unknown(monkeypatch):
    source = FakeSource([8])
    gray = __import__("numpy").zeros((20, 24), dtype=__import__("numpy").uint8)
    gray[1:19, 2:22] = 255
    source._gray = gray
    geometry = ObservedGeometry(
        content_bbox=(2, 1, 22, 19),
        analysis_bbox=(2, 1, 22, 19),
        anchor_xs=(4, 8, 12, 16),
    )

    monkeypatch.setattr("vbsdecode.sequence_classifier.probe_sync_full_frame", lambda binary: None)
    monkeypatch.setattr(
        "vbsdecode.sequence_analysis._fast_header_frame_kind",
        lambda gray, analysis_bbox: FrameKind.UNKNOWN,
    )
    monkeypatch.setattr(
        "vbsdecode.sequence_classifier.header_marker_gate_from_source",
        lambda *args, **kwargs: False,
    )
    monkeypatch.setattr(
        "vbsdecode.sequence_analysis._classify_frame_type",
        lambda source, frame_nr, gray, analysis_bbox: type(
            "FrameClass",
            (),
            {"kind": "data", "row_offset": 2, "present_blocks": 7, "checksum_blocks": 5},
        )(),
    )

    probe = probe_frame(source, 8, geometry, phase=ScanPhase.SEEK_HEADER, use_fast_header_prefilter=False)

    assert probe.kind is FrameKind.DATA_4COL
    assert probe.row_offset == 2
    assert probe.present_blocks == 7
    assert probe.checksum_blocks == 5


def test_derive_observed_geometry_from_sync_uses_detected_sync_bbox(monkeypatch):
    source = FakeSource([10])
    gray = __import__("numpy").zeros((40, 60), dtype=__import__("numpy").uint8)
    gray[5:35, 7:55] = 255
    source._gray = gray
    sync_run = SyncRun(frames=(9, 10), kinds=(SyncKind.TRACK, SyncKind.TRACK), geometry=None)

    monkeypatch.setattr(
        "vbsdecode.sequence_classifier.detect_fast_sync_from_array",
        lambda gray: type("SyncDetection", (), {"bbox": (7, 5, 55, 35)})(),
    )
    monkeypatch.setattr(
        "vbsdecode.sequence_classifier.derive_analysis_bbox_from_array",
        lambda gray, sync_bbox=None: (8, 6, 56, 34),
    )
    monkeypatch.setattr(
        "vbsdecode.sequence_analysis.resolve_sync_anchor_xs_from_source",
        lambda source, frame_numbers, analysis_bbox: (10, 20, 30, 40),
    )

    geometry = derive_observed_geometry_from_sync(source, sync_run)

    assert geometry.content_bbox == (7, 5, 55, 35)
    assert geometry.analysis_bbox == (8, 6, 56, 34)
    assert geometry.anchor_xs == (10, 20, 30, 40)
    assert source.sync_anchor_xs == (10, 20, 30, 40)


def test_derive_observed_geometry_from_sync_prefers_cached_sync_frame(monkeypatch):
    source = FakeSource([10])
    gray = np.zeros((40, 60), dtype=np.uint8)
    gray[5:35, 7:55] = 255
    source._gray = np.zeros_like(gray)
    source._sequence_sync_gray = (10, gray, (7, 5, 55, 35), (7, 5, 55, 35))
    sync_run = SyncRun(frames=(9, 10), kinds=(SyncKind.TRACK, SyncKind.TRACK), geometry=None)

    monkeypatch.setattr(
        "vbsdecode.sequence_classifier.detect_fast_sync_from_array",
        lambda gray: None,
    )
    monkeypatch.setattr(
        "vbsdecode.sequence_classifier.derive_analysis_bbox_from_array",
        lambda gray, sync_bbox=None: (8, 6, 56, 34),
    )
    monkeypatch.setattr(
        "vbsdecode.sequence_analysis.resolve_sync_anchor_xs_from_source",
        lambda source, frame_numbers, analysis_bbox: (10, 20, 30, 40),
    )

    geometry = derive_observed_geometry_from_sync(source, sync_run)

    assert geometry.content_bbox == (7, 5, 55, 35)
    assert geometry.analysis_bbox == (8, 6, 56, 34)
    assert geometry.anchor_xs == (10, 20, 30, 40)


def test_derive_observed_geometry_from_cached_sync_refines_missing_bbox(monkeypatch):
    source = FakeSource([10])
    gray = np.zeros((40, 60), dtype=np.uint8)
    gray[5:35, 7:55] = 255
    source._gray = np.zeros_like(gray)
    source._sequence_sync_gray = (10, gray, None, (7, 5, 55, 35))
    sync_run = SyncRun(frames=(9, 10), kinds=(SyncKind.TRACK, SyncKind.TRACK), geometry=None)

    monkeypatch.setattr(
        "vbsdecode.sequence_classifier.detect_fast_sync_from_array",
        lambda gray: type("SyncDetection", (), {"bbox": (7, 5, 55, 35)})(),
    )
    monkeypatch.setattr(
        "vbsdecode.sequence_classifier.derive_analysis_bbox_from_array",
        lambda gray, sync_bbox=None: (8, 6, 56, 34),
    )
    monkeypatch.setattr(
        "vbsdecode.sequence_analysis.resolve_sync_anchor_xs_from_source",
        lambda source, frame_numbers, analysis_bbox: (10, 20, 30, 40),
    )

    geometry = derive_observed_geometry_from_sync(source, sync_run)

    assert geometry.content_bbox == (7, 5, 55, 35)
    assert geometry.analysis_bbox == (8, 6, 56, 34)
    assert geometry.anchor_xs == (10, 20, 30, 40)


def test_scan_sequence_start_returns_data_only_result(monkeypatch, tmp_path):
    source = FakeSource([0, 1, 2])
    source.video_dir = tmp_path / "video-data-only"
    source._gray = __import__("numpy").zeros((574, 768), dtype=__import__("numpy").uint8)

    probes = {
        0: FrameProbe(frame_nr=0, frame_label="frame0000", kind=FrameKind.EMPTY, sync_kind=None, content_bbox=None),
        1: FrameProbe(
            frame_nr=1,
            frame_label="frame0001",
            kind=FrameKind.DATA_4COL,
            sync_kind=None,
            content_bbox=(1, 2, 20, 30),
            present_blocks=10,
            checksum_blocks=8,
        ),
    }
    alignment = DataDecodeAlignment(
        start_frame=1,
        anchor_xs=(42, 218, 394, 570),
        y0=13,
        y1=557,
        row_offset=0,
        frames=18,
        present_blocks=tuple(range(94)),
        missing_blocks=(),
        checksum_blocks=94,
    )

    monkeypatch.setattr(
        "vbsdecode.sequence_classifier.probe_frame", lambda source, frame_nr, geometry: probes[frame_nr]
    )
    monkeypatch.setattr(
        "vbsdecode.sequence_classifier.align_data_start",
        lambda source, candidate, header, geometry, max_frame_number: (candidate.frame_nr, alignment),
    )

    result = scan_sequence_start(source)

    assert result.header.variant == "data-only"
    assert result.first_data_frame == 1
    assert result.data_decode is alignment


def test_scan_sequence_start_accepts_weak_data_only_candidate_when_alignment_succeeds(monkeypatch, tmp_path):
    source = FakeSource(list(range(21)))
    source.video_dir = tmp_path / "video-data-only-weak-probe"
    source._gray = __import__("numpy").zeros((574, 768), dtype=__import__("numpy").uint8)

    alignment = DataDecodeAlignment(
        start_frame=0,
        anchor_xs=(42, 218, 394, 570),
        y0=13,
        y1=557,
        row_offset=0,
        frames=18,
        present_blocks=tuple(range(20)),
        missing_blocks=tuple(range(20, 94)),
        checksum_blocks=8,
    )

    def fake_probe_frame(source, frame_nr, geometry, phase=None, use_fast_header_prefilter=False):
        del source, use_fast_header_prefilter
        if geometry is None:
            return FrameProbe(
                frame_nr=frame_nr,
                frame_label=f"frame{frame_nr:04d}",
                kind=FrameKind.UNKNOWN,
                sync_kind=None,
                content_bbox=(1, 2, 20, 30),
            )
        if phase is ScanPhase.SEEK_HEADER:
            return FrameProbe(
                frame_nr=frame_nr,
                frame_label=f"frame{frame_nr:04d}",
                kind=FrameKind.UNKNOWN,
                sync_kind=None,
                content_bbox=(1, 2, 20, 30),
            )
        if phase is ScanPhase.SEEK_DATA_ONLY_START:
            return FrameProbe(
                frame_nr=frame_nr,
                frame_label=f"frame{frame_nr:04d}",
                kind=FrameKind.DATA_3COL,
                sync_kind=None,
                content_bbox=(1, 2, 20, 30),
            )
        raise AssertionError(f"unexpected probe phase {phase!r}")

    monkeypatch.setattr("vbsdecode.sequence_classifier.probe_frame", fake_probe_frame)
    monkeypatch.setattr(
        "vbsdecode.sequence_analysis._classify_frame_type",
        lambda source, frame_nr, gray, analysis_bbox: type(
            "FrameClass",
            (),
            {"kind": "other", "row_offset": 0, "present_blocks": 0, "checksum_blocks": 0},
        )(),
    )
    monkeypatch.setattr(
        "vbsdecode.sequence_classifier.align_data_start",
        lambda source, candidate, header, geometry, max_frame_number, min_frame_number=0, emit_event=None: (
            candidate.frame_nr,
            alignment,
        ),
    )

    result = scan_sequence_start(source)

    assert result.header.variant == "data-only"
    assert result.first_data_frame == 0
    assert result.data_decode is alignment


def test_scan_sequence_start_disables_weak_data_only_candidate_when_option_off(monkeypatch, tmp_path):
    source = FakeSource(list(range(21)))
    source.video_dir = tmp_path / "video-data-only-weak-probe-disabled"
    source._gray = __import__("numpy").zeros((574, 768), dtype=__import__("numpy").uint8)

    def fake_probe_frame(source, frame_nr, geometry, phase=None, use_fast_header_prefilter=False):
        del source, use_fast_header_prefilter
        if geometry is None:
            return FrameProbe(
                frame_nr=frame_nr,
                frame_label=f"frame{frame_nr:04d}",
                kind=FrameKind.UNKNOWN,
                sync_kind=None,
                content_bbox=(1, 2, 20, 30),
            )
        if phase is ScanPhase.SEEK_HEADER:
            return FrameProbe(
                frame_nr=frame_nr,
                frame_label=f"frame{frame_nr:04d}",
                kind=FrameKind.UNKNOWN,
                sync_kind=None,
                content_bbox=(1, 2, 20, 30),
            )
        if phase is ScanPhase.SEEK_DATA_ONLY_START:
            return FrameProbe(
                frame_nr=frame_nr,
                frame_label=f"frame{frame_nr:04d}",
                kind=FrameKind.DATA_3COL,
                sync_kind=None,
                content_bbox=(1, 2, 20, 30),
            )
        raise AssertionError(f"unexpected probe phase {phase!r}")

    monkeypatch.setattr("vbsdecode.sequence_classifier.probe_frame", fake_probe_frame)
    monkeypatch.setattr(
        "vbsdecode.sequence_analysis._classify_frame_type",
        lambda source, frame_nr, gray, analysis_bbox: type(
            "FrameClass",
            (),
            {"kind": "other", "row_offset": 0, "present_blocks": 0, "checksum_blocks": 0},
        )(),
    )

    with pytest.raises(ValueError, match="could not classify sequence start"):
        scan_sequence_start(
            source,
            options=_SequenceScanStartOptions(
                allow_weak_data_only_without_sync=False,
            ),
        )


def test_scan_sequence_start_can_require_sync_before_start(monkeypatch, tmp_path):
    source = FakeSource(list(range(12)))
    source.video_dir = tmp_path / "video-require-sync-before-start"
    source._gray = np.zeros((574, 768), dtype=np.uint8)
    probed_phases: list[ScanPhase | None] = []

    def fake_probe_frame(source, frame_nr, geometry, phase=None, use_fast_header_prefilter=False):
        del source, use_fast_header_prefilter
        assert geometry is None
        probed_phases.append(phase)
        return FrameProbe(
            frame_nr=frame_nr,
            frame_label=f"frame{frame_nr:04d}",
            kind=FrameKind.UNKNOWN,
            sync_kind=None,
            content_bbox=(1, 2, 20, 30),
        )

    monkeypatch.setattr("vbsdecode.sequence_classifier.probe_frame", fake_probe_frame)

    with pytest.raises(ValueError, match="could not classify sequence start"):
        scan_sequence_start(source, options=_SequenceScanStartOptions(allow_start_without_sync=False))

    assert probed_phases == [ScanPhase.SEEK_FIRSTBLOCK_OR_TRACK_SYNC] * 12


def test_seek_header_keeps_geometry_for_unconfirmed_sync_probe(monkeypatch, tmp_path):
    source = FakeSource([10])
    source.video_dir = tmp_path / "video-unconfirmed-sync"
    source._gray = np.zeros((20, 24), dtype=np.uint8)
    source.supports_time_range = True
    geometry = ObservedGeometry(
        content_bbox=(2, 1, 22, 19),
        analysis_bbox=(2, 1, 22, 19),
        anchor_xs=(4, 8, 12, 16),
    )
    sync_run = SyncRun(frames=(8,), kinds=(SyncKind.TRACK,), geometry=geometry)
    context = _SequenceScanContext(
        source=source,
        selected=(10,),
        config=SequenceScanConfig(),
        analysis_bbox_override=None,
        use_fast_header_prefilter=False,
        allow_start_without_sync=True,
        allow_weak_data_only_without_sync=True,
        emitter=_SequenceScanEmitter(None),
    )
    state = _SequenceScanRuntimeState(
        sync_run=sync_run,
        geometry=geometry,
        phase=ScanPhase.SEEK_HEADER,
    )
    probe = FrameProbe(
        frame_nr=10,
        frame_label="frame0010",
        kind=FrameKind.TRACKSYNC,
        sync_kind=SyncKind.TRACK,
        content_bbox=(2, 1, 22, 19),
        analysis_bbox=geometry.analysis_bbox,
    )
    monkeypatch.setattr("vbsdecode.sequence_classifier.detect_fast_sync_from_mask", lambda mask: None)

    result = _handle_seek_header_phase(context, state, probe)

    assert result is None
    assert state.geometry is geometry
    assert state.sync_run is sync_run
    assert state.phase is ScanPhase.SEEK_HEADER


def test_scan_sequence_start_resumes_fast_scan_after_header_lookahead(monkeypatch, tmp_path):
    source = FakeSource(list(range(8)))
    source.video_dir = tmp_path / "video-header-lookahead-reset"
    source._gray = np.zeros((574, 768), dtype=np.uint8)
    source.sync_anchor_xs = (4, 8, 12, 16)
    geometry = ObservedGeometry(
        content_bbox=(2, 1, 22, 19),
        analysis_bbox=(2, 1, 22, 19),
        anchor_xs=source.sync_anchor_xs,
    )
    header_phase_frames: list[int] = []

    def fake_probe_frame(source, frame_nr, geometry_arg, phase=None, use_fast_header_prefilter=False):
        del source, use_fast_header_prefilter
        if geometry_arg is None and frame_nr == 0:
            return FrameProbe(
                frame_nr=frame_nr,
                frame_label=f"frame{frame_nr:04d}",
                kind=FrameKind.TRACKSYNC,
                sync_kind=SyncKind.TRACK,
                content_bbox=(1, 2, 20, 30),
            )
        if geometry_arg is not None:
            assert geometry_arg is geometry
            assert phase is ScanPhase.SEEK_HEADER
            header_phase_frames.append(frame_nr)
            return FrameProbe(
                frame_nr=frame_nr,
                frame_label=f"frame{frame_nr:04d}",
                kind=FrameKind.UNKNOWN,
                sync_kind=None,
                content_bbox=(1, 2, 20, 30),
            )
        assert phase is ScanPhase.SEEK_FIRSTBLOCK_OR_TRACK_SYNC
        return FrameProbe(
            frame_nr=frame_nr,
            frame_label=f"frame{frame_nr:04d}",
            kind=FrameKind.UNKNOWN,
            sync_kind=None,
            content_bbox=(1, 2, 20, 30),
        )

    monkeypatch.setattr("vbsdecode.sequence_classifier.probe_frame", fake_probe_frame)
    monkeypatch.setattr(
        "vbsdecode.sequence_classifier.derive_observed_geometry_from_sync",
        lambda source_arg, sync_run, analysis_bbox_override=None: geometry,
    )

    with pytest.raises(ValueError, match="could not classify sequence start"):
        scan_sequence_start(
            source,
            options=_SequenceScanStartOptions(header_lookahead=3, allow_start_without_sync=False),
        )

    assert header_phase_frames == [1, 2, 3]
    assert source.sync_anchor_xs is None


def test_scan_sequence_start_progressive_weak_data_only_uses_higher_probe_threshold(monkeypatch, tmp_path):
    source = FakeSource(list(range(41)))
    source.video_dir = tmp_path / "video-data-only-weak-probe-progressive"
    source._gray = __import__("numpy").zeros((574, 768), dtype=__import__("numpy").uint8)
    source.scan_mode = "p"

    def fake_probe_frame(source, frame_nr, geometry, phase=None, use_fast_header_prefilter=False):
        del source, use_fast_header_prefilter
        if geometry is None:
            return FrameProbe(
                frame_nr=frame_nr,
                frame_label=f"frame{frame_nr:04d}",
                kind=FrameKind.UNKNOWN,
                sync_kind=None,
                content_bbox=(1, 2, 20, 30),
            )
        if phase is ScanPhase.SEEK_HEADER:
            return FrameProbe(
                frame_nr=frame_nr,
                frame_label=f"frame{frame_nr:04d}",
                kind=FrameKind.UNKNOWN,
                sync_kind=None,
                content_bbox=(1, 2, 20, 30),
            )
        if phase is ScanPhase.SEEK_DATA_ONLY_START:
            return FrameProbe(
                frame_nr=frame_nr,
                frame_label=f"frame{frame_nr:04d}",
                kind=FrameKind.DATA_3COL,
                sync_kind=None,
                content_bbox=(1, 2, 20, 30),
            )
        raise AssertionError(f"unexpected probe phase {phase!r}")

    monkeypatch.setattr("vbsdecode.sequence_classifier.probe_frame", fake_probe_frame)
    monkeypatch.setattr(
        "vbsdecode.sequence_analysis._classify_frame_type",
        lambda source, frame_nr, gray, analysis_bbox: type(
            "FrameClass",
            (),
            {"kind": "other", "row_offset": 0, "present_blocks": 0, "checksum_blocks": 0},
        )(),
    )

    with pytest.raises(ValueError, match="could not classify sequence start"):
        scan_sequence_start(source)


def test_scan_sequence_start_uses_derived_bbox_for_data_only_reprobe(monkeypatch, tmp_path):
    source = FakeSource([0, 1])
    source.video_dir = tmp_path / "video-data-only-content-bbox"
    source._gray = __import__("numpy").zeros((576, 720), dtype=__import__("numpy").uint8)

    content_bbox = (35, 16, 677, 568)
    expected_analysis_bbox = (16, 16, 720, 560)
    alignment = DataDecodeAlignment(
        start_frame=0,
        anchor_xs=(35, 195, 356, 516),
        y0=17,
        y1=569,
        row_offset=2,
        frames=18,
        present_blocks=(0, 1, 5),
        missing_blocks=(2, 3),
        checksum_blocks=1,
    )

    def fake_probe_frame(source, frame_nr, geometry, phase=None, use_fast_header_prefilter=False):
        del source, use_fast_header_prefilter
        if geometry is None:
            return FrameProbe(
                frame_nr=frame_nr,
                frame_label=f"frame{frame_nr:04d}",
                kind=FrameKind.UNKNOWN,
                sync_kind=None,
                content_bbox=content_bbox,
            )
        if phase is ScanPhase.SEEK_HEADER:
            assert geometry.analysis_bbox == expected_analysis_bbox
            return FrameProbe(
                frame_nr=frame_nr,
                frame_label=f"frame{frame_nr:04d}",
                kind=FrameKind.UNKNOWN,
                sync_kind=None,
                content_bbox=content_bbox,
                analysis_bbox=geometry.analysis_bbox,
            )
        if phase is ScanPhase.SEEK_DATA_ONLY_START:
            assert geometry.analysis_bbox == expected_analysis_bbox
            return FrameProbe(
                frame_nr=frame_nr,
                frame_label=f"frame{frame_nr:04d}",
                kind=FrameKind.DATA_4COL,
                sync_kind=None,
                content_bbox=content_bbox,
                analysis_bbox=geometry.analysis_bbox,
                present_blocks=10,
                checksum_blocks=8,
            )
        raise AssertionError(f"unexpected probe call for phase {phase!r}")

    def fake_align_data_start(source, candidate, header, geometry, max_frame_number):
        del source, candidate, header, max_frame_number
        assert geometry.analysis_bbox == expected_analysis_bbox
        return 0, alignment

    monkeypatch.setattr("vbsdecode.sequence_classifier.probe_frame", fake_probe_frame)
    monkeypatch.setattr("vbsdecode.sequence_classifier.align_data_start", fake_align_data_start)

    result = scan_sequence_start(source)

    assert result.header.variant == "data-only"
    assert result.first_data_frame == 0
    assert result.data_decode is alignment


def test_scan_sequence_start_ignores_unknown_fast_sync_and_still_activates_data_only(monkeypatch, tmp_path):
    source = FakeSource([0])
    source.video_dir = tmp_path / "video-data-only-unknown-sync"
    gray = __import__("numpy").zeros((576, 720), dtype=__import__("numpy").uint8)
    gray[16:568, 35:677] = 255
    source._gray = gray

    alignment = DataDecodeAlignment(
        start_frame=0,
        anchor_xs=(35, 195, 356, 516),
        y0=17,
        y1=569,
        row_offset=2,
        frames=18,
        present_blocks=tuple(range(94)),
        missing_blocks=(),
        checksum_blocks=94,
    )

    monkeypatch.setattr(
        "vbsdecode.sequence_classifier.probe_sync_full_frame",
        lambda binary: SyncProbeResult(kind="track", row_repeat_ratio=0.95, white_ratio=0.5, transition_count=12),
    )
    monkeypatch.setattr(
        "vbsdecode.sequence_classifier.detect_fast_sync_from_array",
        lambda gray: type("SyncDetection", (), {"kind": "mystery", "bbox": (35, 16, 677, 568)})(),
    )
    monkeypatch.setattr(
        "vbsdecode.sequence_analysis._fast_header_frame_kind",
        lambda gray, analysis_bbox: FrameKind.DATA_4COL,
    )
    monkeypatch.setattr(
        "vbsdecode.sequence_analysis._classify_frame_type",
        lambda source, frame_nr, gray, analysis_bbox: type(
            "FrameClass",
            (),
            {"kind": "data", "row_offset": 2, "present_blocks": 12, "checksum_blocks": 9},
        )(),
    )
    monkeypatch.setattr(
        "vbsdecode.sequence_classifier.align_data_start",
        lambda source, candidate, header, geometry, max_frame_number: (candidate.frame_nr, alignment),
    )

    result = scan_sequence_start(source)

    assert result.header.variant == "data-only"
    assert result.first_data_frame == 0
    assert result.data_decode is alignment


def test_scan_sequence_start_continues_after_error_sync_before_header(monkeypatch, tmp_path):
    source = FakeSource([0, 1])
    source.video_dir = tmp_path / "video-errorsync-before-header"
    source._gray = __import__("numpy").zeros((576, 720), dtype=__import__("numpy").uint8)
    source.sync_anchor_xs = (10, 186, 362, 538)

    expected = SequenceAnalysisResult(
        video_dir=source.video_dir,
        sync_frames=(),
        anchor_xs=(10, 186, 362, 538),
        approx_y0=7,
        approx_y1=551,
        header_frame=1,
        header=_header_detection(),
        data_sync_frames=(),
        first_data_frame=2,
        data_decode=None,
    )

    def fake_probe_frame(_source, frame_nr, geometry, phase, use_fast_header_prefilter=False):
        del geometry, phase, use_fast_header_prefilter
        if frame_nr == 0:
            return FrameProbe(
                frame_nr=0,
                frame_label="frame0000",
                kind=FrameKind.ERRORSYNC,
                sync_kind=SyncKind.ERROR,
                content_bbox=None,
            )
        return FrameProbe(
            frame_nr=1,
            frame_label="frame0001",
            kind=FrameKind.UNKNOWN,
            sync_kind=None,
            content_bbox=None,
        )

    handled_frames: list[int] = []

    def fake_handle_seek_first_sync_phase(context, state, probe):
        del context, state
        handled_frames.append(probe.frame_nr)
        return None, expected

    monkeypatch.setattr("vbsdecode.sequence_classifier._probe_frame_for_phase", fake_probe_frame)
    monkeypatch.setattr(
        "vbsdecode.sequence_classifier._handle_seek_first_sync_phase",
        fake_handle_seek_first_sync_phase,
    )

    result = scan_sequence_start(source)

    assert result is expected
    assert handled_frames == [1]
    assert source.sync_anchor_xs is None


def test_scan_sequence_start_prepares_source_at_selected_start(monkeypatch, tmp_path):
    source = FakeSource([3, 4, 5])
    source.video_dir = tmp_path / "video-prepare-scan"
    source._gray = __import__("numpy").zeros((574, 768), dtype=__import__("numpy").uint8)
    prepared: list[int | None] = []

    def prepare_scan_start(start_frame: int | None) -> None:
        prepared.append(start_frame)

    source.prepare_scan_start = prepare_scan_start  # type: ignore[attr-defined]

    probes = {
        3: FrameProbe(frame_nr=3, frame_label="frame0003", kind=FrameKind.EMPTY, sync_kind=None, content_bbox=None),
        4: FrameProbe(
            frame_nr=4,
            frame_label="frame0004",
            kind=FrameKind.DATA_4COL,
            sync_kind=None,
            content_bbox=(1, 2, 20, 30),
            present_blocks=10,
            checksum_blocks=8,
        ),
    }
    alignment = DataDecodeAlignment(
        start_frame=4,
        anchor_xs=(42, 218, 394, 570),
        y0=13,
        y1=557,
        row_offset=0,
        frames=18,
        present_blocks=tuple(range(94)),
        missing_blocks=(),
        checksum_blocks=94,
    )

    monkeypatch.setattr(
        "vbsdecode.sequence_classifier.probe_frame", lambda source, frame_nr, geometry: probes[frame_nr]
    )
    monkeypatch.setattr(
        "vbsdecode.sequence_classifier.align_data_start",
        lambda source, candidate, header, geometry, max_frame_number: (candidate.frame_nr, alignment),
    )

    result = scan_sequence_start(source, options=_SequenceScanStartOptions(start=4))

    assert prepared == [4]
    assert result.first_data_frame == 4


def test_scan_sequence_start_detects_header_when_window_starts_on_header(monkeypatch, tmp_path):
    source = FakeSource([10, 11])
    source.video_dir = tmp_path / "video-header-start"
    source._gray = np.zeros((20, 24), dtype=np.uint8)

    header = _header_detection()
    geometry = ObservedGeometry(
        content_bbox=(2, 1, 22, 19),
        analysis_bbox=(2, 1, 22, 19),
        anchor_xs=(4, 8, 12, 16),
    )
    sync_run_args: list[SyncRun | None] = []

    def fake_probe_frame(source_arg, frame_nr, geometry_arg, phase=None, use_fast_header_prefilter=False):
        del source_arg, use_fast_header_prefilter
        if frame_nr == 10 and geometry_arg is None:
            return FrameProbe(
                frame_nr=10,
                frame_label="frame0010",
                kind=FrameKind.UNKNOWN,
                sync_kind=None,
                content_bbox=(1, 2, 20, 30),
            )
        if frame_nr == 10 and phase is ScanPhase.SEEK_HEADER:
            return FrameProbe(
                frame_nr=10,
                frame_label="frame0010",
                kind=FrameKind.HEADER,
                sync_kind=None,
                content_bbox=(1, 2, 20, 30),
            )
        return FrameProbe(
            frame_nr=11,
            frame_label="frame0011",
            kind=FrameKind.DATA_4COL,
            sync_kind=None,
            content_bbox=(1, 2, 20, 30),
            row_offset=0,
            present_blocks=11,
            checksum_blocks=9,
        )

    monkeypatch.setattr("vbsdecode.sequence_classifier.probe_frame", fake_probe_frame)
    monkeypatch.setattr(
        "vbsdecode.sequence_classifier._geometry_from_probe",
        lambda probe, source, gray, gray_shape, analysis_bbox_override: geometry,
    )
    monkeypatch.setattr(
        "vbsdecode.sequence_classifier.detect_header_phase",
        lambda source_arg, probe, sync_run, geometry_arg: (
            sync_run_args.append(sync_run)
            or (header if probe.kind is FrameKind.HEADER and geometry_arg is geometry else None)
        ),
    )
    monkeypatch.setattr(
        "vbsdecode.sequence_classifier._refine_data_candidate", lambda source_arg, candidate, geometry_arg: candidate
    )
    monkeypatch.setattr(
        "vbsdecode.sequence_classifier.align_data_start",
        lambda source_arg, candidate, header_arg, geometry_arg, max_frame_number: (
            candidate.frame_nr,
            DataDecodeAlignment(
                start_frame=candidate.frame_nr,
                anchor_xs=header.anchor_xs,
                y0=header.y0,
                y1=header.y1,
                row_offset=header.row_offset,
                frames=18,
                present_blocks=tuple(range(94)),
                missing_blocks=(),
                checksum_blocks=94,
            ),
        ),
    )

    result = scan_sequence_start(source)

    assert sync_run_args == [None]
    assert result.header is header
    assert result.first_data_frame == 11
    assert result.header_frame == header.header_frame


def test_scan_sequence_start_returns_full_sequence_result(monkeypatch, tmp_path):
    source = FakeSource([10, 11, 12, 13, 14])
    source.video_dir = tmp_path / "video-full"

    header = _header_detection()
    geometry = ObservedGeometry(
        content_bbox=(2, 1, 22, 19),
        analysis_bbox=(2, 1, 22, 19),
        anchor_xs=(4, 8, 12, 16),
    )
    probes = {
        10: FrameProbe(
            frame_nr=10,
            frame_label="frame0010",
            kind=FrameKind.TRACKSYNC,
            sync_kind=SyncKind.TRACK,
            content_bbox=(1, 2, 20, 30),
        ),
        11: FrameProbe(
            frame_nr=11,
            frame_label="frame0011",
            kind=FrameKind.HEADER,
            sync_kind=None,
            content_bbox=(1, 2, 20, 30),
            header=header,
        ),
        12: FrameProbe(
            frame_nr=12,
            frame_label="frame0012",
            kind=FrameKind.TRACKSYNC,
            sync_kind=SyncKind.TRACK,
            content_bbox=(1, 2, 20, 30),
        ),
        13: FrameProbe(
            frame_nr=13,
            frame_label="frame0013",
            kind=FrameKind.DATA_4COL,
            sync_kind=None,
            content_bbox=(1, 2, 20, 30),
            present_blocks=11,
            checksum_blocks=9,
        ),
    }
    alignment = DataDecodeAlignment(
        start_frame=13,
        anchor_xs=header.anchor_xs,
        y0=header.y0,
        y1=header.y1,
        row_offset=header.row_offset,
        frames=18,
        present_blocks=tuple(range(94)),
        missing_blocks=(),
        checksum_blocks=94,
    )

    monkeypatch.setattr(
        "vbsdecode.sequence_classifier.probe_frame", lambda source, frame_nr, geometry_arg: probes[frame_nr]
    )
    monkeypatch.setattr(
        "vbsdecode.sequence_classifier.derive_observed_geometry_from_sync",
        lambda source, sync_run, analysis_bbox_override=None: geometry,
    )
    monkeypatch.setattr(
        "vbsdecode.sequence_classifier._refine_data_candidate", lambda source, candidate, geometry_arg: candidate
    )
    monkeypatch.setattr(
        "vbsdecode.sequence_classifier.align_data_start",
        lambda source, candidate, header_arg, geometry_arg, max_frame_number: (candidate.frame_nr, alignment),
    )

    result = scan_sequence_start(source)

    assert result.header is header
    assert result.sync_frames == (10,)
    assert result.data_sync_frames == (12,)
    assert result.first_data_frame == 13
    assert result.data_decode is alignment


def test_scan_sequence_start_seeds_alignment_from_first_stable_non_sync_frame(monkeypatch, tmp_path):
    class InterlacedSource(FakeSource):
        scan_mode = "i"

    source = InterlacedSource([10, 11, 12, 13, 14])
    source.video_dir = tmp_path / "video-full-interlaced"

    header = _header_detection()
    geometry = ObservedGeometry(
        content_bbox=(2, 1, 22, 19),
        analysis_bbox=(2, 1, 22, 19),
        anchor_xs=(4, 8, 12, 16),
    )
    probes = {
        10: FrameProbe(
            frame_nr=10,
            frame_label="frame0010",
            kind=FrameKind.TRACKSYNC,
            sync_kind=SyncKind.TRACK,
            content_bbox=(1, 2, 20, 30),
        ),
        11: FrameProbe(
            frame_nr=11,
            frame_label="frame0011",
            kind=FrameKind.HEADER,
            sync_kind=None,
            content_bbox=(1, 2, 20, 30),
            header=header,
        ),
        12: FrameProbe(
            frame_nr=12,
            frame_label="frame0012",
            kind=FrameKind.TRACKSYNC,
            sync_kind=SyncKind.TRACK,
            content_bbox=(1, 2, 20, 30),
        ),
        13: FrameProbe(
            frame_nr=13, frame_label="frame0013", kind=FrameKind.HEADER, sync_kind=None, content_bbox=(1, 2, 20, 30)
        ),
        14: FrameProbe(
            frame_nr=14,
            frame_label="frame0014",
            kind=FrameKind.DATA_4COL,
            sync_kind=None,
            content_bbox=(1, 2, 20, 30),
            row_offset=0,
            present_blocks=11,
            checksum_blocks=9,
        ),
    }
    alignment = DataDecodeAlignment(
        start_frame=13,
        anchor_xs=header.anchor_xs,
        y0=header.y0,
        y1=header.y1,
        row_offset=header.row_offset,
        frames=18,
        present_blocks=tuple(range(94)),
        missing_blocks=(),
        checksum_blocks=94,
    )

    monkeypatch.setattr(
        "vbsdecode.sequence_classifier.probe_frame", lambda source, frame_nr, geometry_arg: probes[frame_nr]
    )
    monkeypatch.setattr(
        "vbsdecode.sequence_classifier.derive_observed_geometry_from_sync",
        lambda source, sync_run, analysis_bbox_override=None: geometry,
    )
    monkeypatch.setattr(
        "vbsdecode.sequence_classifier._refine_data_candidate", lambda source, candidate, geometry_arg: candidate
    )
    monkeypatch.setattr(
        "vbsdecode.sequence_classifier.align_data_start",
        lambda source, candidate, header_arg, geometry_arg, max_frame_number: (candidate.frame_nr, alignment),
    )

    result = scan_sequence_start(source)

    assert result.data_sync_frames == (12,)
    assert result.first_data_frame == 13
    assert result.data_decode is alignment


def test_scan_sequence_start_promotes_stronger_interlaced_data_candidate(monkeypatch, tmp_path):
    class InterlacedSource(FakeSource):
        scan_mode = "i"

    source = InterlacedSource([10, 11, 12, 13, 14])
    source.video_dir = tmp_path / "video-full-interlaced-promote"

    header = _header_detection()
    geometry = ObservedGeometry(
        content_bbox=(2, 1, 22, 19),
        analysis_bbox=(2, 1, 22, 19),
        anchor_xs=(4, 8, 12, 16),
    )
    probes = {
        10: FrameProbe(
            frame_nr=10,
            frame_label="frame0010",
            kind=FrameKind.TRACKSYNC,
            sync_kind=SyncKind.TRACK,
            content_bbox=(1, 2, 20, 30),
        ),
        11: FrameProbe(
            frame_nr=11,
            frame_label="frame0011",
            kind=FrameKind.HEADER,
            sync_kind=None,
            content_bbox=(1, 2, 20, 30),
            header=header,
        ),
        12: FrameProbe(
            frame_nr=12,
            frame_label="frame0012",
            kind=FrameKind.TRACKSYNC,
            sync_kind=SyncKind.TRACK,
            content_bbox=(1, 2, 20, 30),
        ),
        13: FrameProbe(
            frame_nr=13, frame_label="frame0013", kind=FrameKind.UNKNOWN, sync_kind=None, content_bbox=(1, 2, 20, 30)
        ),
        14: FrameProbe(
            frame_nr=14,
            frame_label="frame0014",
            kind=FrameKind.DATA_4COL,
            sync_kind=None,
            content_bbox=(1, 2, 20, 30),
            row_offset=0,
            present_blocks=11,
            checksum_blocks=9,
        ),
    }
    alignment = DataDecodeAlignment(
        start_frame=14,
        anchor_xs=header.anchor_xs,
        y0=header.y0,
        y1=header.y1,
        row_offset=header.row_offset,
        frames=18,
        present_blocks=tuple(range(94)),
        missing_blocks=(),
        checksum_blocks=94,
    )

    monkeypatch.setattr(
        "vbsdecode.sequence_classifier.probe_frame", lambda source, frame_nr, geometry_arg: probes[frame_nr]
    )
    monkeypatch.setattr(
        "vbsdecode.sequence_classifier.derive_observed_geometry_from_sync",
        lambda source, sync_run, analysis_bbox_override=None: geometry,
    )
    monkeypatch.setattr(
        "vbsdecode.sequence_classifier._refine_data_candidate",
        lambda source, candidate, geometry_arg: candidate if candidate.kind is FrameKind.DATA_4COL else None,
    )
    monkeypatch.setattr(
        "vbsdecode.sequence_classifier.align_data_start",
        lambda source, candidate, header_arg, geometry_arg, max_frame_number: (candidate.frame_nr, alignment),
    )

    result = scan_sequence_start(source)

    assert result.data_sync_frames == (12,)
    assert result.first_data_frame == 14
    assert result.data_decode is alignment


def test_scan_sequence_start_accepts_detected_fast_payload_without_floppy_refinement(monkeypatch, tmp_path):
    source = FakeSource([10, 11, 12, 13])
    source.video_dir = tmp_path / "video-fast"
    fast_header = replace(
        _header_detection(),
        parsed=_header_parse(name="FAST", type_code=5, type_name="FileSystem FAST"),
    )
    geometry = ObservedGeometry(
        content_bbox=(2, 1, 22, 19),
        analysis_bbox=(2, 1, 22, 19),
        anchor_xs=(4, 8, 12, 16),
    )
    probes = {
        10: FrameProbe(
            frame_nr=10,
            frame_label="frame0010",
            kind=FrameKind.TRACKSYNC,
            sync_kind=SyncKind.TRACK,
            content_bbox=(1, 2, 20, 30),
        ),
        11: FrameProbe(
            frame_nr=11,
            frame_label="frame0011",
            kind=FrameKind.HEADER,
            sync_kind=None,
            content_bbox=(1, 2, 20, 30),
            header=fast_header,
        ),
        12: FrameProbe(
            frame_nr=12,
            frame_label="frame0012",
            kind=FrameKind.TRACKSYNC,
            sync_kind=SyncKind.TRACK,
            content_bbox=(1, 2, 20, 30),
        ),
        13: FrameProbe(
            frame_nr=13, frame_label="frame0013", kind=FrameKind.DATA_3COL, sync_kind=None, content_bbox=(1, 2, 20, 30)
        ),
    }
    alignment = DataDecodeAlignment(
        start_frame=13,
        anchor_xs=fast_header.anchor_xs,
        y0=fast_header.y0,
        y1=fast_header.y1,
        row_offset=fast_header.row_offset,
        frames=0,
        present_blocks=(),
        missing_blocks=(),
        checksum_blocks=0,
    )

    monkeypatch.setattr(
        "vbsdecode.sequence_classifier.probe_frame", lambda source, frame_nr, geometry_arg: probes[frame_nr]
    )
    monkeypatch.setattr(
        "vbsdecode.sequence_classifier.derive_observed_geometry_from_sync",
        lambda source, sync_run, analysis_bbox_override=None: geometry,
    )
    monkeypatch.setattr(
        "vbsdecode.sequence_classifier._refine_data_candidate",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("FAST payload should not use floppy data refinement")
        ),
    )
    monkeypatch.setattr(
        "vbsdecode.sequence_classifier.align_data_start",
        lambda source, candidate, header_arg, geometry_arg, max_frame_number: (candidate.frame_nr, alignment),
    )

    result = scan_sequence_start(source)

    assert result.header is fast_header
    assert result.first_data_frame == 13
    assert result.data_decode is alignment


def test_scan_sequence_start_honors_stop_after_header(monkeypatch, tmp_path):
    source = FakeSource([10, 11])
    source.video_dir = tmp_path / "video-stop-after-header"
    header = _header_detection()
    geometry = ObservedGeometry(
        content_bbox=(2, 1, 22, 19),
        analysis_bbox=(2, 1, 22, 19),
        anchor_xs=(4, 8, 12, 16),
    )
    probes = {
        10: FrameProbe(
            frame_nr=10,
            frame_label="frame0010",
            kind=FrameKind.TRACKSYNC,
            sync_kind=SyncKind.TRACK,
            content_bbox=(1, 2, 20, 30),
        ),
        11: FrameProbe(
            frame_nr=11,
            frame_label="frame0011",
            kind=FrameKind.HEADER,
            sync_kind=None,
            content_bbox=(1, 2, 20, 30),
            header=header,
        ),
    }

    monkeypatch.setattr(
        "vbsdecode.sequence_classifier.probe_frame", lambda source, frame_nr, geometry_arg: probes[frame_nr]
    )
    monkeypatch.setattr(
        "vbsdecode.sequence_classifier.derive_observed_geometry_from_sync",
        lambda source, sync_run, analysis_bbox_override=None: geometry,
    )

    result = scan_sequence_start(
        source,
        options=_SequenceScanStartOptions(config=SequenceScanConfig(stop_after_header=True)),
    )

    assert result.header is header
    assert result.first_data_frame is None
    assert result.data_decode is None


def test_scan_sequence_start_real_startech_fixture_avoids_false_header_decodes(monkeypatch):
    fixture_path = (
        Path(__file__).resolve().parent.parent
        / "e2e-tests"
        / "fixtures"
        / "private"
        / "noisy-rabbit-startech-comp-philips.mkv"
    )
    if not fixture_path.exists():
        pytest.skip("startech MKV fixture not available")

    source = InterlacedVideoFileSource(fixture_path)
    header_search_calls: list[tuple[int, int]] = []

    from vbsdecode import sequence_analysis as sequence_analysis_module

    original_find_header_detection = sequence_analysis_module._find_header_detection_from_source

    def wrapped_find_header_detection(*, source, frame_nr, sync_frame_nr, analysis_bbox):
        header_search_calls.append((frame_nr, sync_frame_nr))
        return original_find_header_detection(
            source=source,
            frame_nr=frame_nr,
            sync_frame_nr=sync_frame_nr,
            analysis_bbox=analysis_bbox,
        )

    monkeypatch.setattr(
        "vbsdecode.sequence_analysis._find_header_detection_from_source",
        wrapped_find_header_detection,
    )

    try:
        result = scan_sequence_start(
            source,
            options=_SequenceScanStartOptions(start=0, stop=292, stop_after_header=True),
        )
    finally:
        source.close()

    assert header_search_calls == [(291, 290)]
    assert result.header.header_frame == 291
    assert result.sync_frames == (288, 289, 290)


def test_scan_sequence_start_resumes_from_initial_header_result(monkeypatch, tmp_path):
    class ResumeSource(FakeSource):
        def __init__(self, frames: list[int]):
            super().__init__(frames)
            self.video_dir = tmp_path / "video-resume"
            self.sync_anchor_xs = None

        def set_sync_anchor_xs(self, anchor_xs) -> None:
            self.sync_anchor_xs = anchor_xs

    source = ResumeSource([3, 5, 6])
    header = _header_detection()
    initial_result = SequenceAnalysisResult(
        video_dir=source.video_dir,
        sync_frames=(1,),
        anchor_xs=header.anchor_xs,
        approx_y0=header.y0,
        approx_y1=header.y1,
        header_frame=header.header_frame,
        header=header,
        data_sync_frames=(),
        first_data_frame=None,
        data_decode=None,
    )
    probes = {
        3: FrameProbe(
            frame_nr=3,
            frame_label="frame0003",
            kind=FrameKind.TRACKSYNC,
            sync_kind=SyncKind.TRACK,
            content_bbox=(1, 2, 20, 30),
        ),
        5: FrameProbe(
            frame_nr=5,
            frame_label="frame0005",
            kind=FrameKind.TRACKSYNC,
            sync_kind=SyncKind.TRACK,
            content_bbox=(1, 2, 20, 30),
        ),
        6: FrameProbe(
            frame_nr=6,
            frame_label="frame0006",
            kind=FrameKind.DATA_4COL,
            sync_kind=None,
            content_bbox=(1, 2, 20, 30),
            row_offset=0,
            present_blocks=11,
            checksum_blocks=9,
        ),
    }
    alignment = DataDecodeAlignment(
        start_frame=6,
        anchor_xs=header.anchor_xs,
        y0=header.y0,
        y1=header.y1,
        row_offset=header.row_offset,
        frames=18,
        present_blocks=tuple(range(94)),
        missing_blocks=(),
        checksum_blocks=94,
    )

    monkeypatch.setattr(
        "vbsdecode.sequence_classifier.probe_frame", lambda source, frame_nr, geometry_arg: probes[frame_nr]
    )
    monkeypatch.setattr(
        "vbsdecode.sequence_classifier.align_data_start",
        lambda source, candidate, header_arg, geometry_arg, max_frame_number: (candidate.frame_nr, alignment),
    )

    result = scan_sequence_start(
        source,
        options=_SequenceScanStartOptions(start=3, initial_header_result=initial_result),
    )

    assert source.sync_anchor_xs == header.anchor_xs
    assert result.first_data_frame == 6
    assert result.data_sync_frames == (3, 5)
    assert result.header is header


def test_scan_sequence_start_continues_after_scan_mode_switch(monkeypatch, tmp_path):
    class SwitchingSource(FakeSource):
        def __init__(self):
            super().__init__([0, 1, 2, 3])
            self.video_dir = tmp_path / "video-switch"
            self._scan_mode = "p"
            self.sync_anchor_xs = None

        def frame_numbers(self):
            if self.scan_mode == "p":
                return [0, 1, 2, 3]
            return [0, 1, 2, 3, 4, 5, 6, 7]

        def set_sync_anchor_xs(self, anchor_xs) -> None:
            self.sync_anchor_xs = anchor_xs

        def set_scan_mode(self, scan_mode: str) -> None:
            self._scan_mode = scan_mode

        @property
        def scan_mode(self) -> str:
            return self._scan_mode

    _source = SwitchingSource()
    header = _header_detection()
    _progressive_geometry = ObservedGeometry(
        content_bbox=(2, 1, 22, 19),
        analysis_bbox=(2, 1, 22, 19),
        anchor_xs=(4, 8, 12, 16),
    )
    interlaced_header = replace(header, sync_frame=0, header_frame=2)
    _probes = {
        ("p", 0): FrameProbe(
            frame_nr=0,
            frame_label="frame0000",
            kind=FrameKind.TRACKSYNC,
            sync_kind=SyncKind.TRACK,
            content_bbox=(1, 2, 20, 30),
        ),
        ("p", 1): FrameProbe(
            frame_nr=1,
            frame_label="frame0001",
            kind=FrameKind.HEADER,
            sync_kind=None,
            content_bbox=(1, 2, 20, 30),
            header=header,
        ),
        ("i", 3): FrameProbe(
            frame_nr=3,
            frame_label="frame0003",
            kind=FrameKind.TRACKSYNC,
            sync_kind=SyncKind.TRACK,
            content_bbox=(1, 2, 20, 30),
        ),
        ("i", 4): FrameProbe(
            frame_nr=4, frame_label="frame0004", kind=FrameKind.UNKNOWN, sync_kind=None, content_bbox=(1, 2, 20, 30)
        ),
        ("i", 5): FrameProbe(
            frame_nr=5,
            frame_label="frame0005",
            kind=FrameKind.TRACKSYNC,
            sync_kind=SyncKind.TRACK,
            content_bbox=(1, 2, 20, 30),
        ),
        ("i", 6): FrameProbe(
            frame_nr=6,
            frame_label="frame0006",
            kind=FrameKind.DATA_4COL,
            sync_kind=None,
            content_bbox=(1, 2, 20, 30),
            row_offset=0,
            present_blocks=11,
            checksum_blocks=9,
        ),
        ("i", 7): FrameProbe(
            frame_nr=7,
            frame_label="frame0007",
            kind=FrameKind.DATA_4COL,
            sync_kind=None,
            content_bbox=(1, 2, 20, 30),
            row_offset=0,
            present_blocks=11,
            checksum_blocks=9,
        ),
    }
    _alignment = DataDecodeAlignment(
        start_frame=6,
        anchor_xs=interlaced_header.anchor_xs,
        y0=interlaced_header.y0,
        y1=interlaced_header.y1,
        row_offset=interlaced_header.row_offset,
        frames=18,
        present_blocks=tuple(range(94)),
        missing_blocks=(),
        checksum_blocks=94,
    )


def test_scan_sequence_start_applies_vbs3_marker_shift_to_fast_geometry(monkeypatch, tmp_path):
    source = FakeSource([0, 1, 2, 3])
    source.video_dir = tmp_path / "video-marker-fast"
    source._gray = __import__("numpy").zeros((20, 24), dtype=__import__("numpy").uint8)
    fast_header = HeaderFrameDetection(
        sync_frame=10,
        header_frame=11,
        anchor_xs=(10, 186, 362, 538),
        y0=7,
        y1=551,
        row_offset=4,
        variant="raw",
        parsed=_header_parse(name="FAST", type_code=6, type_name="FileSystem FAST Compressed"),
        block_indices=(3, 5),
        score=320,
        verified_block_count=2,
    )
    geometry = ObservedGeometry(
        content_bbox=(2, 1, 22, 19),
        analysis_bbox=(10, 7, 714, 551),
        anchor_xs=fast_header.anchor_xs,
    )
    probes = {
        0: FrameProbe(
            frame_nr=0,
            frame_label="frame0000",
            kind=FrameKind.TRACKSYNC,
            sync_kind=SyncKind.TRACK,
            content_bbox=(1, 2, 20, 30),
        ),
        1: FrameProbe(
            frame_nr=1,
            frame_label="frame0001",
            kind=FrameKind.HEADER,
            sync_kind=None,
            content_bbox=(1, 2, 20, 30),
            header=fast_header,
        ),
        2: FrameProbe(
            frame_nr=2,
            frame_label="frame0002",
            kind=FrameKind.TRACKSYNC,
            sync_kind=SyncKind.TRACK,
            content_bbox=(1, 2, 20, 30),
        ),
        3: FrameProbe(
            frame_nr=3,
            frame_label="frame0003",
            kind=FrameKind.DATA_4COL,
            sync_kind=None,
            content_bbox=(1, 2, 20, 30),
            row_offset=0,
            present_blocks=11,
            checksum_blocks=9,
        ),
    }

    monkeypatch.setattr(
        "vbsdecode.sequence_classifier.probe_frame", lambda source, frame_nr, geometry_arg: probes[frame_nr]
    )
    monkeypatch.setattr(
        "vbsdecode.sequence_classifier.derive_observed_geometry_from_sync",
        lambda source, sync_run, analysis_bbox_override=None: geometry,
    )
    monkeypatch.setattr(
        "vbsdecode.sequence_analysis._adjust_bbox_for_vbs_top_white_marker",
        lambda source, gray, bbox, frame_nr, apply_shift, emit_event: (
            ((bbox[0], bbox[1] + 2, bbox[2], bbox[3] + 2), 2) if apply_shift else (bbox, 2)
        ),
    )
    monkeypatch.setattr("vbsdecode.sequence_analysis._is_fast_filesystem_header", lambda detection: True)
    monkeypatch.setattr(
        "vbsdecode.sequence_classifier.align_data_start",
        lambda source, candidate, header_arg, geometry_arg, max_frame_number: (
            candidate.frame_nr,
            DataDecodeAlignment(
                start_frame=candidate.frame_nr,
                anchor_xs=header_arg.anchor_xs,
                y0=geometry_arg.analysis_bbox[1],
                y1=geometry_arg.analysis_bbox[3],
                row_offset=header_arg.row_offset,
                frames=18,
                present_blocks=tuple(range(94)),
                missing_blocks=(),
                checksum_blocks=94,
            ),
        ),
    )

    result = scan_sequence_start(source, options=_SequenceScanStartOptions(detect_vbs3_marker=True))

    assert result.top_white_marker_shift == 2
    assert result.data_decode is not None
    assert result.data_decode.y0 == 9


def test_scan_sequence_start_reports_vbs3_marker_without_shifting_floppy_geometry(monkeypatch, tmp_path):
    source = FakeSource([0, 1, 2, 3])
    source.video_dir = tmp_path / "video-marker-floppy"
    source._gray = __import__("numpy").zeros((20, 24), dtype=__import__("numpy").uint8)
    header = _header_detection()
    geometry = ObservedGeometry(
        content_bbox=(2, 1, 22, 19),
        analysis_bbox=(10, 7, 714, 551),
        anchor_xs=header.anchor_xs,
    )
    probes = {
        0: FrameProbe(
            frame_nr=0,
            frame_label="frame0000",
            kind=FrameKind.TRACKSYNC,
            sync_kind=SyncKind.TRACK,
            content_bbox=(1, 2, 20, 30),
        ),
        1: FrameProbe(
            frame_nr=1,
            frame_label="frame0001",
            kind=FrameKind.HEADER,
            sync_kind=None,
            content_bbox=(1, 2, 20, 30),
            header=header,
        ),
        2: FrameProbe(
            frame_nr=2,
            frame_label="frame0002",
            kind=FrameKind.TRACKSYNC,
            sync_kind=SyncKind.TRACK,
            content_bbox=(1, 2, 20, 30),
        ),
        3: FrameProbe(
            frame_nr=3,
            frame_label="frame0003",
            kind=FrameKind.DATA_4COL,
            sync_kind=None,
            content_bbox=(1, 2, 20, 30),
            row_offset=0,
            present_blocks=11,
            checksum_blocks=9,
        ),
    }

    monkeypatch.setattr(
        "vbsdecode.sequence_classifier.probe_frame", lambda source, frame_nr, geometry_arg: probes[frame_nr]
    )
    monkeypatch.setattr(
        "vbsdecode.sequence_classifier.derive_observed_geometry_from_sync",
        lambda source, sync_run, analysis_bbox_override=None: geometry,
    )
    monkeypatch.setattr(
        "vbsdecode.sequence_analysis._adjust_bbox_for_vbs_top_white_marker",
        lambda source, gray, bbox, frame_nr, apply_shift, emit_event: (
            ((bbox[0], bbox[1] + 2, bbox[2], bbox[3] + 2), 2) if apply_shift else (bbox, 2)
        ),
    )
    monkeypatch.setattr("vbsdecode.sequence_analysis._is_fast_filesystem_header", lambda detection: False)
    monkeypatch.setattr(
        "vbsdecode.sequence_classifier.align_data_start",
        lambda source, candidate, header_arg, geometry_arg, max_frame_number: (
            candidate.frame_nr,
            DataDecodeAlignment(
                start_frame=candidate.frame_nr,
                anchor_xs=header_arg.anchor_xs,
                y0=geometry_arg.analysis_bbox[1],
                y1=geometry_arg.analysis_bbox[3],
                row_offset=header_arg.row_offset,
                frames=18,
                present_blocks=tuple(range(94)),
                missing_blocks=(),
                checksum_blocks=94,
            ),
        ),
    )

    result = scan_sequence_start(source, options=_SequenceScanStartOptions(detect_vbs3_marker=True))

    assert result.top_white_marker_shift == 2
    assert result.data_decode is not None
    assert result.data_decode.y0 == 7


def test_scan_sequence_start_reprobes_first_post_sync_frame_with_locked_geometry(monkeypatch, tmp_path):
    source = FakeSource([0, 1, 2, 3])
    source.video_dir = tmp_path / "video-reprobe-header"
    header = _header_detection()
    geometry = ObservedGeometry(
        content_bbox=(2, 1, 22, 19),
        analysis_bbox=(2, 1, 22, 19),
        anchor_xs=(4, 8, 12, 16),
    )
    alignment = DataDecodeAlignment(
        start_frame=3,
        anchor_xs=header.anchor_xs,
        y0=header.y0,
        y1=header.y1,
        row_offset=header.row_offset,
        frames=18,
        present_blocks=tuple(range(94)),
        missing_blocks=(),
        checksum_blocks=94,
    )

    def fake_probe_frame(source, frame_nr, geometry_arg):
        if frame_nr == 0:
            return FrameProbe(
                frame_nr=0,
                frame_label="frame0000",
                kind=FrameKind.TRACKSYNC,
                sync_kind=SyncKind.TRACK,
                content_bbox=(1, 2, 20, 30),
            )
        if frame_nr == 1 and geometry_arg is None:
            return FrameProbe(
                frame_nr=1, frame_label="frame0001", kind=FrameKind.UNKNOWN, sync_kind=None, content_bbox=(1, 2, 20, 30)
            )
        if frame_nr == 1:
            return FrameProbe(
                frame_nr=1,
                frame_label="frame0001",
                kind=FrameKind.HEADER,
                sync_kind=None,
                content_bbox=(1, 2, 20, 30),
                header=header,
            )
        if frame_nr == 2:
            return FrameProbe(
                frame_nr=2,
                frame_label="frame0002",
                kind=FrameKind.TRACKSYNC,
                sync_kind=SyncKind.TRACK,
                content_bbox=(1, 2, 20, 30),
            )
        return FrameProbe(
            frame_nr=3,
            frame_label="frame0003",
            kind=FrameKind.DATA_4COL,
            sync_kind=None,
            content_bbox=(1, 2, 20, 30),
            row_offset=0,
            present_blocks=11,
            checksum_blocks=9,
        )

    monkeypatch.setattr("vbsdecode.sequence_classifier.probe_frame", fake_probe_frame)
    monkeypatch.setattr(
        "vbsdecode.sequence_classifier.derive_observed_geometry_from_sync",
        lambda source, sync_run, analysis_bbox_override=None: geometry,
    )
    monkeypatch.setattr(
        "vbsdecode.sequence_classifier.align_data_start",
        lambda source, candidate, header_arg, geometry_arg, max_frame_number: (candidate.frame_nr, alignment),
    )

    result = scan_sequence_start(source)

    assert result.header is header
    assert result.data_sync_frames == (2,)
    assert result.first_data_frame == 3


def test_scan_sequence_start_reprobes_data_only_frame_after_temporary_geometry_lock(monkeypatch, tmp_path):
    source = FakeSource([0, 1])
    source.video_dir = tmp_path / "video-reprobe-data-only"
    source._gray = __import__("numpy").zeros((574, 768), dtype=__import__("numpy").uint8)
    alignment = DataDecodeAlignment(
        start_frame=1,
        anchor_xs=(42, 218, 394, 570),
        y0=13,
        y1=557,
        row_offset=0,
        frames=18,
        present_blocks=tuple(range(94)),
        missing_blocks=(),
        checksum_blocks=94,
    )

    def fake_probe_frame(source, frame_nr, geometry_arg):
        if frame_nr == 0:
            return FrameProbe(
                frame_nr=0, frame_label="frame0000", kind=FrameKind.EMPTY, sync_kind=None, content_bbox=None
            )
        if geometry_arg is None:
            return FrameProbe(
                frame_nr=1, frame_label="frame0001", kind=FrameKind.UNKNOWN, sync_kind=None, content_bbox=(1, 2, 20, 30)
            )
        return FrameProbe(
            frame_nr=1,
            frame_label="frame0001",
            kind=FrameKind.DATA_4COL,
            sync_kind=None,
            content_bbox=(1, 2, 20, 30),
            row_offset=0,
            present_blocks=11,
            checksum_blocks=9,
        )

    monkeypatch.setattr("vbsdecode.sequence_classifier.probe_frame", fake_probe_frame)
    monkeypatch.setattr(
        "vbsdecode.sequence_classifier.align_data_start",
        lambda source, candidate, header_arg, geometry_arg, max_frame_number: (candidate.frame_nr, alignment),
    )

    result = scan_sequence_start(source)

    assert result.header.variant == "data-only"
    assert result.first_data_frame == 1
