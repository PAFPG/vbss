from __future__ import annotations

from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vbsdecode import _cli_decode_pipeline as decode_pipeline
from vbsdecode import _phase1_disk_pipeline as phase1_disk_pipeline
from vbsdecode import _phase1_disk_sampling as phase1_disk_sampling
from vbsdecode import _track_decode as _track_decode_module
from vbsdecode import _track_reporting as _track_reporting_module
from vbsdecode import _vbs_merge as _vbs_merge_module
from vbsdecode import console_colors
from vbsdecode import floppy_restore as _floppy_restore_module
from vbsdecode._decode_types import _DosSectorDebugInfo, _FrameDecodeBlocks, _MfmSectorDebugInfo
from vbsdecode._track_reporting import _TrackFrameVerboseReportOptions
from vbsdecode.block_decode import DecodedBlock, MatchResult
from vbsdecode.constants import BYTES_PER_LINE, FRAMES_PER_TRACK, HEADERSYNC0
from vbsdecode.floppy_restore import DecodedSector
from vbsdecode.png_input import FrameSource
from vbsdecode.vbs_dump import VbsFrameSlotError


def _decode_analyzed_disk(source, result, output_path, **kwargs):
    return phase1_disk_pipeline._decode_analyzed_disk(
        source=source,
        result=result,
        output_path=output_path,
        options=decode_pipeline._DecodeAnalyzedDiskOptions(**kwargs),
        deps=decode_pipeline._phase1_disk_pipeline_deps(),
    )


def test_decode_analyzed_disk_logs_frame_blocks_only_for_bad_tracks_when_log_errors(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    @dataclass
    class FakeLoadedFrame:
        bitplane: np.ndarray

    class FakeSource(FrameSource):
        video_dir = tmp_path

        def has_frame(self, n: int) -> bool:
            return n >= 10

        def load_gray(self, n: int) -> np.ndarray:
            return np.zeros((600, 800), dtype=np.uint8)

        def label(self, n: int) -> str:
            return f"frame{n:04d}"

        def load_frame(self, n: int, bbox):
            return FakeLoadedFrame(bitplane=np.full((17, BYTES_PER_LINE), 0xFF, dtype=np.uint8))

        def build_loaded_frame(self, n: int, gray: np.ndarray, bbox, anchor_xs=None, already_binary=False):
            return FakeLoadedFrame(bitplane=np.full((17, BYTES_PER_LINE), 0xFF, dtype=np.uint8))

    block = DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 0),
        checksum=MatchResult(6, 0),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(5, 0),
        data=b"\x00" * 64,
    )

    def fake_decode_frame_blocks(bitplane, block_count=None, row_offset=0):
        return (block,)

    group_track_nrs = iter((0,))
    current_track_nr = [1]

    def fake_assemble_track_from_blocks(
        blocks,
        *,
        repair: bool = True,
        desperate_repair: bool = False,
        repair_progress_prefix: str = "",
        quiet_repair: bool = False,
        **_kwargs,
    ):
        if len(blocks) == FRAMES_PER_TRACK:
            current_track_nr[0] = next(group_track_nrs, 0)
        return SimpleNamespace(
            raw_track=b"\xff" * (94 * 128 + 4), present_blocks=(5,), missing_blocks=tuple(range(94)), repair_report=None
        )

    def fake_decode_track_sectors(raw_track, **_kwargs):
        return tuple(
            DecodedSector(
                sector_nr=index, track_nr=current_track_nr[0], payload=b"\x00" * 512, checksum_ok=(index != 0)
            )
            for index in range(11)
        )

    monkeypatch.setattr(_track_decode_module, "decode_frame_blocks", fake_decode_frame_blocks)
    monkeypatch.setattr(_floppy_restore_module, "assemble_track_from_blocks", fake_assemble_track_from_blocks)
    monkeypatch.setattr(_vbs_merge_module, "assemble_track_from_blocks", fake_assemble_track_from_blocks)
    monkeypatch.setattr(_floppy_restore_module, "decode_track_sectors", fake_decode_track_sectors)
    monkeypatch.setattr(_vbs_merge_module, "decode_track_sectors", fake_decode_track_sectors)
    monkeypatch.setattr(_floppy_restore_module, "select_best_track_blocks", lambda blocks, **_kwargs: (block,))
    monkeypatch.setattr(_vbs_merge_module, "select_best_track_blocks", lambda blocks, **_kwargs: (block,))

    result = SimpleNamespace(
        data_decode=SimpleNamespace(
            start_frame=10, bbox=(16, 15, 720, 559), to_analysis_bbox=lambda: (16, 15, 720, 559), row_offset=0
        ),
        header=SimpleNamespace(parsed=SimpleNamespace(name="Test Disk")),
    )

    summary = _decode_analyzed_disk(
        source=FakeSource(),
        result=result,
        output_path=tmp_path / "out.adf",
        tracks=1,
        verbose=False,
        very_verbose=False,
        log_errors=True,
        start_time=0.0,
        show_timestamps=False,
    )

    captured = capsys.readouterr().out
    assert summary.bad_sectors == 1
    assert "Frame 10: Slots: 1 bad" in captured
    assert "Slot 01 - Block 005 - Checksum BAD" in captured
    assert "Slot 02 - Not recognized" in captured
    assert "MFM Sector 00" in captured
    assert "MFM Sector 01" not in captured


def test_decode_analyzed_disk_logs_frame_blocks_when_very_verbose(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    @dataclass
    class FakeLoadedFrame:
        bitplane: object

    class FakeSource(FrameSource):
        video_dir = tmp_path

        def has_frame(self, n: int) -> bool:
            return n >= 10

        def display_frame_id(self, n: int) -> str:
            return str(n)

        def video_time_seconds(self, n: int) -> float | None:
            return 12.84 if n == 10 else None

        def load_gray(self, n: int) -> np.ndarray:
            return np.zeros((600, 800), dtype=np.uint8)

        def label(self, n: int) -> str:
            return f"frame{n:04d}"

        def load_frame(self, n: int, bbox):
            return FakeLoadedFrame(bitplane=object())

    block = DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 0),
        checksum=MatchResult(5, 0),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(5, 0),
        data=b"\x00" * 64,
    )

    def fake_decode_frame_blocks(bitplane, block_count=None, row_offset=0):
        return (block,)

    def fake_assemble_track_from_blocks(
        blocks,
        *,
        repair: bool = True,
        desperate_repair: bool = False,
        repair_progress_prefix: str = "",
        quiet_repair: bool = False,
        **_kwargs,
    ):
        return SimpleNamespace(
            raw_track=b"\xff" * (94 * 128 + 4), present_blocks=(5,), missing_blocks=tuple(range(93)), repair_report=None
        )

    track_nrs = iter((0,))

    def fake_decode_track_sectors(raw_track, **_kwargs):
        track_nr = next(track_nrs, 0)
        return tuple(
            DecodedSector(sector_nr=index, track_nr=track_nr, payload=b"\x00" * 512, checksum_ok=True)
            for index in range(11)
        )

    monkeypatch.setattr(_track_decode_module, "decode_frame_blocks", fake_decode_frame_blocks)
    monkeypatch.setattr(_floppy_restore_module, "assemble_track_from_blocks", fake_assemble_track_from_blocks)
    monkeypatch.setattr(_vbs_merge_module, "assemble_track_from_blocks", fake_assemble_track_from_blocks)
    monkeypatch.setattr(_floppy_restore_module, "select_best_track_blocks", lambda blocks, **_kwargs: (block,))
    monkeypatch.setattr(_vbs_merge_module, "select_best_track_blocks", lambda blocks, **_kwargs: (block,))
    monkeypatch.setattr(_floppy_restore_module, "active_mfm_decoder_label", lambda: "Python")
    result = SimpleNamespace(
        data_decode=SimpleNamespace(
            start_frame=10, bbox=(16, 15, 720, 559), to_analysis_bbox=lambda: (16, 15, 720, 559), row_offset=0
        ),
        header=SimpleNamespace(parsed=SimpleNamespace(name="Test Disk")),
    )
    output_path = tmp_path / "out.adf"

    _decode_analyzed_disk(
        source=FakeSource(),
        result=result,
        output_path=output_path,
        tracks=1,
        verbose=True,
        very_verbose=True,
        start_time=0.0,
        show_timestamps=True,
    )

    captured = capsys.readouterr().out

    assert "[0010, 00:12.840s] Sampling VBS Blocks from video (using Python MFM decoder)..." in captured
    assert "Decoding video:" not in captured
    assert "Sampling VBS Blocks from video finished" in captured
    assert "Sampling Processing Time:" in captured
    assert "Assembling floppy tracks from 1 VBS dump(s) for Test Disk..." in captured


def test_print_phase1_track_stats_uses_slots_crc_total_and_blocks_format(
    monkeypatch, capsys: pytest.CaptureFixture[str]
):
    class FakeSource(FrameSource):
        def display_frame_id(self, n: int) -> str:
            return "1376B"

        def video_time_seconds(self, n: int) -> float | None:
            return 55.04

    monkeypatch.setattr(decode_pipeline.time, "perf_counter", lambda: 0.0)

    blocks = tuple(
        DecodedBlock(
            header_sync=MatchResult(HEADERSYNC0, 0),
            checksum=MatchResult(index & 0xFF, 0),
            block_high=MatchResult((index >> 8) & 0xFF, 0),
            block_low=MatchResult(index & 0xFF, 0),
            data=b"\x00" * 64,
        )
        for index in range(85)
    ) + tuple(
        DecodedBlock(
            header_sync=MatchResult(HEADERSYNC0, 0),
            checksum=MatchResult(((index % 85) + 1) & 0xFF, 0),
            block_high=MatchResult(((index % 85) >> 8) & 0xFF, 0),
            block_low=MatchResult((index % 85) & 0xFF, 0),
            data=b"\x00" * 64,
        )
        for index in range(197)
    )
    track_result = SimpleNamespace(start_frame=1376, blocks=blocks)

    phase1_disk_sampling._print_phase1_track_stats(
        FakeSource(),
        track_result,
        track_nr=136,
        wall_start_time=0.0,
        show_timestamps=True,
        show_wall_time=False,
        brief=False,
        deps=decode_pipeline._phase1_track_report_deps(),
    )

    captured = capsys.readouterr().out

    assert "[1376B, 00:55.040s] Track 136 (T68.0): VBS Slots: 282 | CRC: 85/282 | Blocks: 85/94" in captured


def test_report_track_frame_blocks_very_verbose_errors_only_filters_positive_entries(monkeypatch):
    bad_block = DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 0),
        checksum=MatchResult(6, 0),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(5, 0),
        data=b"\x00" * 64,
    )
    good_block = DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 0),
        checksum=MatchResult(6, 0),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(6, 0),
        data=b"\x00" * 64,
    )

    monkeypatch.setattr(
        _track_reporting_module,
        "_build_mfm_sector_debug_info",
        lambda raw_track, sectors, repaired_sector_nrs=frozenset(): (
            _MfmSectorDebugInfo(
                sector_nr=0, track_nr=0, slot_index=0, header_checksum_ok=False, data_checksum_ok=False
            ),
            _MfmSectorDebugInfo(sector_nr=1, track_nr=0, slot_index=1, header_checksum_ok=True, data_checksum_ok=True),
        ),
    )
    monkeypatch.setattr(
        _track_reporting_module,
        "_build_dos_sector_debug_info",
        lambda **kwargs: (
            _DosSectorDebugInfo(sector_nr=0, block_index=0, checksum_ok=False),
            _DosSectorDebugInfo(sector_nr=1, block_index=1, checksum_ok=True),
        ),
    )

    stream = StringIO()
    _track_reporting_module._report_track_frame_blocks_very_verbose(
        source=None,
        frame_reports=(_FrameDecodeBlocks(frame_number=10, start_index=0, blocks=(bad_block, good_block)),),
        blocks=(bad_block, good_block),
        sectors=(
            DecodedSector(sector_nr=0, track_nr=0, payload=b"\x00" * 512, checksum_ok=False),
            DecodedSector(sector_nr=1, track_nr=0, payload=b"\x00" * 512, checksum_ok=True),
        ),
        raw_track=b"",
        options=_TrackFrameVerboseReportOptions(
            repair_report=None,
            verify_amiga_dos=True,
            dos_track_nr=0,
            dos_disk_detected=True,
            start_time=0.0,
            show_timestamps=False,
            errors_only=True,
        ),
        stream=stream,
    )

    captured = stream.getvalue()

    assert "Frame 0010: Slots: 1 bad" in captured
    assert "Slot 01 - Block 005 - Checksum BAD" in captured
    assert "Slot 02 - Block 006" not in captured
    assert "MFM Sector 00" in captured
    assert "MFM Sector 01" not in captured
    assert "Track sector 00 (Block 000) - Checksum BAD" in captured
    assert "Track sector 01" not in captured


def test_report_track_frame_blocks_very_verbose_shows_expected_for_out_of_range(monkeypatch):
    out_of_range_block = DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 0),
        checksum=MatchResult(6, 0),
        block_high=MatchResult((8244 >> 8) & 0xFF, 0),
        block_low=MatchResult(8244 & 0xFF, 0),
        data=b"\x22" * 64,
    )

    monkeypatch.setattr(_track_reporting_module, "_build_mfm_sector_debug_info", lambda *args, **kwargs: ())
    monkeypatch.setattr(_track_reporting_module, "_build_dos_sector_debug_info", lambda **kwargs: ())

    report = _FrameDecodeBlocks(
        frame_number=10,
        start_index=0,
        blocks=(
            DecodedBlock(
                header_sync=MatchResult(HEADERSYNC0, 0),
                checksum=MatchResult(6, 0),
                block_high=MatchResult(0, 0),
                block_low=MatchResult(10, 0),
                data=b"\x00" * 64,
            ),
            DecodedBlock(
                header_sync=MatchResult(HEADERSYNC0, 0),
                checksum=MatchResult(6, 0),
                block_high=MatchResult(0, 0),
                block_low=MatchResult(11, 0),
                data=b"\x01" * 64,
            ),
            DecodedBlock(
                header_sync=MatchResult(HEADERSYNC0, 0),
                checksum=MatchResult(6, 0),
                block_high=MatchResult(0, 0),
                block_low=MatchResult(12, 0),
                data=b"\x02" * 64,
            ),
            DecodedBlock(
                header_sync=MatchResult(HEADERSYNC0, 0),
                checksum=MatchResult(6, 0),
                block_high=MatchResult(0, 0),
                block_low=MatchResult(13, 0),
                data=b"\x03" * 64,
            ),
            out_of_range_block,
        ),
        slot_errors=(VbsFrameSlotError("Out of range", 4, 14),),
    )
    augmented = _track_reporting_module._augment_blocks_with_out_of_range_repair_candidates((), (report,))

    stream = StringIO()
    _track_reporting_module._report_track_frame_blocks_very_verbose(
        source=None,
        frame_reports=(report,),
        blocks=augmented,
        sectors=(),
        raw_track=b"",
        options=_TrackFrameVerboseReportOptions(
            repair_report=None,
            verify_amiga_dos=False,
            dos_track_nr=0,
            dos_disk_detected=False,
            start_time=0.0,
            show_timestamps=False,
            errors_only=True,
        ),
        stream=stream,
    )

    assert (
        "Slot 05 - Block 8244 - Out of range - expected 14 - selected 1/1 - repair=block number remap"
        in stream.getvalue()
    )


def test_decode_analyzed_disk_colorizes_frame_blocks_when_enabled(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    @dataclass
    class FakeLoadedFrame:
        bitplane: object

    class FakeSource(FrameSource):
        video_dir = tmp_path

        def has_frame(self, n: int) -> bool:
            return n >= 10

        def load_gray(self, n: int) -> np.ndarray:
            return np.zeros((600, 800), dtype=np.uint8)

        def label(self, n: int) -> str:
            return f"frame{n:04d}"

        def load_frame(self, n: int, bbox):
            return FakeLoadedFrame(bitplane=object())

    block = DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 0),
        checksum=MatchResult(5, 0),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(5, 0),
        data=b"\x00" * 64,
    )

    def fake_decode_frame_blocks(bitplane, block_count=None, row_offset=0):
        return (block,)

    def fake_assemble_track_from_blocks(
        blocks,
        *,
        repair: bool = True,
        desperate_repair: bool = False,
        repair_progress_prefix: str = "",
        quiet_repair: bool = False,
        **_kwargs,
    ):
        return SimpleNamespace(
            raw_track=b"\xff" * (94 * 128 + 4), present_blocks=(5,), missing_blocks=tuple(range(94)), repair_report=None
        )

    track_nrs = iter((0,))

    def fake_decode_track_sectors(raw_track, **_kwargs):
        track_nr = next(track_nrs, 0)
        return tuple(
            DecodedSector(sector_nr=index, track_nr=track_nr, payload=b"\x00" * 512, checksum_ok=True)
            for index in range(11)
        )

    monkeypatch.setattr(_track_decode_module, "decode_frame_blocks", fake_decode_frame_blocks)
    monkeypatch.setattr(_floppy_restore_module, "assemble_track_from_blocks", fake_assemble_track_from_blocks)
    monkeypatch.setattr(_vbs_merge_module, "assemble_track_from_blocks", fake_assemble_track_from_blocks)
    monkeypatch.setattr(_floppy_restore_module, "decode_track_sectors", fake_decode_track_sectors)
    monkeypatch.setattr(_vbs_merge_module, "decode_track_sectors", fake_decode_track_sectors)
    monkeypatch.setattr(_floppy_restore_module, "select_best_track_blocks", lambda blocks, **_kwargs: (block,))
    monkeypatch.setattr(_vbs_merge_module, "select_best_track_blocks", lambda blocks, **_kwargs: (block,))
    monkeypatch.setattr(console_colors, "_supports_color", lambda stream=None: True)

    result = SimpleNamespace(
        data_decode=SimpleNamespace(
            start_frame=10, bbox=(16, 15, 720, 559), to_analysis_bbox=lambda: (16, 15, 720, 559), row_offset=0
        ),
        header=SimpleNamespace(parsed=SimpleNamespace(name="Test Disk")),
    )
    output_path = tmp_path / "out.adf"

    _decode_analyzed_disk(
        source=FakeSource(),
        result=result,
        output_path=output_path,
        tracks=1,
        verbose=False,
        very_verbose=True,
        start_time=0.0,
        show_timestamps=False,
    )

    captured = capsys.readouterr().out

    assert "\x1b[33mTrack 000 (T00.0)\x1b[0m" in captured


def test_decode_analyzed_disk_writes_requested_track_prefix_when_tracks_is_one(monkeypatch, tmp_path: Path):
    @dataclass
    class FakeLoadedFrame:
        bitplane: object

    class FakeSource(FrameSource):
        video_dir = tmp_path

        def has_frame(self, n: int) -> bool:
            return n >= 10

        def load_gray(self, n: int) -> np.ndarray:
            return np.zeros((600, 800), dtype=np.uint8)

        def label(self, n: int) -> str:
            return f"frame{n:04d}"

        def load_frame(self, n: int, bbox):
            return FakeLoadedFrame(bitplane=object())

    block = DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 0),
        checksum=MatchResult(5, 0),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(5, 0),
        data=b"\x00" * 64,
    )
    payload = b"A" * 512

    def fake_decode_frame_blocks(bitplane, block_count=None, row_offset=0):
        return (block,)

    def fake_assemble_track_from_blocks(
        blocks,
        *,
        repair: bool = True,
        desperate_repair: bool = False,
        repair_progress_prefix: str = "",
        quiet_repair: bool = False,
        **_kwargs,
    ):
        return SimpleNamespace(
            raw_track=b"\xff" * (94 * 128 + 4), present_blocks=(5,), missing_blocks=tuple(range(94)), repair_report=None
        )

    track_nrs = iter((0,))

    def fake_decode_track_sectors(raw_track, **_kwargs):
        track_nr = next(track_nrs, 0)
        return tuple(
            DecodedSector(sector_nr=index, track_nr=track_nr, payload=payload, checksum_ok=True) for index in range(11)
        )

    monkeypatch.setattr(_track_decode_module, "decode_frame_blocks", fake_decode_frame_blocks)
    monkeypatch.setattr(_floppy_restore_module, "assemble_track_from_blocks", fake_assemble_track_from_blocks)
    monkeypatch.setattr(_vbs_merge_module, "assemble_track_from_blocks", fake_assemble_track_from_blocks)
    monkeypatch.setattr(_floppy_restore_module, "decode_track_sectors", fake_decode_track_sectors)
    monkeypatch.setattr(_vbs_merge_module, "decode_track_sectors", fake_decode_track_sectors)
    monkeypatch.setattr(_floppy_restore_module, "select_best_track_blocks", lambda blocks, **_kwargs: (block,))
    monkeypatch.setattr(_vbs_merge_module, "select_best_track_blocks", lambda blocks, **_kwargs: (block,))

    result = SimpleNamespace(
        data_decode=SimpleNamespace(
            start_frame=10, bbox=(16, 15, 720, 559), to_analysis_bbox=lambda: (16, 15, 720, 559), row_offset=0
        ),
        header=SimpleNamespace(parsed=SimpleNamespace(name="Test Disk")),
    )
    output_path = tmp_path / "out.adf"

    summary = _decode_analyzed_disk(
        source=FakeSource(),
        result=result,
        output_path=output_path,
        tracks=1,
        verbose=False,
        very_verbose=False,
        start_time=0.0,
        show_timestamps=False,
    )

    adf = summary.output_path.read_bytes()
    track_size = 11 * 512
    assert len(adf) == 160 * track_size
    assert adf[:track_size] == payload * 11
    assert adf[track_size : 2 * track_size] == b"\x00" * track_size
