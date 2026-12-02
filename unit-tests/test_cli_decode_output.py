from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vbsdecode import _ambiguity_outputs as ambiguity_outputs
from vbsdecode import _cli_decode_pipeline as decode_pipeline
from vbsdecode import _phase1_disk_pipeline as phase1_disk_pipeline
from vbsdecode import _track_decode as _track_decode_module
from vbsdecode import _vbs_merge as _vbs_merge_module
from vbsdecode import floppy_restore as _floppy_restore_module
from vbsdecode import vbs_dump as _vbs_dump_module
from vbsdecode._decode_types import _DiskDecodeSummary, _DiskPhaseTimings, _FrameDecodeBlocks, _MergeResult
from vbsdecode.block_decode import DecodedBlock, MatchResult, set_active_checksum_mode
from vbsdecode.constants import HEADERSYNC0, SECTORS_PER_TRACK
from vbsdecode.extended_adf import DEFAULT_TRACK_COUNT, EXTENDED_ADF_STANDARD_TRACK_TYPE, build_vbs_track_bytes
from vbsdecode.floppy_restore import DecodedSector
from vbsdecode.png_input import FrameSource
from vbsdecode.vbs_dump import VbsDiskDump, VbsTrackDump, load_vbs_dump, write_vbs_dump


def _decode_analyzed_disk(source, result, output_path, **kwargs):
    return phase1_disk_pipeline._decode_analyzed_disk(
        source=source,
        result=result,
        output_path=output_path,
        options=decode_pipeline._DecodeAnalyzedDiskOptions(**kwargs),
        deps=decode_pipeline._phase1_disk_pipeline_deps(),
    )


def _merge_vbs_to_adf(input_paths, **kwargs):
    return decode_pipeline._merge_vbs_to_adf(
        input_paths,
        options=decode_pipeline._MergeToAdfOptions(**kwargs),
    )


def test_decode_analyzed_disk_writes_extended_adf_standard_track_for_eadf_std(monkeypatch, tmp_path: Path):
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
    raw_track = bytes([0xA5, 0x5A]) * (94 * 64) + b"\x11\x22\x33\x44"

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
            raw_track=raw_track,
            present_blocks=(5,),
            missing_blocks=tuple(range(94)),
            repair_report=None,
            selected_blocks=None,
        )

    track_nrs = iter((0,))

    def fake_decode_track_sectors(_raw_track_bytes, **_kwargs):
        track_nr = next(track_nrs, 0)
        return tuple(
            DecodedSector(sector_nr=index, track_nr=track_nr, payload=b"P" * 512, checksum_ok=True)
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
        output_format="eadf:std",
    )

    assert summary.output_path == tmp_path / "out.extended [b 11-1759].adf"
    image = summary.output_path.read_bytes()
    header_size = 8 + 4 + DEFAULT_TRACK_COUNT * 12
    track_entry_offset = 12
    expected_track_bytes = b"P" * (11 * 512)
    assert image[:8] == b"UAE-1ADF"
    assert image[track_entry_offset + 3] == EXTENDED_ADF_STANDARD_TRACK_TYPE
    assert image[track_entry_offset + 4 : track_entry_offset + 8] == len(expected_track_bytes).to_bytes(4, "big")
    assert image[track_entry_offset + 8 : track_entry_offset + 12] == (len(expected_track_bytes) * 8).to_bytes(4, "big")
    assert image[header_size : header_size + len(expected_track_bytes)] == expected_track_bytes


def test_decode_analyzed_disk_writes_extended_adf_raw_track_for_eadf_ext(monkeypatch, tmp_path: Path):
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
    raw_track = bytes([0xA5, 0x5A]) * (94 * 64) + b"\x11\x22\x33\x44"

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
            raw_track=raw_track,
            present_blocks=(5,),
            missing_blocks=tuple(range(94)),
            repair_report=None,
            selected_blocks=None,
        )

    track_nrs = iter((0,))

    def fake_decode_track_sectors(_raw_track_bytes, **_kwargs):
        track_nr = next(track_nrs, 0)
        return tuple(
            DecodedSector(sector_nr=index, track_nr=track_nr, payload=b"P" * 512, checksum_ok=True)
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
        output_format="eadf:ext",
    )

    assert summary.output_path == tmp_path / "out.extended [b 11-1759].adf"
    image = summary.output_path.read_bytes()
    header_size = 8 + 4 + DEFAULT_TRACK_COUNT * 12
    track_entry_offset = 12
    expected_track_bytes = build_vbs_track_bytes(raw_track)
    assert image[track_entry_offset + 3] == 1
    assert image[track_entry_offset + 4 : track_entry_offset + 8] == len(expected_track_bytes).to_bytes(4, "big")
    assert image[track_entry_offset + 8 : track_entry_offset + 12] == (len(expected_track_bytes) * 8).to_bytes(4, "big")
    assert image[header_size : header_size + len(expected_track_bytes)] == expected_track_bytes


@pytest.mark.parametrize(
    ("output_format", "expected_track_type"),
    (("eadf:std", EXTENDED_ADF_STANDARD_TRACK_TYPE), ("eadf:ext", 1)),
)
def test_merge_vbss_writes_extended_adf(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    output_format: str,
    expected_track_type: int,
) -> None:
    raw_track = bytes([0xA5, 0x5A]) * (94 * 64) + b"\x11\x22\x33\x44"
    sector_payload = b"P" * 512
    track_dump = VbsTrackDump(
        source_track_index=0,
        start_frame=10,
        track_nr=0,
        present_block_count=94,
        missing_block_count=0,
        selected_bad_checksum=0,
        selected_sum_checksum=94,
        selected_crc8_checksum=0,
        blocks=(),
    )
    dump = VbsDiskDump(
        label="Extended Disk",
        source_path="capture.avi",
        first_data_frame=10,
        detected_vbs_version="2.0",
        invocation={"vbs_mode": "sum"},
        tracks=(track_dump,),
    )
    vbss_path = tmp_path / "extended.vbss"
    write_vbs_dump(vbss_path, dump)

    merged_track = SimpleNamespace(
        group_key=0,
        track_nr=0,
        raw_track=raw_track,
        present_block_count=94,
        missing_block_count=0,
        selected_bad_checksum=0,
        selected_sum_checksum=94,
        selected_crc8_checksum=0,
        candidate_count=94,
        sectors=tuple(
            DecodedSector(sector_nr=index, track_nr=0, payload=sector_payload, checksum_ok=True) for index in range(11)
        ),
        repair_report=None,
        candidate_blocks=None,
        selected_blocks=None,
    )

    monkeypatch.setattr(_vbs_merge_module, "merge_vbs_dumps", lambda dumps, **kwargs: (merged_track,))

    summary = _merge_vbs_to_adf(
        (vbss_path,),
        output_path=tmp_path / "merged.adf",
        verify_amiga_dos=False,
        repair=False,
        desperate_repair=False,
        dry_run=False,
        vbs_mode="sum",
        output_format=output_format,
    )

    assert summary.output_path == tmp_path / "merged.extended [b 11-1759].adf"
    image = summary.output_path.read_bytes()
    header_size = 12 + DEFAULT_TRACK_COUNT * 12
    track_entry = image[12:24]
    expected_track_bytes = sector_payload * 11 if output_format == "eadf:std" else build_vbs_track_bytes(raw_track)
    assert image[:8] == b"UAE-1ADF"
    assert image[10:12] == DEFAULT_TRACK_COUNT.to_bytes(2, "big")
    assert track_entry[3] == expected_track_type
    assert track_entry[4:8] == len(expected_track_bytes).to_bytes(4, "big")
    assert track_entry[8:12] == (len(expected_track_bytes) * 8).to_bytes(4, "big")
    assert image[header_size : header_size + len(expected_track_bytes)] == expected_track_bytes


def test_decode_analyzed_disk_writes_vbs_dump(monkeypatch, tmp_path: Path):
    @dataclass
    class FakeLoadedFrame:
        bitplane: object

    input_path = tmp_path / "capture.avi"
    input_path.write_bytes(b"stub")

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
            raw_track=b"\xff" * (94 * 128 + 4),
            present_blocks=(5,),
            missing_blocks=tuple(range(1, 94)),
            repair_report=None,
            selected_blocks=None,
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

    result = SimpleNamespace(
        data_decode=SimpleNamespace(
            start_frame=10,
            bbox=(16, 15, 720, 559),
            to_analysis_bbox=lambda: (16, 15, 720, 559),
            row_offset=0,
            anchor_xs=(42, 218, 394, 570),
        ),
        header=SimpleNamespace(parsed=SimpleNamespace(name="Test Disk")),
    )
    output_path = tmp_path / "001 - Test Disk.adf"

    summary = _decode_analyzed_disk(
        source=FakeSource(),
        result=result,
        output_path=output_path,
        tracks=1,
        verbose=False,
        very_verbose=False,
        start_time=0.0,
        show_timestamps=False,
        dry_run=False,
        input_path=input_path,
        invocation_options={},
    )

    assert summary.vbs_dump_path == tmp_path / "vbss" / "001 - Test Disk.vbss"
    dump = load_vbs_dump(summary.vbs_dump_path)
    assert dump.label == "Test Disk"
    assert dump.backup_label == "Test Disk"
    # The dump is rewritten after Phase 2 with its sector verdicts, so the resolved label is set.
    assert dump.resolved_label == "Test Disk"
    assert dump.phase2_result == {
        "bad_sectors": [],
        "mfm_bad_sectors": [],
        "dos_bad_sectors": [],
        "bad_unused_sectors": [],
        "unconfirmed_sectors": [],
        "missing_sectors": [[track, sector] for track in range(1, 160) for sector in range(11)],
    }
    assert dump.report_metadata == summary.report_metadata
    assert dump.report_metadata["start"]["frame"] == 10
    assert dump.report_metadata["end"]["frame"] == summary.last_frame
    assert dump.report_metadata["sampling_time_seconds"] >= 0
    assert dump.report_metadata["assembling_time_seconds"] >= 0
    assert dump.report_metadata["restore_time_seconds"] == pytest.approx(
        dump.report_metadata["sampling_time_seconds"] + dump.report_metadata["assembling_time_seconds"]
    )
    assert dump.invocation == {}
    assert len(dump.tracks) == 1
    assert dump.tracks[0].track_nr == 0
    assert dump.tracks[0].blocks == (block,) * 18


def test_decode_analyzed_disk_rewrites_vbs_dump_with_final_disk_label(monkeypatch, tmp_path: Path):
    @dataclass
    class FakeLoadedFrame:
        bitplane: object

    input_path = tmp_path / "capture.avi"
    input_path.write_bytes(b"stub")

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
            raw_track=b"\xff" * (94 * 128 + 4),
            present_blocks=(5,),
            missing_blocks=tuple(range(1, 94)),
            repair_report=None,
            selected_blocks=None,
        )

    def fake_decode_track_sectors(raw_track, **_kwargs):
        return tuple(
            DecodedSector(sector_nr=index, track_nr=0, payload=b"\x00" * 512, checksum_ok=True) for index in range(11)
        )

    def fake_merge_vbs_to_adf(*args, options, **kwargs):
        return _DiskDecodeSummary(
            output_path=options.output_path,
            label="Recovered Disk",
            first_data_frame=10,
            last_frame=10,
            correct_tracks=1,
            bad_tracks=0,
            correct_sectors=11,
            bad_sectors=0,
            total_time=0.0,
            phase_timings=_DiskPhaseTimings(track_count=1),
        )

    monkeypatch.setattr(_track_decode_module, "decode_frame_blocks", fake_decode_frame_blocks)
    monkeypatch.setattr(_floppy_restore_module, "assemble_track_from_blocks", fake_assemble_track_from_blocks)
    monkeypatch.setattr(_vbs_merge_module, "assemble_track_from_blocks", fake_assemble_track_from_blocks)
    monkeypatch.setattr(_floppy_restore_module, "decode_track_sectors", fake_decode_track_sectors)
    monkeypatch.setattr(_vbs_merge_module, "decode_track_sectors", fake_decode_track_sectors)
    monkeypatch.setattr(_floppy_restore_module, "select_best_track_blocks", lambda blocks, **_kwargs: (block,))
    monkeypatch.setattr(_vbs_merge_module, "select_best_track_blocks", lambda blocks, **_kwargs: (block,))
    monkeypatch.setattr(decode_pipeline, "_merge_vbs_to_adf", fake_merge_vbs_to_adf)

    result = SimpleNamespace(
        data_decode=SimpleNamespace(
            start_frame=10,
            bbox=(16, 15, 720, 559),
            to_analysis_bbox=lambda: (16, 15, 720, 559),
            row_offset=0,
            anchor_xs=(42, 218, 394, 570),
        ),
        header=SimpleNamespace(parsed=SimpleNamespace(name="   ")),
    )

    summary = _decode_analyzed_disk(
        source=FakeSource(),
        result=result,
        output_path=tmp_path / "001 - Unknown.adf",
        tracks=1,
        verbose=False,
        very_verbose=False,
        start_time=0.0,
        show_timestamps=False,
        dry_run=False,
        input_path=input_path,
        invocation_options={},
    )

    assert summary.label == "Recovered Disk"
    assert summary.vbs_dump_path == tmp_path / "vbss" / "001 - Recovered Disk.vbss"
    dump = load_vbs_dump(summary.vbs_dump_path)
    assert dump.label == "Unknown"
    assert dump.backup_label == "Unknown"
    assert dump.resolved_label == "Recovered Disk"
    assert not (tmp_path / "vbss" / "001 - Unknown.vbss").exists()


def test_decode_analyzed_disk_rewrites_vbs_dump_with_identified_disk_label(monkeypatch, tmp_path: Path):
    @dataclass
    class FakeLoadedFrame:
        bitplane: object

    input_path = tmp_path / "capture.avi"
    input_path.write_bytes(b"stub")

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
            raw_track=b"\xff" * (94 * 128 + 4),
            present_blocks=(5,),
            missing_blocks=tuple(range(1, 94)),
            repair_report=None,
            selected_blocks=None,
        )

    def fake_decode_track_sectors(raw_track, **_kwargs):
        return tuple(
            DecodedSector(sector_nr=index, track_nr=0, payload=b"\x00" * 512, checksum_ok=True) for index in range(11)
        )

    def fake_merge_vbs_to_adf(*args, options, **kwargs):
        return _MergeResult(
            output_path=options.output_path,
            label="Project-X (1992)(Team 17)(Disk 1 of 4)[cr SR]",
            correct_tracks=1,
            bad_tracks=0,
            correct_sectors=11,
            bad_sectors=0,
            disk_identification={
                "md5": "deadbeefdeadbeefdeadbeefdeadbeef",
                "match_count": 1,
                "matches": [
                    {
                        "game_name": "Project-X (1992)(Team 17)(Disk 1 of 4)[cr SR]",
                        "rom_name": "project-x.adf",
                        "source_dat": "sample.dat",
                    }
                ],
                "tosec": {
                    "match_count": 1,
                    "matches": [
                        {
                            "game_name": "Project-X (1992)(Team 17)(Disk 1 of 4)[cr SR]",
                            "rom_name": "project-x.adf",
                            "source_dat": "sample.dat",
                        }
                    ],
                },
                "selected_source": "tosec",
                "selected_label": "Project-X (1992)(Team 17)(Disk 1 of 4)[cr SR]",
            },
        )

    monkeypatch.setattr(_track_decode_module, "decode_frame_blocks", fake_decode_frame_blocks)
    monkeypatch.setattr(_floppy_restore_module, "assemble_track_from_blocks", fake_assemble_track_from_blocks)
    monkeypatch.setattr(_vbs_merge_module, "assemble_track_from_blocks", fake_assemble_track_from_blocks)
    monkeypatch.setattr(_floppy_restore_module, "select_best_track_blocks", lambda blocks, **_kwargs: (block,))
    monkeypatch.setattr(_vbs_merge_module, "select_best_track_blocks", lambda blocks, **_kwargs: (block,))
    monkeypatch.setattr(decode_pipeline, "_merge_vbs_to_adf", fake_merge_vbs_to_adf)

    result = SimpleNamespace(
        data_decode=SimpleNamespace(
            start_frame=10,
            bbox=(16, 15, 720, 559),
            to_analysis_bbox=lambda: (16, 15, 720, 559),
            row_offset=0,
            anchor_xs=(42, 218, 394, 570),
        ),
        header=SimpleNamespace(parsed=SimpleNamespace(name="Unknown Disk")),
    )

    summary = _decode_analyzed_disk(
        source=FakeSource(),
        result=result,
        output_path=tmp_path / "001 - Unknown Disk.adf",
        tracks=1,
        verbose=False,
        very_verbose=False,
        start_time=0.0,
        show_timestamps=False,
        dry_run=False,
        input_path=input_path,
        invocation_options={},
        identify_disk=True,
    )

    assert summary.label == "Project-X (1992)(Team 17)(Disk 1 of 4)[cr SR]"
    assert summary.vbs_dump_path == tmp_path / "vbss" / "001 - Project-X (1992)(Team 17)(Disk 1 of 4)[cr SR].vbss"
    dump = load_vbs_dump(summary.vbs_dump_path)
    assert dump.label == "Unknown Disk"
    assert dump.backup_label == "Unknown Disk"
    assert dump.resolved_label == "Project-X (1992)(Team 17)(Disk 1 of 4)[cr SR]"
    assert not (tmp_path / "vbss" / "001 - Unknown Disk.vbss").exists()


def test_decode_analyzed_disk_dry_run_uses_resolved_vbs_dump_label(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    input_path = tmp_path / "capture.avi"
    input_path.write_bytes(b"stub")

    class FakeSource(FrameSource):
        video_dir = tmp_path

        def has_frame(self, n: int) -> bool:
            return n == 10

        def load_gray(self, n: int) -> np.ndarray:
            return np.zeros((1, 1), dtype=np.uint8)

        def label(self, n: int) -> str:
            return f"frame{n:04d}"

    block = DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 0),
        checksum=MatchResult(0, 0),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(0, 0),
        data=bytes(64),
    )

    def fake_decode_frame_blocks(**kwargs):
        frame_number = kwargs["frame_number"]
        return [
            _FrameDecodeBlocks(
                frame_number=frame_number,
                start_index=0,
                blocks=(block,),
                empty_slot_indices=(),
                frame_top=0,
                slot_errors=(),
                tail_probe=None,
            )
        ]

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
            raw_track=b"\xff" * (94 * 128 + 4),
            present_blocks=(5,),
            missing_blocks=tuple(range(1, 94)),
            repair_report=None,
            selected_blocks=None,
        )

    def fake_decode_track_sectors(raw_track, **_kwargs):
        return tuple(
            DecodedSector(sector_nr=index, track_nr=0, payload=b"\x00" * 512, checksum_ok=True) for index in range(11)
        )

    def fake_merge_vbs_to_adf(*args, options, **kwargs):
        return _DiskDecodeSummary(
            output_path=options.output_path,
            label="PPProgram",
            first_data_frame=10,
            last_frame=10,
            correct_tracks=1,
            bad_tracks=0,
            correct_sectors=11,
            bad_sectors=331,
            total_time=0.0,
            phase_timings=_DiskPhaseTimings(track_count=1),
        )

    monkeypatch.setattr(_track_decode_module, "decode_frame_blocks", fake_decode_frame_blocks)
    monkeypatch.setattr(_floppy_restore_module, "assemble_track_from_blocks", fake_assemble_track_from_blocks)
    monkeypatch.setattr(_vbs_merge_module, "assemble_track_from_blocks", fake_assemble_track_from_blocks)
    monkeypatch.setattr(_floppy_restore_module, "decode_track_sectors", fake_decode_track_sectors)
    monkeypatch.setattr(_vbs_merge_module, "decode_track_sectors", fake_decode_track_sectors)
    monkeypatch.setattr(_floppy_restore_module, "select_best_track_blocks", lambda blocks, **_kwargs: (block,))
    monkeypatch.setattr(_vbs_merge_module, "select_best_track_blocks", lambda blocks, **_kwargs: (block,))
    monkeypatch.setattr(decode_pipeline, "_merge_vbs_to_adf", fake_merge_vbs_to_adf)

    result = SimpleNamespace(
        data_decode=SimpleNamespace(
            start_frame=10,
            bbox=(16, 15, 720, 559),
            to_analysis_bbox=lambda: (16, 15, 720, 559),
            row_offset=0,
            anchor_xs=(42, 218, 394, 570),
        ),
        header=SimpleNamespace(parsed=SimpleNamespace(name="   ")),
    )

    summary = _decode_analyzed_disk(
        source=FakeSource(),
        result=result,
        output_path=tmp_path / "001 - Unknown.adf",
        tracks=1,
        verbose=False,
        very_verbose=False,
        start_time=0.0,
        show_timestamps=False,
        dry_run=True,
        input_path=input_path,
        invocation_options={},
    )

    captured = capsys.readouterr().out

    assert summary.label == "PPProgram"
    assert summary.vbs_dump_path == tmp_path / "vbss" / "001 - PPProgram.vbss"
    assert str(tmp_path / "vbss" / "001 - PPProgram.vbss") in captured
    assert str(tmp_path / "vbss" / "001 - Unknown.vbss") not in captured


def test_decode_analyzed_disk_forwards_repair_blocks_to_phase2_merge(monkeypatch, tmp_path: Path):
    input_path = tmp_path / "capture.avi"
    input_path.write_bytes(b"stub")

    class FakeSource(FrameSource):
        video_dir = tmp_path

        def has_frame(self, n: int) -> bool:
            return n == 10

        def load_gray(self, n: int) -> np.ndarray:
            return np.zeros((1, 1), dtype=np.uint8)

        def label(self, n: int) -> str:
            return f"frame{n:04d}"

    block = DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 0),
        checksum=MatchResult(0, 0),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(0, 0),
        data=bytes(64),
    )

    def fake_decode_frame_blocks(**kwargs):
        frame_number = kwargs["frame_number"]
        return [
            _FrameDecodeBlocks(
                frame_number=frame_number,
                start_index=0,
                blocks=(block,),
                empty_slot_indices=(),
                frame_top=0,
                slot_errors=(),
                tail_probe=None,
            )
        ]

    def fake_assemble_track_from_blocks(
        blocks,
        *,
        repair: bool = True,
        desperate_repair: bool = False,
        repair_progress_prefix: str = "",
        quiet_repair: bool = False,
        repair_blocks=None,
        **_kwargs,
    ):
        return SimpleNamespace(
            raw_track=b"\xff" * (94 * 128 + 4),
            present_blocks=(5,),
            missing_blocks=tuple(range(1, 94)),
            repair_report=None,
            selected_blocks=None,
        )

    captured: dict[str, object] = {}

    def fake_merge_vbs_to_adf(*args, options, **kwargs):
        captured["repair_blocks"] = options.repair_blocks
        return _DiskDecodeSummary(
            output_path=options.output_path,
            label="Recovered Disk",
            first_data_frame=10,
            last_frame=10,
            correct_tracks=1,
            bad_tracks=0,
            correct_sectors=11,
            bad_sectors=0,
            total_time=0.0,
            phase_timings=_DiskPhaseTimings(track_count=1),
        )

    monkeypatch.setattr(_track_decode_module, "_decode_track_blocks_from_frames", fake_decode_frame_blocks)
    monkeypatch.setattr(_floppy_restore_module, "assemble_track_from_blocks", fake_assemble_track_from_blocks)
    monkeypatch.setattr(_vbs_merge_module, "assemble_track_from_blocks", fake_assemble_track_from_blocks)
    monkeypatch.setattr(
        _floppy_restore_module,
        "decode_track_sectors",
        lambda raw_track, **_kwargs: tuple(
            DecodedSector(sector_nr=index, track_nr=0, payload=b"\x00" * 512, checksum_ok=True) for index in range(11)
        ),
    )
    monkeypatch.setattr(
        _vbs_merge_module,
        "decode_track_sectors",
        lambda raw_track, **_kwargs: tuple(
            DecodedSector(sector_nr=index, track_nr=0, payload=b"\x00" * 512, checksum_ok=True) for index in range(11)
        ),
    )
    monkeypatch.setattr(_floppy_restore_module, "select_best_track_blocks", lambda blocks, **_kwargs: (block,))
    monkeypatch.setattr(_vbs_merge_module, "select_best_track_blocks", lambda blocks, **_kwargs: (block,))
    monkeypatch.setattr(decode_pipeline, "_merge_vbs_to_adf", fake_merge_vbs_to_adf)

    result = SimpleNamespace(
        data_decode=SimpleNamespace(
            start_frame=10,
            bbox=(16, 15, 720, 559),
            to_analysis_bbox=lambda: (16, 15, 720, 559),
            row_offset=0,
            anchor_xs=(42, 218, 394, 570),
        ),
        header=SimpleNamespace(parsed=SimpleNamespace(name="Recovered Disk")),
    )

    _decode_analyzed_disk(
        source=FakeSource(),
        result=result,
        output_path=tmp_path / "001 - Recovered Disk.adf",
        tracks=1,
        verbose=False,
        very_verbose=False,
        start_time=0.0,
        show_timestamps=False,
        dry_run=True,
        input_path=input_path,
        invocation_options={},
        repair_blocks=(),
    )

    assert captured["repair_blocks"] == ()


def test_decode_analyzed_disk_locks_auto_checksum_mode_after_first_track(monkeypatch, tmp_path: Path):
    class FakeSource(FrameSource):
        video_dir = tmp_path

        def has_frame(self, n: int) -> bool:
            return 10 <= n <= 45

        def load_gray(self, n: int) -> np.ndarray:
            return np.zeros((1, 1), dtype=np.uint8)

        def label(self, n: int) -> str:
            return f"frame{n:04d}"

    def make_block(block_number: int, *, mode: str, fill: int) -> DecodedBlock:
        data = bytes([fill]) * 64
        block_high = (block_number >> 8) & 0xFF
        block_low = block_number & 0xFF
        probe = DecodedBlock(
            header_sync=MatchResult(HEADERSYNC0, 0),
            checksum=MatchResult(0, 0),
            block_high=MatchResult(block_high, 0),
            block_low=MatchResult(block_low, 0),
            data=data,
        )
        checksum_value = (
            probe.normalized_computed_checksum if mode == "sum" else probe.normalized_computed_checksum_crc8
        )
        assert probe.normalized_computed_checksum != probe.normalized_computed_checksum_crc8
        return replace(probe, checksum=MatchResult(checksum_value, 0))

    track0_blocks = (
        make_block(0, mode="sum", fill=1),
        make_block(1, mode="sum", fill=2),
        make_block(2, mode="crc8", fill=3),
    )
    track1_blocks = (make_block(3, mode="sum", fill=4),)
    calls_by_track_start: dict[int, int] = {}

    def fake_decode_track_blocks_from_frames(*, start_frame: int, **kwargs):
        track_start = 10 if start_frame < 28 else 28
        repeat_index = calls_by_track_start.get(track_start, 0)
        calls_by_track_start[track_start] = repeat_index + 1
        if repeat_index % 3 != 0:
            return (), (), (), 0.0, 0.0, None
        if track_start == 10:
            return track0_blocks, (), (), 0.0, 0.0, None
        return track1_blocks, (), (), 0.0, 0.0, None

    captured: dict[str, object] = {}

    def fake_merge_vbs_to_adf(input_paths, *, options, **kwargs):
        captured["vbs_mode"] = options.vbs_mode
        captured["track_dumps"] = options._vbs_track_dumps
        captured["disk_dumps"] = options._vbs_disk_dumps
        return _MergeResult(
            output_path=tmp_path / "locked.adf",
            correct_tracks=2,
            bad_tracks=0,
            correct_sectors=22,
            bad_sectors=0,
        )

    monkeypatch.setattr(_track_decode_module, "_decode_track_blocks_from_frames", fake_decode_track_blocks_from_frames)
    monkeypatch.setattr(
        _floppy_restore_module,
        "assemble_track_from_blocks",
        lambda blocks, repair=False, **kwargs: SimpleNamespace(raw_track=b"track"),
    )
    monkeypatch.setattr(_floppy_restore_module, "detect_track_nr_from_raw", lambda raw_track: None)
    monkeypatch.setattr(decode_pipeline, "_merge_vbs_to_adf", fake_merge_vbs_to_adf)

    result = SimpleNamespace(
        data_decode=SimpleNamespace(
            start_frame=10, bbox=(16, 15, 720, 559), to_analysis_bbox=lambda: (16, 15, 720, 559), row_offset=0
        ),
        header=SimpleNamespace(parsed=SimpleNamespace(name="Checksum Disk")),
        top_white_marker_shift=0,
    )

    try:
        summary = _decode_analyzed_disk(
            source=FakeSource(),
            result=result,
            output_path=tmp_path / "locked.adf",
            tracks=2,
            start_time=0.0,
            show_timestamps=False,
            dry_run=True,
            vbs_mode="auto",
        )

        track_dumps = captured["track_dumps"]
        assert captured["vbs_mode"] == "sum"
        assert calls_by_track_start[10] == 6
        assert len(track_dumps) == 2
        assert captured["disk_dumps"] is not None
        assert len(captured["disk_dumps"]) == 1
        assert captured["disk_dumps"][0].detected_vbs_version == "2.0"
        assert captured["disk_dumps"][0].tracks == track_dumps
        assert track_dumps[0].selected_bad_checksum == 1
        assert track_dumps[0].selected_sum_checksum == 2
        assert track_dumps[0].selected_crc8_checksum == 1
        assert track_dumps[1].selected_bad_checksum == 0
        assert summary.detected_vbs_version == "2.0"
    finally:
        set_active_checksum_mode("auto")


def test_merge_vbs_to_adf_locks_auto_checksum_mode_from_first_dump_track(monkeypatch, tmp_path: Path):
    def make_block(block_number: int, *, mode: str, fill: int) -> DecodedBlock:
        data = bytes([fill]) * 64
        block_high = (block_number >> 8) & 0xFF
        block_low = block_number & 0xFF
        probe = DecodedBlock(
            header_sync=MatchResult(HEADERSYNC0, 0),
            checksum=MatchResult(0, 0),
            block_high=MatchResult(block_high, 0),
            block_low=MatchResult(block_low, 0),
            data=data,
        )
        checksum_value = (
            probe.normalized_computed_checksum if mode == "sum" else probe.normalized_computed_checksum_crc8
        )
        assert probe.normalized_computed_checksum != probe.normalized_computed_checksum_crc8
        return replace(probe, checksum=MatchResult(checksum_value, 0))

    dump = VbsDiskDump(
        label="Checksum Disk",
        source_path="capture.avi",
        first_data_frame=10,
        detected_vbs_version="unknown",
        invocation=None,
        tracks=(
            VbsTrackDump(
                source_track_index=0,
                start_frame=10,
                track_nr=0,
                present_block_count=3,
                missing_block_count=91,
                selected_bad_checksum=0,
                selected_sum_checksum=2,
                selected_crc8_checksum=1,
                blocks=(
                    make_block(0, mode="sum", fill=1),
                    make_block(1, mode="sum", fill=2),
                    make_block(2, mode="crc8", fill=3),
                ),
            ),
        ),
    )

    merge_state: dict[str, object] = {}

    def fake_load_vbs_dump(path: Path) -> VbsDiskDump:
        return dump

    def fake_merge_vbs_dumps(dumps, **kwargs):
        merge_state["active_sum_matches"] = [block.normalized_checksum_matches for block in dump.tracks[0].blocks]
        return (
            SimpleNamespace(
                group_key=0,
                track_nr=0,
                raw_track=b"\xff" * (94 * 128 + 4),
                present_block_count=2,
                missing_block_count=92,
                selected_bad_checksum=1,
                selected_sum_checksum=2,
                selected_crc8_checksum=0,
                candidate_count=3,
                sectors=tuple(
                    DecodedSector(sector_nr=index, track_nr=0, payload=b"\x00" * 512, checksum_ok=True)
                    for index in range(11)
                ),
                repair_report=None,
                candidate_blocks=None,
                selected_blocks=None,
            ),
        )

    monkeypatch.setattr(_vbs_dump_module, "load_vbs_dump", fake_load_vbs_dump)
    monkeypatch.setattr(_vbs_merge_module, "merge_vbs_dumps", fake_merge_vbs_dumps)

    try:
        summary = _merge_vbs_to_adf(
            (tmp_path / "checksum.vbss",),
            output_path=tmp_path / "merged.adf",
            verify_amiga_dos=False,
            repair=True,
            desperate_repair=False,
            dry_run=True,
            vbs_mode="auto",
        )

        assert merge_state["active_sum_matches"] == [True, True, False]
        assert summary.correct_tracks == 1
        assert summary.bad_tracks == 0
    finally:
        set_active_checksum_mode("auto")


def test_merge_vbs_to_adf_uses_stored_vbs_mode_from_dump_invocation(monkeypatch, tmp_path: Path):
    def make_block(block_number: int, *, mode: str, fill: int) -> DecodedBlock:
        data = bytes([fill]) * 64
        block_high = (block_number >> 8) & 0xFF
        block_low = block_number & 0xFF
        probe = DecodedBlock(
            header_sync=MatchResult(HEADERSYNC0, 0),
            checksum=MatchResult(0, 0),
            block_high=MatchResult(block_high, 0),
            block_low=MatchResult(block_low, 0),
            data=data,
        )
        checksum_value = (
            probe.normalized_computed_checksum if mode == "sum" else probe.normalized_computed_checksum_crc8
        )
        return replace(probe, checksum=MatchResult(checksum_value, 0))

    dump = VbsDiskDump(
        label="Checksum Disk",
        source_path="capture.avi",
        first_data_frame=10,
        detected_vbs_version="2.0",
        invocation={"vbs_mode": "crc8"},
        tracks=(
            VbsTrackDump(
                source_track_index=0,
                start_frame=10,
                track_nr=0,
                present_block_count=3,
                missing_block_count=91,
                selected_bad_checksum=0,
                selected_sum_checksum=2,
                selected_crc8_checksum=1,
                blocks=(
                    make_block(0, mode="sum", fill=1),
                    make_block(1, mode="sum", fill=2),
                    make_block(2, mode="crc8", fill=3),
                ),
            ),
        ),
    )

    merge_state: dict[str, object] = {}

    monkeypatch.setattr(_vbs_dump_module, "load_vbs_dump", lambda path: dump)

    def fake_merge_vbs_dumps(dumps, **kwargs):
        merge_state["active_crc8_matches"] = [block.normalized_checksum_matches for block in dump.tracks[0].blocks]
        return (
            SimpleNamespace(
                group_key=0,
                track_nr=0,
                raw_track=b"\xff" * (94 * 128 + 4),
                present_block_count=1,
                missing_block_count=93,
                selected_bad_checksum=2,
                selected_sum_checksum=0,
                selected_crc8_checksum=1,
                candidate_count=3,
                sectors=tuple(
                    DecodedSector(sector_nr=index, track_nr=0, payload=b"\x00" * 512, checksum_ok=True)
                    for index in range(11)
                ),
                repair_report=None,
                candidate_blocks=None,
                selected_blocks=None,
            ),
        )

    monkeypatch.setattr(_vbs_merge_module, "merge_vbs_dumps", fake_merge_vbs_dumps)

    try:
        summary = _merge_vbs_to_adf(
            (tmp_path / "checksum.vbss",),
            output_path=tmp_path / "merged.adf",
            verify_amiga_dos=False,
            repair=True,
            desperate_repair=False,
            dry_run=True,
            vbs_mode="auto",
        )

        assert merge_state["active_crc8_matches"] == [False, False, True]
        assert summary.correct_tracks == 1
        assert summary.bad_tracks == 0
    finally:
        set_active_checksum_mode("auto")


def test_merge_vbs_to_adf_fills_missing_tracks_with_bad_sector_marker(
    monkeypatch,
    tmp_path: Path,
) -> None:
    track_dump = VbsTrackDump(
        source_track_index=0,
        start_frame=100,
        track_nr=0,
        present_block_count=94,
        missing_block_count=0,
        selected_bad_checksum=0,
        selected_sum_checksum=0,
        selected_crc8_checksum=0,
        blocks=(),
    )
    sector_payload = b"A" * 512
    merged_track = SimpleNamespace(
        group_key=0,
        track_nr=0,
        raw_track=b"\xff" * (94 * 128 + 4),
        present_block_count=94,
        missing_block_count=0,
        selected_bad_checksum=0,
        selected_sum_checksum=0,
        selected_crc8_checksum=0,
        candidate_count=94,
        sectors=tuple(
            DecodedSector(sector_nr=index, track_nr=0, payload=sector_payload, checksum_ok=True)
            for index in range(SECTORS_PER_TRACK)
        ),
        repair_report=None,
        candidate_blocks=None,
        selected_blocks=None,
    )

    monkeypatch.setattr(_vbs_merge_module, "merge_vbs_dumps", lambda dumps, **kwargs: (merged_track,))

    summary = _merge_vbs_to_adf(
        (),
        output_path=tmp_path / "marker.adf",
        verify_amiga_dos=False,
        repair=False,
        desperate_repair=False,
        dry_run=False,
        vbs_mode="sum",
        _vbs_track_dumps=(track_dump,),
        _disk_label="Test Disk",
    )

    adf_bytes = summary.output_path.read_bytes()
    track_size = SECTORS_PER_TRACK * 512
    expected_present_track = sector_payload * SECTORS_PER_TRACK
    marker = b"-=[BAD SECTOR]=-"
    expected_missing_track = (marker * ((track_size + len(marker) - 1) // len(marker)))[:track_size]

    assert adf_bytes[:track_size] == expected_present_track
    assert adf_bytes[track_size : track_size * 2] == expected_missing_track


def test_decode_analyzed_disk_dry_run_does_not_write_output(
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
            DecodedSector(sector_nr=index, track_nr=track_nr, payload=b"A" * 512, checksum_ok=True)
            for index in range(11)
        )

    monkeypatch.setattr(_track_decode_module, "decode_frame_blocks", fake_decode_frame_blocks)
    monkeypatch.setattr(_floppy_restore_module, "assemble_track_from_blocks", fake_assemble_track_from_blocks)
    monkeypatch.setattr(_vbs_merge_module, "assemble_track_from_blocks", fake_assemble_track_from_blocks)
    monkeypatch.setattr(_floppy_restore_module, "decode_track_sectors", fake_decode_track_sectors)
    monkeypatch.setattr(_vbs_merge_module, "decode_track_sectors", fake_decode_track_sectors)
    monkeypatch.setattr(_floppy_restore_module, "select_best_track_blocks", lambda blocks, **_kwargs: (block,))
    monkeypatch.setattr(_vbs_merge_module, "select_best_track_blocks", lambda blocks, **_kwargs: (block,))
    monkeypatch.setattr(
        decode_pipeline,
        "_print_disk_summary_hints",
        lambda summaries, stream=None: print("  Hints:", file=stream),
    )

    result = SimpleNamespace(
        data_decode=SimpleNamespace(
            start_frame=10, bbox=(16, 15, 720, 559), to_analysis_bbox=lambda: (16, 15, 720, 559), row_offset=0
        ),
        header=SimpleNamespace(parsed=SimpleNamespace(name="Test Disk")),
    )
    output_path = tmp_path / "out.adf"
    input_path = tmp_path / "capture.avi"

    summary = _decode_analyzed_disk(
        source=FakeSource(),
        result=result,
        output_path=output_path,
        tracks=1,
        verbose=False,
        very_verbose=False,
        start_time=0.0,
        show_timestamps=False,
        dry_run=True,
        input_path=input_path,
    )

    assert summary.output_path == tmp_path / "out [b 11-1759].adf"
    assert not output_path.exists()
    captured = capsys.readouterr().out
    assert "Dry run: would save ADF to" in captured
    assert "Dry run: would save VBS dump to" in captured
    assert "Hints:" not in captured


def test_problem_sector_suffix_tag_lists_up_to_fifteen_bad_sectors() -> None:
    suffix = ambiguity_outputs._problem_sector_suffix_tag(
        all_bad_sectors=(
            (0, 0),
            (0, 1),
            (0, 2),
            (0, 3),
            (0, 4),
            (0, 5),
            (0, 6),
            (0, 7),
            (1, 0),
            (1, 1),
            (1, 2),
            (1, 3),
            (1, 4),
            (1, 5),
            (1, 6),
        ),
        missing_track_nrs=(),
        interrupted=False,
        compact_suffix=False,
    )

    assert suffix == " [b 0-7,11-17]"


def test_problem_sector_suffix_tag_compresses_single_contiguous_range() -> None:
    suffix = ambiguity_outputs._problem_sector_suffix_tag(
        all_bad_sectors=tuple((0, sector_nr) for sector_nr in range(10)),
        missing_track_nrs=(),
        interrupted=False,
        compact_suffix=False,
    )

    assert suffix == " [b 0-9]"


def test_problem_sector_suffix_tag_uses_compact_form_only_after_closing_bracket_or_parenthesis() -> None:
    spaced_suffix = ambiguity_outputs._problem_sector_suffix_tag(
        all_bad_sectors=((0, 0),),
        missing_track_nrs=(),
        interrupted=False,
        compact_suffix=False,
    )
    compact_suffix = ambiguity_outputs._problem_sector_suffix_tag(
        all_bad_sectors=((0, 0),),
        missing_track_nrs=(),
        interrupted=False,
        compact_suffix=True,
    )

    assert f"JAMESPON{spaced_suffix}" == "JAMESPON [b 0]"
    assert f"JAMESPON [94%]{compact_suffix}" == "JAMESPON [94%][b 0]"
