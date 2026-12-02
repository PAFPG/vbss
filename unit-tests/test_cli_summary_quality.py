from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vbsdecode import _cli_decode_pipeline as decode_pipeline
from vbsdecode import _phase1_disk_pipeline as phase1_disk_pipeline
from vbsdecode import _phase1_disk_sampling as _phase1_disk_sampling_module
from vbsdecode import _track_decode as _track_decode_module
from vbsdecode import _vbs_merge as _vbs_merge_module
from vbsdecode import floppy_restore as _floppy_restore_module
from vbsdecode.block_decode import DecodedBlock, MatchResult
from vbsdecode.constants import BLOCKS_PER_TRACK, HEADERSYNC0, SECTORS_PER_TRACK
from vbsdecode.floppy_restore import DecodedSector
from vbsdecode.png_input import FrameSource
from vbsdecode.vbs_dump import VbsTrackDump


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


def test_decode_analyzed_disk_brief_mode_prints_compact_summary(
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
            raw_track=b"\xff" * (94 * 128 + 4), present_blocks=(5,), missing_blocks=tuple(range(93)), repair_report=None
        )

    track_nrs = iter((0, 0))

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
            start_frame=10, bbox=(16, 15, 720, 559), to_analysis_bbox=lambda: (16, 15, 720, 559), row_offset=0
        ),
        header=SimpleNamespace(parsed=SimpleNamespace(name="Test Disk")),
    )

    _decode_analyzed_disk(
        source=FakeSource(),
        result=result,
        output_path=tmp_path / "brief.adf",
        tracks=1,
        verbose=False,
        very_verbose=False,
        start_time=0.0,
        show_timestamps=False,
        brief=True,
    )

    captured = capsys.readouterr().out

    assert "Track 000" not in captured
    assert "Backup partially restored: Test Disk" in captured
    assert "VBS Slots sampled:" in captured
    assert "VBS Blocks:" in captured
    assert "Disk Sectors:" in captured


def test_decode_analyzed_disk_keeps_summary_denominators_stable_when_dos_verification_collapses_track_numbers(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    class FakeSource(FrameSource):
        video_dir = tmp_path

        def has_frame(self, n: int) -> bool:
            return n >= 10

        def load_gray(self, n: int) -> np.ndarray:
            return np.zeros((1, 1), dtype=np.uint8)

        def label(self, n: int) -> str:
            return f"frame{n:04d}"

    bad_block = DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 0),
        checksum=MatchResult(0, 1),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(5, 0),
        data=b"\x00" * 64,
    )

    def fake_decode_track_blocks_from_frames(*args, **kwargs):
        return ((bad_block,), (), (), 0.0, 0.0, None)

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
            present_blocks=(),
            missing_blocks=tuple(range(BLOCKS_PER_TRACK)),
            repair_report=None,
        )

    decode_track_call_count = [0]

    def fake_decode_track_sectors(raw_track, **_kwargs):
        track_nr = decode_track_call_count[0]
        decode_track_call_count[0] += 1
        return tuple(
            DecodedSector(sector_nr=index, track_nr=track_nr, payload=b"\x00" * 512, checksum_ok=False)
            for index in range(SECTORS_PER_TRACK)
        )

    monkeypatch.setattr(_track_decode_module, "_decode_track_blocks_from_frames", fake_decode_track_blocks_from_frames)
    monkeypatch.setattr(_floppy_restore_module, "assemble_track_from_blocks", fake_assemble_track_from_blocks)
    monkeypatch.setattr(_vbs_merge_module, "assemble_track_from_blocks", fake_assemble_track_from_blocks)
    monkeypatch.setattr(_floppy_restore_module, "decode_track_sectors", fake_decode_track_sectors)
    monkeypatch.setattr(_vbs_merge_module, "decode_track_sectors", fake_decode_track_sectors)
    monkeypatch.setattr(_floppy_restore_module, "select_best_track_blocks", lambda blocks, **_kwargs: ())

    result = SimpleNamespace(
        data_decode=SimpleNamespace(
            start_frame=10, bbox=(16, 15, 720, 559), to_analysis_bbox=lambda: (16, 15, 720, 559), row_offset=0
        ),
        header=SimpleNamespace(parsed=SimpleNamespace(name="Broken Disk")),
    )

    summary = _decode_analyzed_disk(
        source=FakeSource(),
        result=result,
        output_path=tmp_path / "broken.adf",
        verify_amiga_dos=True,
        start_time=0.0,
        show_timestamps=False,
        dry_run=True,
    )

    captured = capsys.readouterr().out

    assert summary.correct_tracks == 0
    assert summary.bad_tracks == 160
    assert summary.correct_sectors == 0
    assert summary.bad_sectors == 160 * SECTORS_PER_TRACK
    assert "Backup restored:" in captured
    assert "Disk Sectors:" in captured
    assert "Backup quality:" in captured
    assert (
        captured.index("VBS version detected:")
        < captured.index("Backup quality:")
        < captured.index("VBS Slots sampled:")
    )
    assert "bad VBS Block" not in captured
    assert "Hints:" not in captured
    assert "16000%" not in captured
    assert "-15900%" not in captured
    assert "-550%" not in captured


def test_merge_vbs_to_adf_uses_sampled_vbs_crc_ratio_for_backup_quality(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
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
            DecodedSector(sector_nr=index, track_nr=0, payload=b"\x00" * 512, checksum_ok=True) for index in range(11)
        ),
        repair_report=None,
        candidate_blocks=None,
        selected_blocks=None,
    )

    monkeypatch.setattr(_vbs_merge_module, "merge_vbs_dumps", lambda dumps, **kwargs: (merged_track,))
    monkeypatch.setattr(_phase1_disk_sampling_module, "_phase1_track_crc_stats", lambda blocks: (100, 70, 30, 100))

    _merge_vbs_to_adf(
        (),
        output_path=tmp_path / "quality.adf",
        verify_amiga_dos=False,
        repair=False,
        desperate_repair=False,
        dry_run=True,
        vbs_mode="sum",
        _vbs_track_dumps=(track_dump,),
        _disk_label="Test Disk",
    )

    captured = capsys.readouterr().out

    assert "ADF fingerprint: CRC32 " in captured
    assert ", MD5 " in captured
    assert "ADF CRC32:" not in captured
    assert "ADF MD5:" not in captured
    assert "VBS Slots sampled: 100 decoded, 70 OK, 30 bad CRC" in captured
    assert "Disk Sectors: 11 (0%) correct, 1749 (99%) missing" in captured
    assert "Backup quality: 70%" in captured
    assert "bad VBS Block" not in captured


def test_merge_vbs_to_adf_uses_realistic_sampled_vbs_crc_ratio_for_backup_quality(
    monkeypatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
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
            DecodedSector(
                sector_nr=index,
                track_nr=0,
                payload=(b"X" * 512) if index < 6 else b"\x00" * 512,
                checksum_ok=(index >= 6),
            )
            for index in range(11)
        ),
        repair_report=SimpleNamespace(
            applied_passes=(SimpleNamespace(changed_blocks=((0, "repair"),)),) * 7,
            skipped_slots=(),
        ),
        candidate_blocks=None,
        selected_blocks=None,
    )

    monkeypatch.setattr(_vbs_merge_module, "merge_vbs_dumps", lambda dumps, **kwargs: (merged_track,))
    monkeypatch.setattr(
        _phase1_disk_sampling_module,
        "_phase1_track_crc_stats",
        lambda blocks: (45057, 41907, 3150, 15040),
    )

    _merge_vbs_to_adf(
        (),
        output_path=tmp_path / "quality-realistic.adf",
        verify_amiga_dos=False,
        repair=True,
        desperate_repair=False,
        dry_run=True,
        vbs_mode="sum",
        _vbs_track_dumps=(track_dump,),
        _disk_label="Test Disk",
    )

    captured = capsys.readouterr().out

    assert "VBS Slots sampled: 45057 decoded, 41907 OK, 3150 bad CRC" in captured
    assert "Backup quality: 93%" in captured
    assert "Backup quality: 99%" not in captured
    assert "bad VBS Block" not in captured


def test_merge_vbs_to_adf_prints_hybrid_window_summary(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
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
            DecodedSector(sector_nr=index, track_nr=0, payload=b"\x00" * 512, checksum_ok=True) for index in range(11)
        ),
        repair_report=None,
        candidate_blocks=None,
        selected_blocks=None,
    )

    monkeypatch.setattr(_vbs_merge_module, "merge_vbs_dumps", lambda dumps, **kwargs: (merged_track,))

    _merge_vbs_to_adf(
        (),
        output_path=tmp_path / "hybrid-summary.adf",
        verify_amiga_dos=False,
        repair=False,
        desperate_repair=False,
        dry_run=True,
        vbs_mode="sum",
        verbose=True,
        _vbs_track_dumps=(track_dump,),
        _disk_label="Test Disk",
        _phase1_hybrid_windows=(
            decode_pipeline._HybridWindowReport(
                track_index=114,
                requested_start=9240,
                candidate_start=9240,
                selected_start=9246,
                detected_track_nr=117,
                mix_counts=((114, 4), (117, 4)),
            ),
        ),
    )

    captured = capsys.readouterr().out

    assert "Hybrid track windows: 1" in captured
    assert "src=114 req=9240 cand=9240 -> 9246 rejected" in captured
    assert "mixed T57.0=4, T58.1=4" in captured


def test_decode_analyzed_disk_summary_lists_repaired_blocks(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    class FakeSource(FrameSource):
        video_dir = tmp_path

        def has_frame(self, n: int) -> bool:
            return n >= 10

        def load_gray(self, n: int) -> np.ndarray:
            return np.zeros((1, 1), dtype=np.uint8)

        def label(self, n: int) -> str:
            return f"frame{n:04d}"

    block = DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 0),
        checksum=MatchResult(0, 1),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(5, 0),
        data=b"\x00" * 64,
        repair_actions=("sync",),
    )

    def fake_decode_track_blocks_from_frames(*args, **kwargs):
        return ((block,), (), (), 0.0, 0.0, None)

    def fake_assemble_track_from_blocks(
        blocks,
        *,
        repair: bool = True,
        desperate_repair: bool = False,
        repair_progress_prefix: str = "",
        quiet_repair: bool = False,
        block_selection: str = "vbss",
        repair_budget=None,
        **_kwargs,
    ):
        return SimpleNamespace(
            raw_track=b"\xff" * (94 * 128 + 4),
            present_blocks=(),
            missing_blocks=tuple(range(BLOCKS_PER_TRACK)),
            repair_report=None,
            selected_blocks={},
            candidate_blocks={},
        )

    def fake_decode_track_sectors(raw_track, **_kwargs):
        return tuple(
            DecodedSector(sector_nr=index, track_nr=0, payload=b"\x00" * 512, checksum_ok=False)
            for index in range(SECTORS_PER_TRACK)
        )

    monkeypatch.setattr(_track_decode_module, "_decode_track_blocks_from_frames", fake_decode_track_blocks_from_frames)
    monkeypatch.setattr(_floppy_restore_module, "assemble_track_from_blocks", fake_assemble_track_from_blocks)
    monkeypatch.setattr(_vbs_merge_module, "assemble_track_from_blocks", fake_assemble_track_from_blocks)
    monkeypatch.setattr(_floppy_restore_module, "decode_track_sectors", fake_decode_track_sectors)
    monkeypatch.setattr(_vbs_merge_module, "decode_track_sectors", fake_decode_track_sectors)
    monkeypatch.setattr(_floppy_restore_module, "select_best_track_blocks", lambda blocks, **_kwargs: ())
    monkeypatch.setattr(
        _vbs_merge_module,
        "repaired_block_entries_from_dump",
        lambda dump: (
            _vbs_merge_module.RepairedBlockEntry(
                source_track_index=0,
                track_nr=0,
                frame_number=10,
                slot_index=0,
                block_number=5,
                repair_actions=("sync",),
                selected=False,
            ),
        ),
    )

    result = SimpleNamespace(
        data_decode=SimpleNamespace(
            start_frame=10, bbox=(16, 15, 720, 559), to_analysis_bbox=lambda: (16, 15, 720, 559), row_offset=0
        ),
        header=SimpleNamespace(parsed=SimpleNamespace(name="Repair Disk")),
    )

    _decode_analyzed_disk(
        source=FakeSource(),
        result=result,
        output_path=tmp_path / "repair.adf",
        tracks=1,
        verbose=False,
        very_verbose=False,
        start_time=0.0,
        show_timestamps=False,
        dry_run=True,
    )

    captured = capsys.readouterr().out

    assert "Repaired blocks (1):" not in captured

    _decode_analyzed_disk(
        source=FakeSource(),
        result=result,
        output_path=tmp_path / "repair.adf",
        tracks=1,
        verbose=False,
        very_verbose=True,
        start_time=0.0,
        show_timestamps=False,
        dry_run=True,
    )

    captured = capsys.readouterr().out

    assert "Repaired blocks (1):" in captured
    assert "T00.0 (track 000):" in captured
    assert "frame 10 slot 00 block 005: sync (candidate)" in captured
