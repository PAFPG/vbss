from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from vbsdecode import _cli_decode_pipeline as decode_pipeline
from vbsdecode import _output_paths as _output_paths_module
from vbsdecode import _phase1_disk_pipeline as phase1_disk_pipeline
from vbsdecode import _track_decode as _track_decode_module
from vbsdecode import _vbs_merge as _vbs_merge_module
from vbsdecode import floppy_restore as _floppy_restore_module
from vbsdecode import vbs_dump as _vbs_dump_module
from vbsdecode._decode_types import _FrameDecodeBlocks
from vbsdecode.block_decode import DecodedBlock, MatchResult
from vbsdecode.constants import BLOCKS_PER_TRACK, FRAMES_PER_TRACK, HEADERSYNC0, SECTORS_PER_TRACK, TRACK_REPEAT_COUNT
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


def test_decode_analyzed_disk_captures_frame_reports_when_repair_is_enabled(monkeypatch, tmp_path: Path):
    class FakeSource(FrameSource):
        video_dir = tmp_path

        def has_frame(self, n: int) -> bool:
            return n >= 10

        def load_gray(self, n: int) -> np.ndarray:
            return np.zeros((600, 800), dtype=np.uint8)

    block = DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 0),
        checksum=MatchResult(5, 0),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(5, 0),
        data=b"\x00" * 64,
    )
    capture_flags: list[bool] = []

    def fake_decode_track_blocks_from_frames(*args, **kwargs):
        options = kwargs["options"]
        capture_flags.append(options.capture_frame_blocks)
        return (
            (block,),
            (_FrameDecodeBlocks(frame_number=kwargs["start_frame"], start_index=0, blocks=(block,)),),
            (),
            0.0,
            0.0,
            None,
        )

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
            missing_blocks=tuple(range(94)),
            repair_report=None,
            selected_blocks=None,
        )

    track_nrs = iter((0,))

    def fake_decode_track_sectors(raw_track, **_kwargs):
        track_nr = next(track_nrs, 0)
        return tuple(
            DecodedSector(sector_nr=index, track_nr=track_nr, payload=b"A" * 512, checksum_ok=True)
            for index in range(11)
        )

    monkeypatch.setattr(_track_decode_module, "_decode_track_blocks_from_frames", fake_decode_track_blocks_from_frames)
    monkeypatch.setattr(_floppy_restore_module, "assemble_track_from_blocks", fake_assemble_track_from_blocks)
    monkeypatch.setattr(_vbs_merge_module, "assemble_track_from_blocks", fake_assemble_track_from_blocks)
    monkeypatch.setattr(_floppy_restore_module, "decode_track_sectors", fake_decode_track_sectors)
    monkeypatch.setattr(_vbs_merge_module, "decode_track_sectors", fake_decode_track_sectors)
    monkeypatch.setattr(
        _floppy_restore_module,
        "select_best_track_blocks",
        lambda blocks, block_selection=None, **_kwargs: (block,),
    )
    monkeypatch.setattr(
        _vbs_merge_module,
        "select_best_track_blocks",
        lambda blocks, block_selection=None, **_kwargs: (block,),
    )

    result = SimpleNamespace(
        data_decode=SimpleNamespace(
            start_frame=10, bbox=(16, 15, 720, 559), to_analysis_bbox=lambda: (16, 15, 720, 559), row_offset=0
        ),
        header=SimpleNamespace(parsed=SimpleNamespace(name="Test Disk")),
    )

    _decode_analyzed_disk(
        source=FakeSource(),
        result=result,
        output_path=tmp_path / "out.adf",
        tracks=1,
        verbose=False,
        very_verbose=False,
        start_time=0.0,
        show_timestamps=False,
        vbs_mode="sum",
    )

    assert capture_flags == [True, True, True]


def test_decode_analyzed_disk_omits_trailing_non_data_frame_reports_from_vbss(monkeypatch, tmp_path: Path):
    class FakeSource(FrameSource):
        video_dir = tmp_path

        def has_frame(self, n: int) -> bool:
            return 10 <= n <= 27

        def display_frame_id(self, n: int) -> str:
            return str(n)

    data_block = DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 0),
        checksum=MatchResult(5, 0),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(5, 0),
        data=b"\x00" * 64,
    )
    empty_block = DecodedBlock(
        header_sync=MatchResult(0x1FF, 8),
        checksum=MatchResult(0xFF, 8),
        block_high=MatchResult(0xFF, 8),
        block_low=MatchResult(0xFF, 8),
        data=b"\x00" * 64,
    )
    captured: dict[str, object] = {}

    def fake_decode_track_blocks_from_frames(*, start_frame: int, **kwargs):
        if start_frame == 10:
            return (
                (data_block, empty_block),
                (
                    _FrameDecodeBlocks(frame_number=10, start_index=0, blocks=(data_block,)),
                    _FrameDecodeBlocks(
                        frame_number=11,
                        start_index=1,
                        blocks=(empty_block,),
                        slot_errors=(VbsFrameSlotError("Empty", 0, None),),
                    ),
                ),
                (),
                0.0,
                0.0,
                None,
            )
        return (
            (empty_block,),
            (
                _FrameDecodeBlocks(
                    frame_number=start_frame,
                    start_index=0,
                    blocks=(empty_block,),
                    slot_errors=(VbsFrameSlotError("Tracksync", 0, None),),
                ),
            ),
            (),
            0.0,
            0.0,
            None,
        )

    def fake_write_vbs_dump(path, dump):
        captured["dump"] = dump

    monkeypatch.setattr(_track_decode_module, "_decode_track_blocks_from_frames", fake_decode_track_blocks_from_frames)
    monkeypatch.setattr(
        _floppy_restore_module,
        "assemble_track_from_blocks",
        lambda *args, **kwargs: SimpleNamespace(raw_track=b"track"),
    )
    monkeypatch.setattr(_floppy_restore_module, "detect_track_nr_from_raw", lambda raw_track: 0)
    monkeypatch.setattr(
        _floppy_restore_module,
        "select_best_track_blocks",
        lambda blocks, block_selection=None, **_kwargs: tuple(blocks[:1]),
    )
    monkeypatch.setattr(_vbs_dump_module, "write_vbs_dump", fake_write_vbs_dump)
    monkeypatch.setattr(
        decode_pipeline,
        "_merge_vbs_to_adf",
        lambda *_args, options, **_kwargs: SimpleNamespace(
            output_path=options.output_path,
            correct_tracks=1,
            bad_tracks=0,
            correct_sectors=11,
            bad_sectors=0,
            adf_crc32=0,
            adf_md5="",
            bad_sector_list=(),
            repair_disabled=False,
            desperate_repair_used=False,
            repair_budget_hit=False,
            verify_amiga_dos_used=False,
            quality_score_bp=0,
            recovery_score_bp=None,
            missing_sectors=0,
        ),
    )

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
        start_time=0.0,
        show_timestamps=False,
        input_path=tmp_path / "capture.avi",
    )

    dump = captured["dump"]
    assert summary.last_frame == 10
    assert [fr.frame_number for fr in dump.tracks[0].frame_reports] == [10]
    assert len(dump.tracks[0].blocks) == 1


def test_decode_analyzed_disk_keeps_frame_reports_of_serialized_unselected_blocks(
    monkeypatch,
    tmp_path: Path,
):
    class FakeSource(FrameSource):
        video_dir = tmp_path

        def has_frame(self, n: int) -> bool:
            return 10 <= n <= 27

        def display_frame_id(self, n: int) -> str:
            return str(n)

    def make_block(block_number: int, *, checksum_ok: bool = True, expected_header: bool = True) -> DecodedBlock:
        block_high = (block_number >> 8) & 0xFF
        block_low = block_number & 0xFF
        checksum_distance = 0 if checksum_ok else 8
        header_distance = 0 if expected_header else 8
        return DecodedBlock(
            header_sync=MatchResult(HEADERSYNC0 if expected_header else 0x1FF, header_distance),
            checksum=MatchResult((block_high + block_low) & 0xFF, checksum_distance),
            block_high=MatchResult(block_high, 0),
            block_low=MatchResult(block_low, 0),
            data=b"\x00" * 64,
        )

    selected_blocks = tuple(make_block(block_number) for block_number in range(94))
    noisy_tail_block = make_block(18, checksum_ok=False)
    captured: dict[str, object] = {}

    def fake_decode_track_blocks_from_frames(*, start_frame: int, **kwargs):
        if start_frame != 10:
            return ((), (), (), 0.0, 0.0, None)
        return (
            selected_blocks + (noisy_tail_block,),
            tuple(
                [
                    _FrameDecodeBlocks(
                        frame_number=10 + frame_offset,
                        start_index=frame_offset * 16,
                        blocks=selected_blocks[frame_offset * 16 : min((frame_offset + 1) * 16, 94)],
                    )
                    for frame_offset in range(6)
                ]
                + [
                    _FrameDecodeBlocks(
                        frame_number=16,
                        start_index=94,
                        blocks=(noisy_tail_block,),
                        slot_errors=(VbsFrameSlotError("Unknown", 0, None),),
                    )
                ]
            ),
            (),
            0.0,
            0.0,
            None,
        )

    def fake_write_vbs_dump(path, dump):
        captured["dump"] = dump

    monkeypatch.setattr(_track_decode_module, "_decode_track_blocks_from_frames", fake_decode_track_blocks_from_frames)
    monkeypatch.setattr(
        _floppy_restore_module,
        "assemble_track_from_blocks",
        lambda blocks, *args, **kwargs: SimpleNamespace(
            raw_track=b"track",
            selected_blocks={block.normalized_block_number: block for block in selected_blocks},
            present_blocks=tuple(range(94)),
            missing_blocks=(),
            repair_report=None,
        ),
    )
    monkeypatch.setattr(_floppy_restore_module, "detect_track_nr_from_raw", lambda raw_track: 0)
    monkeypatch.setattr(
        _floppy_restore_module,
        "select_best_track_blocks",
        lambda blocks, block_selection=None, **_kwargs: selected_blocks,
    )
    monkeypatch.setattr(_vbs_dump_module, "write_vbs_dump", fake_write_vbs_dump)
    monkeypatch.setattr(
        decode_pipeline,
        "_merge_vbs_to_adf",
        lambda *_args, options, **_kwargs: SimpleNamespace(
            output_path=options.output_path,
            correct_tracks=1,
            bad_tracks=0,
            correct_sectors=11,
            bad_sectors=0,
            adf_crc32=0,
            adf_md5="",
            bad_sector_list=(),
            repair_disabled=False,
            desperate_repair_used=False,
            repair_budget_hit=False,
            verify_amiga_dos_used=False,
            quality_score_bp=0,
            recovery_score_bp=None,
            missing_sectors=0,
        ),
    )

    result = SimpleNamespace(
        data_decode=SimpleNamespace(
            start_frame=10, bbox=(16, 15, 720, 559), to_analysis_bbox=lambda: (16, 15, 720, 559), row_offset=0
        ),
        header=SimpleNamespace(parsed=SimpleNamespace(name="Test Disk")),
    )

    _decode_analyzed_disk(
        source=FakeSource(),
        result=result,
        output_path=tmp_path / "out.adf",
        tracks=1,
        verbose=False,
        very_verbose=False,
        start_time=0.0,
        show_timestamps=False,
        input_path=tmp_path / "capture.avi",
    )

    # The unselected tail block is still serialized, so its frame report must stay to
    # keep the source frame of every stored block (used to count independent reads).
    dump = captured["dump"]
    assert noisy_tail_block in dump.tracks[0].blocks
    assert [fr.frame_number for fr in dump.tracks[0].frame_reports] == [10, 11, 12, 13, 14, 15, 16]


def test_decode_analyzed_disk_skips_incomplete_last_track_window(monkeypatch, tmp_path: Path):
    class FakeSource(FrameSource):
        video_dir = tmp_path

        def has_frame(self, n: int) -> bool:
            return 69 <= n <= 499

        def load_frame(self, n: int, bbox):
            raise AssertionError("load_frame should not be called for an incomplete trailing track window")

        def display_frame_id(self, n: int) -> str:
            return str(n)

    monkeypatch.setattr(_output_paths_module, "_unique_output_path", lambda output_path: output_path)

    result = SimpleNamespace(
        data_decode=SimpleNamespace(
            start_frame=483, bbox=(41, 15, 745, 559), to_analysis_bbox=lambda: (41, 15, 745, 559), row_offset=0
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

    assert summary.first_data_frame == 483
    assert summary.last_frame == 483
    assert summary.correct_tracks == 0
    assert summary.bad_tracks == 0
    assert summary.correct_sectors == 0
    assert summary.bad_sectors == 0


def test_decode_analyzed_disk_stops_full_disk_sampling_at_terminal_track_sequence(monkeypatch, tmp_path: Path):
    class FakeSource(FrameSource):
        video_dir = tmp_path

        def has_frame(self, n: int) -> bool:
            return 10 <= n <= 99

        def display_frame_id(self, n: int) -> str:
            return str(n)

    block = DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 0),
        checksum=MatchResult(5, 0),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(5, 0),
        data=b"\x00" * 64,
    )
    decoded_track_nrs = iter((157, 156, 159, 158, 0))
    decode_windows: list[int] = []

    def fake_decode_track_blocks_from_frames(*, start_frame: int, **_kwargs):
        decode_windows.append(start_frame)
        return [block], [], [], 0.0, 0.0, None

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
            raw_track=b"track", present_blocks=(5,), missing_blocks=tuple(range(1, 94)), repair_report=None
        )

    def fake_detect_track_nr_from_raw(_raw_track):
        return next(decoded_track_nrs)

    monkeypatch.setattr(_track_decode_module, "_decode_track_blocks_from_frames", fake_decode_track_blocks_from_frames)
    monkeypatch.setattr(_floppy_restore_module, "assemble_track_from_blocks", fake_assemble_track_from_blocks)
    monkeypatch.setattr(_floppy_restore_module, "detect_track_nr_from_raw", fake_detect_track_nr_from_raw)
    monkeypatch.setattr(
        _floppy_restore_module,
        "select_best_track_blocks",
        lambda blocks, block_selection=None, **_kwargs: tuple(blocks[:1]),
    )
    monkeypatch.setattr(
        decode_pipeline,
        "_merge_vbs_to_adf",
        lambda *_args, options, **_kwargs: SimpleNamespace(
            output_path=options.output_path,
            correct_tracks=4,
            bad_tracks=0,
            correct_sectors=44,
            bad_sectors=0,
            adf_crc32=0,
            adf_md5="",
            bad_sector_list=(),
            repair_disabled=False,
            desperate_repair_used=False,
            repair_budget_hit=False,
            verify_amiga_dos_used=False,
            quality_score_bp=0,
            recovery_score_bp=None,
            missing_sectors=0,
        ),
    )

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
        tracks=160,
        verbose=False,
        very_verbose=False,
        start_time=0.0,
        show_timestamps=False,
        dry_run=True,
        vbs_mode="sum",
    )

    assert decode_windows == [10, 16, 22, 28, 34, 40, 46, 52, 58, 64, 70, 76]
    assert summary.last_frame == 81


def test_decode_analyzed_disk_skips_redundant_repeats_after_complete_block_set(monkeypatch, tmp_path: Path):
    @dataclass
    class FakeLoadedFrame:
        bitplane: object

    class FakeSource(FrameSource):
        video_dir = tmp_path

        def __init__(self):
            self.loaded_frames: list[int] = []

        def has_frame(self, n: int) -> bool:
            return n >= 10

        def load_gray(self, n: int) -> np.ndarray:
            self.loaded_frames.append(n)
            return np.zeros((600, 800), dtype=np.uint8)

        def label(self, n: int) -> str:
            return f"frame{n:04d}"

        def load_frame(self, n: int, bbox):
            return FakeLoadedFrame(bitplane=n)

        def display_frame_id(self, n: int) -> str:
            return str(n)

    def make_block(block_number: int) -> DecodedBlock:
        block_high = (block_number >> 8) & 0xFF
        block_low = block_number & 0xFF
        data = bytes([block_number & 0xFF]) * 64
        return DecodedBlock(
            header_sync=MatchResult(HEADERSYNC0, 0),
            checksum=MatchResult((block_high + block_low + sum(data)) & 0xFF, 0),
            block_high=MatchResult(block_high, 0),
            block_low=MatchResult(block_low, 0),
            data=data,
        )

    complete_repeat_blocks = [make_block(block_number) for block_number in range(BLOCKS_PER_TRACK)]
    blocks_by_frame = {
        10 + frame_index: tuple(complete_repeat_blocks[frame_index * 16 : (frame_index + 1) * 16])
        for frame_index in range(FRAMES_PER_TRACK - 1)
    }
    blocks_by_frame[10 + FRAMES_PER_TRACK - 1] = tuple(complete_repeat_blocks[(FRAMES_PER_TRACK - 1) * 16 :])

    def fake_decode_frame_blocks(loaded_frame, block_count=None, row_offset=0):
        frame_nr = int(str(loaded_frame.path)[-4:])
        return blocks_by_frame.get(frame_nr, ())

    assemble_calls: list[int] = []

    def fake_assemble_track_from_blocks(
        blocks,
        *,
        repair: bool = True,
        desperate_repair: bool = False,
        repair_progress_prefix: str = "",
        quiet_repair: bool = False,
        **_kwargs,
    ):
        assemble_calls.append(len(blocks))
        if len({block.normalized_block_number for block in blocks}) >= BLOCKS_PER_TRACK:
            present_blocks = tuple(range(BLOCKS_PER_TRACK))
            missing_blocks = ()
        else:
            present_blocks = tuple(sorted({block.normalized_block_number for block in blocks}))
            missing_blocks = tuple(index for index in range(BLOCKS_PER_TRACK) if index not in set(present_blocks))
        return SimpleNamespace(
            raw_track=b"\xff" * (94 * 128 + 4),
            present_blocks=present_blocks,
            missing_blocks=missing_blocks,
            repair_report=None,
        )

    def fake_decode_track_sectors(raw_track, **_kwargs):
        return tuple(
            DecodedSector(sector_nr=index, track_nr=0, payload=b"\x00" * 512, checksum_ok=True)
            for index in range(SECTORS_PER_TRACK)
        )

    monkeypatch.setattr(_track_decode_module, "decode_frame_blocks", fake_decode_frame_blocks)
    monkeypatch.setattr(_floppy_restore_module, "assemble_track_from_blocks", fake_assemble_track_from_blocks)
    monkeypatch.setattr(_vbs_merge_module, "assemble_track_from_blocks", fake_assemble_track_from_blocks)
    monkeypatch.setattr(_floppy_restore_module, "decode_track_sectors", fake_decode_track_sectors)
    monkeypatch.setattr(_vbs_merge_module, "decode_track_sectors", fake_decode_track_sectors)
    monkeypatch.setattr(
        _floppy_restore_module,
        "select_best_track_blocks",
        lambda blocks, block_selection=None, **_kwargs: tuple(
            sorted(blocks, key=lambda block: block.normalized_block_number)
        ),
    )
    monkeypatch.setattr(
        _vbs_merge_module,
        "select_best_track_blocks",
        lambda blocks, block_selection=None, **_kwargs: tuple(
            sorted(blocks, key=lambda block: block.normalized_block_number)
        ),
    )
    monkeypatch.setattr(_output_paths_module, "_unique_output_path", lambda output_path: output_path)

    source = FakeSource()
    result = SimpleNamespace(
        data_decode=SimpleNamespace(
            start_frame=10, bbox=(16, 15, 720, 559), to_analysis_bbox=lambda: (16, 15, 720, 559), row_offset=0
        ),
        header=SimpleNamespace(parsed=SimpleNamespace(name="Test Disk")),
    )

    summary = _decode_analyzed_disk(
        source=source,
        result=result,
        output_path=tmp_path / "out.adf",
        tracks=1,
        verbose=False,
        very_verbose=False,
        start_time=0.0,
        show_timestamps=False,
        skip_redundant_repeats=True,
        vbs_mode="sum",
    )

    assert summary.correct_tracks == 1
    assert source.loaded_frames == list(range(10, 10 + FRAMES_PER_TRACK))
    assert len(assemble_calls) == 2


def test_decode_analyzed_disk_decodes_all_repeats_without_skip_flag(monkeypatch, tmp_path: Path):
    @dataclass
    class FakeLoadedFrame:
        bitplane: object

    class FakeSource(FrameSource):
        video_dir = tmp_path

        def __init__(self):
            self.loaded_frames: list[int] = []

        def has_frame(self, n: int) -> bool:
            return n >= 10

        def load_gray(self, n: int) -> np.ndarray:
            self.loaded_frames.append(n)
            return np.zeros((600, 800), dtype=np.uint8)

        def label(self, n: int) -> str:
            return f"frame{n:04d}"

        def load_frame(self, n: int, bbox):
            return FakeLoadedFrame(bitplane=n)

        def display_frame_id(self, n: int) -> str:
            return str(n)

    def make_block(block_number: int) -> DecodedBlock:
        block_high = (block_number >> 8) & 0xFF
        block_low = block_number & 0xFF
        data = bytes([block_number & 0xFF]) * 64
        return DecodedBlock(
            header_sync=MatchResult(HEADERSYNC0, 0),
            checksum=MatchResult((block_high + block_low + sum(data)) & 0xFF, 0),
            block_high=MatchResult(block_high, 0),
            block_low=MatchResult(block_low, 0),
            data=data,
        )

    complete_repeat_blocks = [make_block(block_number) for block_number in range(BLOCKS_PER_TRACK)]
    blocks_by_frame = {
        10 + frame_index: tuple(complete_repeat_blocks[frame_index * 16 : (frame_index + 1) * 16])
        for frame_index in range(FRAMES_PER_TRACK - 1)
    }
    blocks_by_frame[10 + FRAMES_PER_TRACK - 1] = tuple(complete_repeat_blocks[(FRAMES_PER_TRACK - 1) * 16 :])

    def fake_decode_frame_blocks(loaded_frame, block_count=None, row_offset=0):
        frame_nr = int(str(loaded_frame.path)[-4:])
        return blocks_by_frame.get(frame_nr, ())

    assemble_calls: list[int] = []
    current_track_nr = [0]

    def fake_assemble_track_from_blocks(
        blocks,
        *,
        repair: bool = True,
        desperate_repair: bool = False,
        repair_progress_prefix: str = "",
        quiet_repair: bool = False,
        **_kwargs,
    ):
        assemble_calls.append(len(blocks))
        present_blocks = tuple(range(BLOCKS_PER_TRACK))
        missing_blocks = ()
        return SimpleNamespace(
            raw_track=b"\xff" * (94 * 128 + 4),
            present_blocks=present_blocks,
            missing_blocks=missing_blocks,
            repair_report=None,
        )

    def fake_decode_track_sectors(raw_track, **_kwargs):
        return tuple(
            DecodedSector(sector_nr=index, track_nr=current_track_nr[0], payload=b"\x00" * 512, checksum_ok=True)
            for index in range(SECTORS_PER_TRACK)
        )

    monkeypatch.setattr(_track_decode_module, "decode_frame_blocks", fake_decode_frame_blocks)
    monkeypatch.setattr(_floppy_restore_module, "assemble_track_from_blocks", fake_assemble_track_from_blocks)
    monkeypatch.setattr(_vbs_merge_module, "assemble_track_from_blocks", fake_assemble_track_from_blocks)
    monkeypatch.setattr(_floppy_restore_module, "decode_track_sectors", fake_decode_track_sectors)
    monkeypatch.setattr(_vbs_merge_module, "decode_track_sectors", fake_decode_track_sectors)
    monkeypatch.setattr(
        _floppy_restore_module,
        "select_best_track_blocks",
        lambda blocks, block_selection=None, **_kwargs: tuple(
            sorted(blocks, key=lambda block: block.normalized_block_number)
        ),
    )
    monkeypatch.setattr(
        _vbs_merge_module,
        "select_best_track_blocks",
        lambda blocks, block_selection=None, **_kwargs: tuple(
            sorted(blocks, key=lambda block: block.normalized_block_number)
        ),
    )
    monkeypatch.setattr(_output_paths_module, "_unique_output_path", lambda output_path: output_path)

    source = FakeSource()
    result = SimpleNamespace(
        data_decode=SimpleNamespace(
            start_frame=10, bbox=(16, 15, 720, 559), to_analysis_bbox=lambda: (16, 15, 720, 559), row_offset=0
        ),
        header=SimpleNamespace(parsed=SimpleNamespace(name="Test Disk")),
    )

    summary = _decode_analyzed_disk(
        source=source,
        result=result,
        output_path=tmp_path / "out.adf",
        tracks=1,
        verbose=False,
        very_verbose=False,
        start_time=0.0,
        show_timestamps=False,
        vbs_mode="sum",
    )

    assert summary.correct_tracks == 1
    assert source.loaded_frames == list(range(10, 10 + FRAMES_PER_TRACK * TRACK_REPEAT_COUNT))
    assert len(assemble_calls) == 2
