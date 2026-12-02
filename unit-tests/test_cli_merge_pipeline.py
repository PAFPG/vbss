import struct
from pathlib import Path
from types import SimpleNamespace

import pytest

from vbsdecode import _cli_decode_pipeline as decode_pipeline
from vbsdecode import _cli_merge_tracks as merge_tracks
from vbsdecode import _vbs_merge as vbs_merge
from vbsdecode import vbs_dump
from vbsdecode.amigados_verify import DOS_ROOT_BLOCK_INDEX
from vbsdecode.block_decode import DecodedBlock, MatchResult
from vbsdecode.constants import HEADERSYNC0, SECTORS_PER_TRACK
from vbsdecode.floppy_restore import DecodedSector, RepairBudget, SelectionRepairReport
from vbsdecode.vbs_dump import VbsDiskDump, VbsTrackDump


@pytest.fixture(autouse=True)
def _adapt_merge_to_adf_kwargs(monkeypatch):
    original = decode_pipeline._merge_vbs_to_adf

    def wrapper(input_paths, *args, **kwargs):
        if "options" in kwargs:
            return original(input_paths, *args, **kwargs)
        return original(
            input_paths,
            *args,
            options=decode_pipeline._MergeToAdfOptions(**kwargs),
        )

    monkeypatch.setattr(decode_pipeline, "_merge_vbs_to_adf", wrapper)


def test_merge_vbs_to_adf_passes_repair_budget_to_merge_vbs(monkeypatch, tmp_path: Path):
    captured: dict[str, object] = {}

    def fake_merge_vbs_dumps(dumps, **kwargs):
        captured.update(kwargs)
        return ()

    monkeypatch.setattr(vbs_merge, "merge_vbs_dumps", fake_merge_vbs_dumps)

    result = decode_pipeline._merge_vbs_to_adf(
        input_paths=(),
        output_path=tmp_path / "out.adf",
        verify_amiga_dos=False,
        repair=True,
        desperate_repair=False,
        dry_run=True,
        vbs_mode="auto",
        repair_budget=RepairBudget(
            max_candidates_per_block=5, max_combinations=1536, max_passes=3, dos_crc_max_passes=2
        ),
        _vbs_track_dumps=(),
        _disk_label="Test Disk",
    )

    assert result.bad_tracks == 0
    assert captured["repair_budget"] == RepairBudget(
        max_candidates_per_block=5,
        max_combinations=1536,
        max_passes=3,
        dos_crc_max_passes=2,
    )


def test_restore_keeps_report_positions_and_measures_assembling(monkeypatch, tmp_path):
    merged_track = SimpleNamespace(
        group_key=0,
        track_nr=0,
        raw_track=b"\xff" * (94 * 128 + 4),
        present_block_count=94,
        missing_block_count=0,
        selected_bad_checksum=0,
        selected_sum_checksum=94,
        selected_crc8_checksum=0,
        candidate_count=94,
        sectors=tuple(
            DecodedSector(sector_nr=index, track_nr=0, payload=bytes(512), checksum_ok=True) for index in range(11)
        ),
        repair_report=None,
    )
    monkeypatch.setattr(vbs_merge, "merge_vbs_dumps", lambda *args, **kwargs: (merged_track,))
    metadata = {
        "backup_type": "Floppy",
        "start": {"time": "00:10", "frame": 250},
        "end": {"time": "00:20", "frame": 500},
        "sampling_time_seconds": 12.5,
    }
    dump = VbsDiskDump(
        label="Test",
        source_path="test.avi",
        first_data_frame=250,
        detected_vbs_version="1.0",
        invocation=None,
        tracks=(),
        report_metadata=metadata,
    )
    result = decode_pipeline._merge_vbs_to_adf(
        (),
        output_path=tmp_path / "out.adf",
        dry_run=True,
        verify_amiga_dos=False,
        repair=True,
        desperate_repair=False,
        vbs_mode="auto",
        _vbs_disk_dumps=(dump,),
        _vbs_track_dumps=(),
        _disk_label="Test",
    )
    assert result.report_metadata["start"] == metadata["start"]
    assert result.report_metadata["end"] == metadata["end"]
    assert result.report_metadata["sampling_time_seconds"] == 12.5
    assert result.report_metadata["assembling_time_seconds"] >= 0
    assert result.report_metadata["restore_time_seconds"] == pytest.approx(
        12.5 + result.report_metadata["assembling_time_seconds"]
    )


def test_collect_merged_tracks_repairs_preview_tracks_without_second_merge_pass() -> None:
    merge_progress_updates: list[tuple[int, int]] = []
    dos_progress_updates: list[tuple[int, int]] = []
    merge_calls: list[bool] = []
    dos_repair_calls: list[bool] = []
    preview_tracks = (SimpleNamespace(group_key=0, sectors=()),)
    repaired_tracks = (SimpleNamespace(group_key=0, sectors=("repaired",)),)

    def fake_merge_vbs_dumps(dumps, **kwargs):
        merge_calls.append(kwargs["verify_amiga_dos"])
        kwargs["on_track_done"](1, 160)
        return preview_tracks

    def fake_repair_merged_tracks_dos_crc(tracks, **kwargs):
        dos_repair_calls.append(kwargs["quiet_repair"])
        assert tracks == preview_tracks
        kwargs["on_track_done"](1, len(tracks))
        return repaired_tracks

    merged_tracks, dos_repair_enabled = merge_tracks._collect_merged_tracks(
        dumps=(object(),),
        verify_amiga_dos=True,
        repair=True,
        desperate_repair=False,
        block_selection="vbss",
        repair_budget=RepairBudget(),
        on_track_done=lambda completed, total: merge_progress_updates.append((completed, total)),
        on_dos_repair_done=lambda completed, total: dos_progress_updates.append((completed, total)),
        adf_track_count=160,
        sectors_per_track=SECTORS_PER_TRACK,
        deps=merge_tracks._MergeTrackCollectionDeps(
            merge_vbs_dumps=fake_merge_vbs_dumps,
            repair_merged_tracks_dos_crc=fake_repair_merged_tracks_dos_crc,
            summarize_amigados_checks=lambda payloads: SimpleNamespace(disk_detected=True),
        ),
    )

    assert merged_tracks == repaired_tracks
    assert dos_repair_enabled is True
    assert merge_calls == [False]
    assert dos_repair_calls == [True]
    assert merge_progress_updates[:2] == [(0, 160), (1, 160)]
    assert dos_progress_updates[:2] == [(0, 1), (1, 1)]


def test_merge_vbs_to_adf_uses_source_track_index_for_multi_vbss_log_errors(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    def make_block(block_number: int, fill: int) -> DecodedBlock:
        return DecodedBlock(
            header_sync=MatchResult(HEADERSYNC0, 0),
            checksum=MatchResult(block_number, 0),
            block_high=MatchResult(0, 0),
            block_low=MatchResult(block_number, 0),
            data=bytes([fill]) * 64,
        )

    track_dump = VbsTrackDump(
        source_track_index=12,
        start_frame=100,
        track_nr=45,
        present_block_count=9,
        missing_block_count=85,
        selected_bad_checksum=0,
        selected_sum_checksum=9,
        selected_crc8_checksum=0,
        blocks=tuple(
            make_block(block_number, fill)
            for block_number in range(9)
            for fill in range(block_number * 4, block_number * 4 + 4)
        ),
    )
    dump_a = VbsDiskDump(
        label="Test Disk",
        source_path="a.vbss",
        first_data_frame=None,
        detected_vbs_version="unknown",
        invocation=None,
        tracks=(track_dump,),
    )
    dump_b = VbsDiskDump(
        label="Test Disk",
        source_path="b.vbss",
        first_data_frame=None,
        detected_vbs_version="unknown",
        invocation=None,
        tracks=(track_dump,),
    )
    merged_track = SimpleNamespace(
        group_key=12,
        track_nr=45,
        raw_track=b"\xff" * (94 * 128 + 4),
        present_block_count=9,
        missing_block_count=85,
        selected_bad_checksum=0,
        selected_sum_checksum=9,
        selected_crc8_checksum=0,
        candidate_count=len(track_dump.blocks) * 2,
        sectors=tuple(
            DecodedSector(sector_nr=index, track_nr=45, payload=b"\x00" * 512, checksum_ok=(index != 0))
            for index in range(11)
        ),
        repair_report=SelectionRepairReport(
            applied_passes=(),
            skipped_slots=((0, 768),),
            budget=RepairBudget(max_candidates_per_block=3, max_combinations=512, max_passes=4, dos_crc_max_passes=4),
        ),
    )

    dump_iter = iter((dump_a, dump_b))
    monkeypatch.setattr(vbs_dump, "load_vbs_dump", lambda path: next(dump_iter))
    monkeypatch.setattr(vbs_merge, "merge_vbs_dumps", lambda dumps, **kwargs: (merged_track,))

    decode_pipeline._merge_vbs_to_adf(
        input_paths=(tmp_path / "a.vbss", tmp_path / "b.vbss"),
        output_path=tmp_path / "out.adf",
        verify_amiga_dos=False,
        repair=True,
        desperate_repair=False,
        dry_run=True,
        vbs_mode="auto",
        log_errors=True,
    )

    captured = capsys.readouterr().out

    assert "MFM Sector 00 (track ???)" in captured
    assert "raise --repair-max-candidates-per-block" in captured
    assert "raise --repair-max-combinations" in captured


def test_merge_vbs_to_adf_hides_issue_sections_for_clean_track(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    merged_track = SimpleNamespace(
        group_key=0,
        track_nr=0,
        raw_track=b"\xff" * (94 * 128 + 4),
        present_block_count=94,
        missing_block_count=0,
        selected_bad_checksum=0,
        selected_sum_checksum=0,
        selected_crc8_checksum=0,
        candidate_count=288,
        sectors=tuple(
            DecodedSector(sector_nr=index, track_nr=0, payload=b"\x00" * 512, checksum_ok=True) for index in range(11)
        ),
        repair_report=None,
    )

    monkeypatch.setattr(vbs_merge, "merge_vbs_dumps", lambda dumps, **kwargs: (merged_track,))

    summary = decode_pipeline._merge_vbs_to_adf(
        input_paths=(),
        output_path=tmp_path / "clean.adf",
        verify_amiga_dos=False,
        repair=True,
        desperate_repair=False,
        dry_run=True,
        vbs_mode="auto",
        _vbs_track_dumps=(),
        _disk_label="Test Disk",
    )

    captured = capsys.readouterr().out

    assert summary.bad_sectors == 0
    assert "Track 000 (T00.0): Blocks 94/94 | CRC 94/94 | Sectors 11/11" in captured
    assert "Details:" not in captured


def test_merge_vbs_to_adf_ignores_vbss_labels_and_uses_root_label(monkeypatch, tmp_path: Path):
    def _u32_at(data: bytearray, offset: int, value: int) -> None:
        data[offset : offset + 4] = struct.pack(">I", value & 0xFFFFFFFF)

    def _build_root_block(name: bytes) -> bytes:
        raw = bytearray(512)
        _u32_at(raw, 0, 2)
        raw[508:512] = struct.pack(">i", 1)
        raw[312:316] = struct.pack(">i", -1)
        _u32_at(raw, 316, DOS_ROOT_BLOCK_INDEX + 1)
        raw[432] = len(name)
        raw[433 : 433 + len(name)] = name
        _u32_at(raw, 20, 0)
        total = 0
        for index in range(0, 512, 4):
            if index == 20:
                continue
            total = (total + struct.unpack(">I", raw[index : index + 4])[0]) & 0xFFFFFFFF
        _u32_at(raw, 20, (-total) & 0xFFFFFFFF)
        return bytes(raw)

    track_dump = VbsTrackDump(
        source_track_index=0,
        start_frame=100,
        track_nr=0,
        present_block_count=94,
        missing_block_count=0,
        selected_bad_checksum=0,
        selected_sum_checksum=94,
        selected_crc8_checksum=0,
        blocks=(),
    )
    dump_a = VbsDiskDump(
        label="Workbench v3.0 rev 39.29 (1992)(Commodore)(A1200-A4000)(M10)(Disk 2 of 6)(Workbench)[!]",
        source_path="a.vbss",
        first_data_frame=None,
        detected_vbs_version="unknown",
        invocation=None,
        tracks=(track_dump,),
    )
    dump_b = VbsDiskDump(
        label="Workbench3.0",
        source_path="b.vbss",
        first_data_frame=None,
        detected_vbs_version="unknown",
        invocation=None,
        tracks=(track_dump,),
    )
    root_track_nr = DOS_ROOT_BLOCK_INDEX // SECTORS_PER_TRACK
    root_payload = _build_root_block(b"Workbench")
    merged_track = SimpleNamespace(
        group_key=root_track_nr,
        track_nr=root_track_nr,
        raw_track=b"\x00" * (94 * 128 + 4),
        present_block_count=1,
        missing_block_count=93,
        selected_bad_checksum=0,
        selected_sum_checksum=0,
        selected_crc8_checksum=0,
        candidate_count=1,
        sectors=tuple(
            DecodedSector(
                sector_nr=index,
                track_nr=root_track_nr,
                payload=root_payload if index == 0 else b"\x00" * 512,
                checksum_ok=True,
            )
            for index in range(SECTORS_PER_TRACK)
        ),
        repair_report=None,
    )

    dump_iter = iter((dump_a, dump_b))
    monkeypatch.setattr(vbs_dump, "load_vbs_dump", lambda path: next(dump_iter))
    monkeypatch.setattr(vbs_merge, "merge_vbs_dumps", lambda dumps, **kwargs: (merged_track,))

    summary = decode_pipeline._merge_vbs_to_adf(
        input_paths=(tmp_path / "a.vbss", tmp_path / "b.vbss"),
        output_path=tmp_path / "001 - Unknown.adf",
        verify_amiga_dos=False,
        repair=True,
        desperate_repair=False,
        dry_run=True,
        vbs_mode="auto",
        _allow_output_label_override=True,
    )

    assert summary.label == "Workbench"
    assert summary.output_path.name.startswith("001 - Workbench")


def test_merge_vbs_to_adf_uses_root_label_when_raw_label_is_unknown(monkeypatch, tmp_path: Path):
    def _u32_at(data: bytearray, offset: int, value: int) -> None:
        data[offset : offset + 4] = struct.pack(">I", value & 0xFFFFFFFF)

    def _build_root_block(name: bytes) -> bytes:
        raw = bytearray(512)
        _u32_at(raw, 0, 2)
        raw[508:512] = struct.pack(">i", 1)
        raw[312:316] = struct.pack(">i", -1)
        _u32_at(raw, 316, DOS_ROOT_BLOCK_INDEX + 1)
        raw[432] = len(name)
        raw[433 : 433 + len(name)] = name
        _u32_at(raw, 20, 0)
        total = 0
        for index in range(0, 512, 4):
            if index == 20:
                continue
            total = (total + struct.unpack(">I", raw[index : index + 4])[0]) & 0xFFFFFFFF
        _u32_at(raw, 20, (-total) & 0xFFFFFFFF)
        return bytes(raw)

    root_track_nr = DOS_ROOT_BLOCK_INDEX // SECTORS_PER_TRACK
    root_payload = _build_root_block(b"Workbench")
    merged_track = SimpleNamespace(
        group_key=root_track_nr,
        track_nr=root_track_nr,
        raw_track=b"\x00" * (94 * 128 + 4),
        present_block_count=1,
        missing_block_count=93,
        selected_bad_checksum=0,
        selected_sum_checksum=0,
        selected_crc8_checksum=0,
        candidate_count=1,
        sectors=tuple(
            DecodedSector(
                sector_nr=index,
                track_nr=root_track_nr,
                payload=root_payload if index == 0 else b"\x00" * 512,
                checksum_ok=True,
            )
            for index in range(SECTORS_PER_TRACK)
        ),
        repair_report=None,
    )

    monkeypatch.setattr(vbs_merge, "merge_vbs_dumps", lambda dumps, **kwargs: (merged_track,))

    summary = decode_pipeline._merge_vbs_to_adf(
        input_paths=(),
        output_path=tmp_path / "001 - Unknown.adf",
        verify_amiga_dos=False,
        repair=True,
        desperate_repair=False,
        dry_run=True,
        vbs_mode="sum",
        _vbs_track_dumps=(),
        _disk_label="   ",
        _allow_output_label_override=True,
    )

    assert summary.label == "Workbench"
    assert summary.output_path.name == "001 - Workbench [b 0-879,891-1759].adf"


def test_merge_vbs_to_adf_appends_interrupted_suffix_before_missing_sector_range(monkeypatch, tmp_path: Path):
    merged_track = SimpleNamespace(
        group_key=0,
        track_nr=0,
        raw_track=b"\x00" * (94 * 128 + 4),
        present_block_count=1,
        missing_block_count=93,
        selected_bad_checksum=0,
        selected_sum_checksum=0,
        selected_crc8_checksum=0,
        candidate_count=1,
        sectors=tuple(
            DecodedSector(sector_nr=index, track_nr=0, payload=b"\x00" * 512, checksum_ok=True)
            for index in range(SECTORS_PER_TRACK)
        ),
        repair_report=None,
    )

    monkeypatch.setattr(vbs_merge, "merge_vbs_dumps", lambda dumps, **kwargs: (merged_track,))

    summary = decode_pipeline._merge_vbs_to_adf(
        input_paths=(),
        output_path=tmp_path / "023 - Gobliiins1.adf",
        verify_amiga_dos=False,
        repair=True,
        desperate_repair=False,
        dry_run=True,
        vbs_mode="sum",
        _vbs_track_dumps=(),
        _disk_label="Gobliiins1",
        _allow_output_label_override=True,
        _interrupted=True,
    )

    assert summary.output_path.name == "023 - Gobliiins1 [interrupted][b 11-1759].adf"


def test_merge_vbs_to_adf_appends_quarterback_backup_disk_tag_to_output_name(monkeypatch, tmp_path: Path):
    quarterback_sector = b"Qb01" + (b"\x00" * (512 - 4))
    merged_track = SimpleNamespace(
        group_key=0,
        track_nr=0,
        raw_track=b"\x00" * (94 * 128 + 4),
        present_block_count=1,
        missing_block_count=93,
        selected_bad_checksum=0,
        selected_sum_checksum=0,
        selected_crc8_checksum=0,
        candidate_count=1,
        sectors=tuple(
            DecodedSector(
                sector_nr=index,
                track_nr=0,
                payload=quarterback_sector if index == 0 else b"\x00" * 512,
                checksum_ok=True,
            )
            for index in range(SECTORS_PER_TRACK)
        ),
        repair_report=None,
    )

    monkeypatch.setattr(vbs_merge, "merge_vbs_dumps", lambda dumps, **kwargs: (merged_track,))

    summary = decode_pipeline._merge_vbs_to_adf(
        input_paths=(),
        output_path=tmp_path / "082 - Lotustri.hd - Lotustr1.adf",
        verify_amiga_dos=False,
        repair=True,
        desperate_repair=False,
        dry_run=True,
        vbs_mode="sum",
        _vbs_track_dumps=(),
        _disk_label="Lotustri.hd - Lotustr1",
        _allow_output_label_override=True,
    )

    assert summary.output_path.name == ("082 - Lotustri.hd - Lotustr1 (Quarterback 5-6 backup)(Disk 01)[b 11-1759].adf")


def test_merge_vbs_to_adf_uses_filtered_candidate_count_for_phase2_slots(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    def make_block(*, block_number: int, checksum_delta: int = 0) -> DecodedBlock:
        block_high = (block_number >> 8) & 0xFF
        block_low = block_number & 0xFF
        data = b"\x00" * 64
        checksum = (block_high + block_low + sum(data) + checksum_delta) & 0xFF
        return DecodedBlock(
            header_sync=MatchResult(HEADERSYNC0, 0),
            checksum=MatchResult(checksum, 0),
            block_high=MatchResult(block_high, 0),
            block_low=MatchResult(block_low, 0),
            data=data,
        )

    merged_track = SimpleNamespace(
        group_key=0,
        track_nr=0,
        raw_track=b"\xff" * (94 * 128 + 4),
        present_block_count=2,
        missing_block_count=92,
        selected_bad_checksum=1,
        selected_sum_checksum=1,
        selected_crc8_checksum=0,
        candidate_count=288,
        candidate_blocks={
            0: (make_block(block_number=0),),
            1: (make_block(block_number=1, checksum_delta=1),),
        },
        sectors=tuple(
            DecodedSector(sector_nr=index, track_nr=0, payload=b"\x00" * 512, checksum_ok=True) for index in range(11)
        ),
        repair_report=None,
    )

    monkeypatch.setattr(vbs_merge, "merge_vbs_dumps", lambda dumps, **kwargs: (merged_track,))

    decode_pipeline._merge_vbs_to_adf(
        input_paths=(),
        output_path=tmp_path / "filtered.adf",
        verify_amiga_dos=False,
        repair=True,
        desperate_repair=False,
        dry_run=True,
        vbs_mode="auto",
        _vbs_track_dumps=(),
        _disk_label="Test Disk",
    )

    captured = capsys.readouterr().out

    assert "Track 000 (T00.0): Blocks 2/94 | CRC 1/2 | Sectors 11/11" in captured
    assert "Details:" not in captured
