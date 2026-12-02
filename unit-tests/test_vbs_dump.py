from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

import vbsdecode.constants as constants_module
from vbsdecode import _phase1_vbs_dump as phase1_vbs_dump
from vbsdecode import _vbs_merge as vbs_merge_module
from vbsdecode._decode_types import _MergeResult
from vbsdecode._phase1_disk_pipeline import _phase2_dump_result
from vbsdecode._vbs_merge import (
    MergedVbsTrack,
    RepairedBlockEntry,
    _known_sector_quality_key,
    _merged_track_quality_key,
    bad_sector_list_from_dump,
    merge_vbs_dumps,
    repair_merged_tracks_dos_crc,
    repaired_block_entries_from_track,
)
from vbsdecode.block_decode import DecodedBlock, MatchResult, set_active_checksum_mode
from vbsdecode.compressed_io import decode_text_bytes
from vbsdecode.constants import SECTOR_SIZE, SECTORS_PER_TRACK
from vbsdecode.encoder.carrier_encode import compute_block_checksum
from vbsdecode.encoder.mfm_encode import format_amiga_sector
from vbsdecode.floppy_restore import (
    BlockSelectionInfo,
    DecodedSector,
    SelectionRepairPass,
    SelectionRepairReport,
    decode_track_sectors,
    mfm_data_checksum,
)
from vbsdecode.vbs_dump import (
    VBS_DUMP_VERSION,
    VbsDiskDump,
    VbsFrameReport,
    VbsFrameSlotError,
    VbsTrackDump,
    block_from_dict,
    block_to_dict,
    disk_dump_from_dict,
    load_vbs_dump,
    write_vbs_dump,
)


def test_report_metadata_roundtrip(tmp_path):
    metadata = {
        "backup_type": "Floppy",
        "start": {"time": "00:10", "frame": 250},
        "end": {"time": "00:20", "frame": 500},
        "sampling_time_seconds": 12.5,
        "assembling_time_seconds": 2.5,
        "restore_time_seconds": 15.0,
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
    path = tmp_path / "test.vbss"
    write_vbs_dump(path, dump)
    loaded = load_vbs_dump(path)
    assert loaded.report_metadata == metadata
    assert loaded.version == VBS_DUMP_VERSION


def test_phase2_sector_checksum_reasons_roundtrip(tmp_path):
    result = _MergeResult(
        output_path=tmp_path / "test.adf",
        bad_sector_list=((0, 0), (0, 2), (153, 7)),
        mfm_bad_sector_list=((0, 2),),
        dos_bad_sector_list=((0, 0), (0, 2), (153, 7)),
    )
    dump = VbsDiskDump(
        label="Test",
        source_path="test.avi",
        first_data_frame=100,
        detected_vbs_version="1.0",
        invocation=None,
        tracks=(),
        phase2_result=_phase2_dump_result(result),
    )
    path = tmp_path / "test.vbss"
    write_vbs_dump(path, dump)
    loaded = load_vbs_dump(path)
    assert loaded.phase2_result == {
        "bad_sectors": [[0, 0], [0, 2], [153, 7]],
        "mfm_bad_sectors": [[0, 2]],
        "dos_bad_sectors": [[0, 0], [0, 2], [153, 7]],
        "missing_sectors": [],
        "bad_unused_sectors": [],
        "unconfirmed_sectors": [],
    }
    assert loaded.version == 1


def _make_block(block_number: int, *, checksum: int = 1, fill: int = 0) -> DecodedBlock:
    return DecodedBlock(
        header_sync=MatchResult(0x2A, 0),
        checksum=MatchResult(checksum, 0),
        block_high=MatchResult((block_number >> 8) & 0xFF, 0),
        block_low=MatchResult(block_number & 0xFF, 0),
        data=bytes([fill]) * 64,
    )


def _make_crc8_block(block_number: int, *, fill: int, checksum_ok: bool) -> DecodedBlock:
    data = bytes([fill]) * 64
    checksum = compute_block_checksum(block_number, data, mode="crc8")
    if not checksum_ok:
        checksum ^= 0x01
    return DecodedBlock(
        header_sync=MatchResult(0x2A, 0),
        checksum=MatchResult(checksum, 0),
        block_high=MatchResult((block_number >> 8) & 0xFF, 0),
        block_low=MatchResult(block_number & 0xFF, 0),
        data=data,
    )


def _write_raw_sector(raw: bytearray, slot_index: int, *, track_nr: int, sector_nr: int, payload: bytes) -> None:
    sector = format_amiga_sector(track_nr, sector_nr, payload)
    start = slot_index * SECTOR_SIZE
    raw[start + 4 : start + SECTOR_SIZE] = sector[4:]


def test_known_sector_repair_requires_matching_stored_mfm_checksum() -> None:
    fixture_path = Path(__file__).parent / "fixtures" / "known-sector" / "alien-breed-ii-sector-0725-d34.bin"
    corrupted_payload = fixture_path.read_bytes()
    sectors = (
        DecodedSector(
            sector_nr=0,
            track_nr=0,
            payload=corrupted_payload,
            checksum_ok=False,
            stored_data_checksum=0,
        ),
        DecodedSector(
            sector_nr=1,
            track_nr=0,
            payload=corrupted_payload,
            checksum_ok=False,
            stored_data_checksum=1,
        ),
        DecodedSector(
            sector_nr=2,
            track_nr=0,
            payload=corrupted_payload,
            checksum_ok=True,
            stored_data_checksum=0,
        ),
    )

    repaired, repaired_sector_nrs = vbs_merge_module._repair_known_sector_payloads(sectors, enabled=True)

    assert repaired_sector_nrs == (0, 2)
    assert repaired[0].checksum_ok
    assert repaired[0].payload != corrupted_payload
    assert not repaired[1].checksum_ok
    assert repaired[1].payload == corrupted_payload
    assert repaired[2].checksum_ok
    assert repaired[2].payload != corrupted_payload


def test_known_sector_repair_repairs_xcopy_checksum_collision() -> None:
    expected_payload = b"(W)XCOPY" * 64
    corrupted_payload = bytearray(expected_payload)
    corrupted_payload[75] = 0x0C
    corrupted_payload[83] = 0x0C
    sectors = (
        DecodedSector(
            sector_nr=0,
            track_nr=115,
            payload=bytes(corrupted_payload),
            checksum_ok=True,
            stored_data_checksum=0,
        ),
    )

    repaired, repaired_sector_nrs = vbs_merge_module._repair_known_sector_payloads(sectors, enabled=True)

    assert repaired_sector_nrs == (0,)
    assert repaired[0].checksum_ok
    assert repaired[0].payload == expected_payload


def test_known_sector_repair_retains_checksum_valid_constant_collision() -> None:
    expected_payload = b"\x00" * 512
    corrupted_payload = bytearray(expected_payload)
    corrupted_payload[:15] = b"\x5a" * 15
    sectors = (
        DecodedSector(
            sector_nr=0,
            track_nr=115,
            payload=bytes(corrupted_payload),
            checksum_ok=True,
            stored_data_checksum=0,
        ),
    )

    repaired, repaired_sector_nrs = vbs_merge_module._repair_known_sector_payloads(sectors, enabled=True)

    assert repaired_sector_nrs == ()
    assert repaired[0].checksum_ok
    assert repaired[0].payload == bytes(corrupted_payload)


def test_known_pattern_quality_prefers_exact_payload_over_repaired_payload() -> None:
    expected_payload = b"(W)XCOPY" * 64
    corrupted_payload = bytearray(expected_payload)
    corrupted_payload[330] = 0x21
    corrupted_payload[331] = 0x5A
    corrupted_payload[338] = 0x21
    corrupted_payload[339] = 0x5A
    stored_data_checksum = mfm_data_checksum(expected_payload)

    exact_track = MergedVbsTrack(
        group_key=52,
        track_nr=52,
        raw_track=b"",
        present_block_count=94,
        missing_block_count=0,
        selected_bad_checksum=0,
        selected_sum_checksum=0,
        selected_crc8_checksum=0,
        candidate_count=1,
        sectors=(
            DecodedSector(
                sector_nr=4,
                track_nr=52,
                payload=expected_payload,
                checksum_ok=True,
                stored_data_checksum=stored_data_checksum,
            ),
        ),
        known_sector_repair_enabled=True,
        known_sector_quality=_known_sector_quality_key(
            (
                DecodedSector(
                    sector_nr=4,
                    track_nr=52,
                    payload=expected_payload,
                    checksum_ok=True,
                    stored_data_checksum=stored_data_checksum,
                ),
            )
        ),
    )
    repaired_track = replace(
        exact_track,
        sectors=(replace(exact_track.sectors[0], payload=bytes(corrupted_payload)),),
        known_sector_quality=_known_sector_quality_key(
            (
                DecodedSector(
                    sector_nr=4,
                    track_nr=52,
                    payload=bytes(corrupted_payload),
                    checksum_ok=True,
                    stored_data_checksum=stored_data_checksum,
                ),
            )
        ),
    )

    assert _merged_track_quality_key(exact_track, verify_amiga_dos=False) < _merged_track_quality_key(
        repaired_track,
        verify_amiga_dos=False,
    )


def test_same_source_track_group_combines_observations_in_quality_order(monkeypatch) -> None:
    track_dumps = tuple(
        VbsTrackDump(
            source_track_index=7,
            start_frame=start_frame,
            track_nr=52,
            present_block_count=0,
            missing_block_count=0,
            selected_bad_checksum=0,
            selected_sum_checksum=0,
            selected_crc8_checksum=0,
            blocks=(),
        )
        for start_frame in (100, 200)
    )
    captured_orders: list[tuple[int, ...]] = []

    def fake_merge(*, track_group, **kwargs):
        del kwargs
        captured_orders.append(tuple(track.start_frame for track in track_group))
        is_combined = len(track_group) > 1
        return MergedVbsTrack(
            group_key=52,
            track_nr=52,
            raw_track=b"",
            present_block_count=0,
            missing_block_count=0,
            selected_bad_checksum=0 if is_combined or track_group[0].start_frame == 200 else 1,
            selected_sum_checksum=0,
            selected_crc8_checksum=0,
            candidate_count=len(track_group),
            sectors=(),
        )

    monkeypatch.setattr(vbs_merge_module, "_merge_single_file_source_track_group", fake_merge)

    merged = vbs_merge_module._merge_single_file_track_group(
        group_key=52,
        track_group=track_dumps,
        repair=True,
        desperate_repair=True,
        repair_blocks=None,
        block_selection="vbss",
        verify_amiga_dos=False,
        repair_budget=None,
        quiet_repair=False,
    )

    assert merged is not None
    assert merged.candidate_count == 2
    assert captured_orders == [(100,), (200,), (200, 100)]


def test_repeat_candidate_families_use_active_ntsc_frames_per_track() -> None:
    original_video_system = constants_module.VIDEO_SYSTEM
    try:
        constants_module.set_video_system("ntsc")
        blocks = tuple(_make_block(block_number) for block_number in range(24))
        track = VbsTrackDump(
            source_track_index=0,
            start_frame=0,
            track_nr=0,
            present_block_count=len(blocks),
            missing_block_count=0,
            selected_bad_checksum=0,
            selected_sum_checksum=0,
            selected_crc8_checksum=0,
            blocks=blocks,
            frame_reports=tuple(
                VbsFrameReport(
                    frame_number=frame_number,
                    start_index=frame_number,
                    block_count=1,
                )
                for frame_number in range(24)
            ),
        )

        families = vbs_merge_module._repeat_candidate_families(track)

        assert [len(indices) for indices, _blocks in families] == [8, 8, 8]
        assert [indices[0] for indices, _blocks in families] == [0, 8, 16]
    finally:
        constants_module.set_video_system(original_video_system)


def test_merge_raw_tracks_uses_mfm_header_sector_numbers_for_physical_slots() -> None:
    raw_size = SECTOR_SIZE * SECTORS_PER_TRACK + 4
    base = bytearray([0xFF]) * raw_size
    alternate = bytearray([0xFF]) * raw_size

    _write_raw_sector(base, 0, track_nr=0, sector_nr=1, payload=b"A" * 512)
    _write_raw_sector(base, 3, track_nr=0, sector_nr=0, payload=b"B" * 512)
    base[3 * SECTOR_SIZE + 100] ^= 0xFF

    _write_raw_sector(alternate, 0, track_nr=0, sector_nr=1, payload=b"A" * 512)
    _write_raw_sector(alternate, 7, track_nr=0, sector_nr=0, payload=b"C" * 512)

    merged = vbs_merge_module._merge_raw_tracks_at_sector_level([bytes(base), bytes(alternate)])

    sectors = decode_track_sectors(merged)
    assert sectors[0].sector_nr == 0
    assert sectors[0].checksum_ok
    assert sectors[0].payload == b"C" * 512
    assert sectors[1].sector_nr == 1
    assert sectors[1].checksum_ok
    assert sectors[1].payload == b"A" * 512


def test_vbs_disk_dump_roundtrip_preserves_aggregate_data_distance(tmp_path: Path):
    path = tmp_path / "test-dd.vbss"
    block = DecodedBlock(
        header_sync=MatchResult(0x2A, 1),
        checksum=MatchResult(7, 2),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(5, 0),
        data=b"\x01" * 64,
        data_distances=tuple(range(64)),
    )
    extra_block = _make_block(6, checksum=6, fill=6)
    dump = VbsDiskDump(
        label="Test Disk",
        source_path="capture.avi",
        first_data_frame=0,
        detected_vbs_version="2.x+",
        invocation=None,
        tracks=(
            VbsTrackDump(
                source_track_index=0,
                start_frame=0,
                track_nr=0,
                present_block_count=1,
                missing_block_count=93,
                selected_bad_checksum=0,
                selected_sum_checksum=0,
                selected_crc8_checksum=1,
                blocks=(block,),
                extra_candidate_blocks=(extra_block,),
            ),
        ),
    )
    write_vbs_dump(path, dump)
    loaded = load_vbs_dump(path)
    assert loaded.tracks[0].blocks[0].data_distances == ()
    assert loaded.tracks[0].blocks[0].data_distance_sum == sum(range(64))
    assert loaded.tracks[0].blocks[0].average_data_distance == sum(range(64)) / 64
    assert loaded.tracks[0].extra_candidate_blocks == (extra_block,)


def test_vbs_disk_dump_accepts_legacy_version_12() -> None:
    dump = disk_dump_from_dict(
        {
            "format": "vbsdecode-disk-dump",
            "version": 12,
            "backup_label": "Legacy dump",
            "source_path": "capture.avi",
            "first_data_frame": None,
            "detected_vbs_version": "1.0",
            "invocation": None,
            "disk_identification": None,
            "tracks": [],
        }
    )

    assert dump.version == VBS_DUMP_VERSION
    assert dump.source_version == 12


def test_vbs_disk_dump_accepts_any_previous_version() -> None:
    dump = disk_dump_from_dict(
        {
            "format": "vbsdecode-disk-dump",
            "version": 99,
            "backup_label": "Previous dump",
            "source_path": "capture.avi",
            "first_data_frame": None,
            "detected_vbs_version": "1.0",
            "invocation": None,
            "disk_identification": None,
            "tracks": [],
        }
    )

    assert dump.version == VBS_DUMP_VERSION
    assert dump.source_version == 99


def test_vbs_disk_dump_roundtrip_preserves_out_of_range_expected_block_number(tmp_path: Path):
    path = tmp_path / "expected-block-number.vbss"
    frame_reports = (
        VbsFrameReport(
            frame_number=100,
            start_index=0,
            block_count=2,
            slot_errors=(
                VbsFrameSlotError("Out of range", 0, 24),
                VbsFrameSlotError("Out of range", 1, None),
            ),
        ),
    )
    dump = VbsDiskDump(
        label="Test Disk",
        source_path="capture.avi",
        first_data_frame=100,
        detected_vbs_version="1.x",
        invocation=None,
        tracks=(
            VbsTrackDump(
                source_track_index=0,
                start_frame=100,
                track_nr=0,
                present_block_count=0,
                missing_block_count=94,
                selected_bad_checksum=0,
                selected_sum_checksum=0,
                selected_crc8_checksum=0,
                blocks=(),
                frame_reports=frame_reports,
            ),
        ),
    )

    write_vbs_dump(path, dump)
    loaded = load_vbs_dump(path)

    assert loaded.tracks[0].frame_reports[0].slot_errors == frame_reports[0].slot_errors


def test_block_to_dict_stores_aggregate_data_distance() -> None:
    block = DecodedBlock(
        header_sync=MatchResult(0x2A, 1),
        checksum=MatchResult(7, 2),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(5, 0),
        data=b"\x01" * 64,
        data_distances=tuple(range(64)),
    )

    payload = block_to_dict(block)

    assert payload["dds"] == sum(range(64))
    assert "dd" not in payload
    assert "ddi" not in payload
    round_trip = block_from_dict(dict(payload))
    assert round_trip.data_distances == ()
    assert round_trip.data_distance_sum == sum(range(64))


def test_block_dict_roundtrip_preserves_repair_actions() -> None:
    block = DecodedBlock(
        header_sync=MatchResult(0x02, 10),
        checksum=MatchResult(0x07, 12),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(5, 0),
        data=b"\x01" * 64,
        repair_actions=("sync", "checksum"),
    )

    payload = block_to_dict(block)

    assert block_from_dict(dict(payload)).repair_actions == ("sync", "checksum")


def test_trim_serialized_trailing_frame_reports_trims_unselected_trailing_copy() -> None:
    # A trailing frame that only holds an unselected (noisy) copy of an already
    # covered block number is trimmed; the dump keeps up to the last selected block.
    selected_block = _make_block(0, checksum=0x10, fill=0x10)
    trailing_repeat_block = _make_block(0, checksum=0x20, fill=0x20)
    frame_reports = (
        SimpleNamespace(blocks=(selected_block,)),
        SimpleNamespace(blocks=(trailing_repeat_block,)),
    )

    trimmed = phase1_vbs_dump._trim_serialized_trailing_frame_reports(frame_reports, (selected_block,))

    assert trimmed == frame_reports[:1]


@pytest.mark.parametrize("checksum_mode", ("sum", "crc8"))
def test_phase1_dump_records_track_repeat_and_status_after_dropped_frames(monkeypatch, checksum_mode):
    from vbsdecode import _observation_groups, block_decode
    from vbsdecode._track_reporting import _infer_track_block_layout
    from vbsdecode.floppy_restore import describe_track_block_selection, select_best_track_blocks

    monkeypatch.setattr(_observation_groups, "_pass_track_nr", lambda blocks: blocks[0].data[0])
    monkeypatch.setattr(block_decode, "_ACTIVE_CHECKSUM_MODE", checksum_mode)
    blocks = []
    reports = []
    phases = ((0, 6, 7), (32, 6, 7), (0, 11, 7), (0, 0, 7), (0, 6, 8))
    for frame_number, (base, rotation, track_nr) in enumerate(phases):
        frame_blocks = tuple(
            replace(
                _make_block(
                    base + (slot + rotation) % 16,
                    checksum=compute_block_checksum(
                        base + (slot + rotation) % 16, bytes([track_nr]) * 64, mode=checksum_mode
                    ),
                    fill=track_nr,
                ),
                header_sync=MatchResult(constants_module.HEADERSYNC0, 0),
            )
            for slot in range(16)
        )
        reports.append(
            SimpleNamespace(
                frame_number=frame_number,
                start_index=len(blocks),
                blocks=frame_blocks,
                empty_slot_indices=(),
                frame_top=None,
                slot_errors=(),
            )
        )
        blocks.extend(frame_blocks)
    result = SimpleNamespace(
        detected_track_nr=7,
        track_index=0,
        start_frame=0,
        blocks=tuple(blocks),
        frame_reports=tuple(reports),
        present_block_count=48,
        missing_block_count=46,
        selected_bad_checksum=0,
        selected_sum_checksum=48,
        selected_crc8_checksum=0,
    )
    context = phase1_vbs_dump._Phase1TrackDumpBuildContext(
        serialize_selected_blocks_only=False,
        block_selection="vbss",
        select_best_track_blocks=select_best_track_blocks,
        infer_track_block_layout=_infer_track_block_layout,
        canonicalize_vbs_slot_errors=lambda report, *_args: report.slot_errors,
        describe_track_block_selection=describe_track_block_selection,
    )

    dump = phase1_vbs_dump._build_phase1_track_dump(result, context=context).track_dump

    assert [report.decoded_track_nr for report in dump.frame_reports] == [7, 7, 7, 7, 8]
    assert [report.repeat_number for report in dump.frame_reports] == [1, 1, 2, 3, 1]
    assert all(report.slot_statuses == ("ok",) * 16 for report in dump.frame_reports)
    assert all(not info.eligible for info in dump.block_selection_infos[-16:])


def test_dump_sector_numbers_follow_checked_mfm_headers(monkeypatch):
    rotation = (7, 8, 9, 10, 0, 1, 2, 3, 4, 5, 6)
    raw_track = b"".join(format_amiga_sector(0, number, bytes([number]) * 512) for number in rotation)
    monkeypatch.setattr(
        phase1_vbs_dump, "_assemble_selected_track_blocks", lambda _blocks: SimpleNamespace(raw_track=raw_track)
    )
    assert phase1_vbs_dump._track_sector_numbers((), (), 0) == rotation
    assert phase1_vbs_dump._track_sector_numbers((), (), 1) == (None,) * 11


def test_phase2_selection_preserves_frame_blocks_and_appends_repair():
    from vbsdecode.floppy_restore import describe_track_block_selection

    original = replace(_make_block(0), header_sync=MatchResult(constants_module.HEADERSYNC0, 0))
    repaired = replace(original, data=bytes([1]) * 64)
    track = VbsTrackDump(
        source_track_index=0,
        start_frame=100,
        track_nr=0,
        present_block_count=1,
        missing_block_count=93,
        selected_bad_checksum=0,
        selected_sum_checksum=1,
        selected_crc8_checksum=0,
        blocks=(original,),
        block_selection_infos=describe_track_block_selection((original,)),
        frame_reports=(VbsFrameReport(frame_number=100, start_index=0, block_count=1),),
    )
    updated = phase1_vbs_dump._apply_phase2_track_selection(track, {0: repaired})
    assert updated.blocks == (original, repaired)
    assert [info.selected for info in updated.block_selection_infos] == [False, True]
    assert updated.frame_reports == track.frame_reports


def test_vbs_disk_dump_roundtrip(tmp_path: Path):
    path = tmp_path / "test-disk.vbss"
    block = _make_block(5, checksum=5)
    dump = VbsDiskDump(
        label="Test Disk",
        source_path="capture.avi",
        first_data_frame=123,
        detected_vbs_version="2.x+",
        invocation={"save_vbs": True},
        tracks=(
            VbsTrackDump(
                source_track_index=1,
                start_frame=141,
                track_nr=7,
                present_block_count=1,
                missing_block_count=93,
                selected_bad_checksum=0,
                selected_sum_checksum=1,
                selected_crc8_checksum=0,
                blocks=(block,),
                frame_reports=(
                    VbsFrameReport(
                        141,
                        0,
                        1,
                        decoded_track_nr=7,
                        repeat_number=3,
                        slot_statuses=("ok",),
                    ),
                ),
            ),
        ),
    )

    write_vbs_dump(path, dump)

    assert load_vbs_dump(path) == dump


def test_vbs_disk_dump_writes_zstd_compressed_json(tmp_path: Path) -> None:
    path = tmp_path / "test-zstd.vbss"
    dump = VbsDiskDump(
        label="Test Disk",
        source_path="capture.avi",
        first_data_frame=123,
        detected_vbs_version="2.x+",
        invocation=None,
        tracks=(),
    )

    write_vbs_dump(path, dump)

    raw = path.read_bytes()
    assert raw[:4] == b"\x28\xb5\x2f\xfd"
    payload = json.loads(decode_text_bytes(raw))
    assert payload["format"] == "vbsdecode-disk-dump"
    assert payload["version"] == 1


def test_vbs_disk_dump_roundtrip_preserves_disk_identification(tmp_path: Path) -> None:
    path = tmp_path / "test-identification.vbss"
    dump = VbsDiskDump(
        label="Test Disk",
        source_path="capture.avi",
        first_data_frame=123,
        detected_vbs_version="2.x+",
        invocation={"id": True},
        tracks=(),
        resolved_label="Test Disk (resolved)",
        disk_identification={
            "md5": "0123456789abcdef0123456789abcdef",
            "adf_crc32": "1234abcd",
            "match_count": 1,
            "matches": [
                {
                    "game_name": "Test Disk",
                    "rom_name": "test.adf",
                    "source_dat": "sample.dat",
                }
            ],
            "tosec": {
                "match_count": 1,
                "matches": [
                    {
                        "game_name": "Test Disk",
                        "rom_name": "test.adf",
                        "source_dat": "sample.dat",
                    }
                ],
            },
            "selected_source": "tosec",
            "selected_label": "Test Disk",
        },
    )

    write_vbs_dump(path, dump)

    loaded = load_vbs_dump(path)

    assert loaded == dump
    assert loaded.backup_label == "Test Disk"
    assert loaded.resolved_label == "Test Disk (resolved)"


def test_vbs_disk_dump_roundtrip_preserves_block_selection_infos(tmp_path: Path):
    path = tmp_path / "test-selection.vbss"
    block = _make_block(5, checksum=5)
    info = BlockSelectionInfo(
        mode="vbs",
        eligible=True,
        selected=True,
        candidate_count=2,
        candidate_rank=1,
        selection_reason="first checksum-valid read",
        checksum_ok=True,
        checksum_kind="sum",
        checksum_distance=0,
        header_distance=0,
        average_data_distance=0.0,
        plausibility_score=1.0,
    )
    dump = VbsDiskDump(
        label="Test Disk",
        source_path="capture.avi",
        first_data_frame=123,
        detected_vbs_version="2.x+",
        invocation={"block_selection": "vbs"},
        tracks=(
            VbsTrackDump(
                source_track_index=1,
                start_frame=141,
                track_nr=7,
                present_block_count=1,
                missing_block_count=93,
                selected_bad_checksum=0,
                selected_sum_checksum=1,
                selected_crc8_checksum=0,
                blocks=(block,),
                block_selection="vbs",
                block_selection_infos=(info,),
            ),
        ),
    )

    write_vbs_dump(path, dump)

    loaded = load_vbs_dump(path)

    assert loaded.tracks[0].block_selection == "vbs"
    assert loaded.tracks[0].block_selection_infos == (info,)


def test_public_integration_dump_persists_block_selection_infos():
    path = Path(__file__).parent / "fixtures" / "integration" / "noisy-rabbit.vbss"

    dump = load_vbs_dump(path)

    assert dump.tracks
    assert all(len(track.block_selection_infos) == len(track.blocks) for track in dump.tracks)


def test_blocks_with_out_of_range_candidates_cached_per_track(monkeypatch) -> None:
    calls = {"zero_run": 0, "repeat": 0}

    def fake_zero_run_candidates(track: VbsTrackDump) -> frozenset[int]:
        calls["zero_run"] += 1
        return frozenset()

    def fake_conflicting_repeat_candidates(
        track: VbsTrackDump,
        *,
        repair: bool = True,
        desperate_repair: bool = True,
    ) -> frozenset[int]:
        del repair, desperate_repair
        calls["repeat"] += 1
        return frozenset()

    block = _make_block(5, checksum=5)
    track = VbsTrackDump(
        source_track_index=1,
        start_frame=141,
        track_nr=7,
        present_block_count=1,
        missing_block_count=93,
        selected_bad_checksum=0,
        selected_sum_checksum=1,
        selected_crc8_checksum=0,
        blocks=(block,),
    )

    vbs_merge_module._candidate_blocks_with_observation_groups.cache_clear()
    monkeypatch.setattr(vbs_merge_module, "_false_positive_zero_run_candidate_indices", fake_zero_run_candidates)
    monkeypatch.setattr(vbs_merge_module, "_conflicting_repeat_candidate_indices", fake_conflicting_repeat_candidates)
    try:
        first = vbs_merge_module._blocks_with_out_of_range_candidates(track)
        second = vbs_merge_module._blocks_with_out_of_range_candidates(track)
    finally:
        vbs_merge_module._candidate_blocks_with_observation_groups.cache_clear()

    assert first == (block,)
    assert second == first
    assert calls == {"zero_run": 1, "repeat": 1}


def test_bad_sector_list_from_dump_reconstructs_unique_bad_sectors(monkeypatch):
    blocks_a = (_make_block(5, checksum=5),)
    blocks_b = (_make_block(6, checksum=6),)
    dump = VbsDiskDump(
        label="Test Disk",
        source_path="capture.avi",
        first_data_frame=123,
        detected_vbs_version="2.x+",
        invocation=None,
        tracks=(
            VbsTrackDump(
                source_track_index=1,
                start_frame=141,
                track_nr=7,
                present_block_count=1,
                missing_block_count=93,
                selected_bad_checksum=0,
                selected_sum_checksum=1,
                selected_crc8_checksum=0,
                blocks=blocks_a,
            ),
            VbsTrackDump(
                source_track_index=2,
                start_frame=159,
                track_nr=9,
                present_block_count=1,
                missing_block_count=93,
                selected_bad_checksum=0,
                selected_sum_checksum=1,
                selected_crc8_checksum=0,
                blocks=blocks_b,
            ),
        ),
    )

    def fake_assemble(
        blocks, *, block_selection, repair, desperate_repair, quiet_repair, repair_budget=None, **_kwargs
    ):
        assert block_selection == "vbss"
        assert repair is True
        assert desperate_repair is False
        assert quiet_repair is True
        return SimpleNamespace(raw_track=b"A" if blocks is blocks_a else b"B")

    def fake_decode(raw_track, **_kwargs):
        if raw_track == b"A":
            return (
                DecodedSector(sector_nr=1, track_nr=130, payload=b"", checksum_ok=False),
                DecodedSector(sector_nr=1, track_nr=130, payload=b"", checksum_ok=False),
                DecodedSector(sector_nr=2, track_nr=130, payload=b"", checksum_ok=True),
            )
        return (
            DecodedSector(sector_nr=4, track_nr=129, payload=b"", checksum_ok=False),
            DecodedSector(sector_nr=5, track_nr=-1, payload=b"", checksum_ok=False),
            DecodedSector(sector_nr=6, track_nr=160, payload=b"", checksum_ok=False),
        )

    monkeypatch.setattr(vbs_merge_module, "_assemble_track_from_blocks_for_mode", fake_assemble)
    monkeypatch.setattr(vbs_merge_module, "decode_track_sectors", fake_decode)

    assert bad_sector_list_from_dump(dump) == ((129, 4), (130, 1))


def test_repaired_block_entries_from_track_includes_selected_repairs_and_remaps():
    selected_repaired = DecodedBlock(
        header_sync=MatchResult(0x4489, 0),
        checksum=MatchResult(5, 0),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(5, 0),
        data=b"\x01" * 64,
        repair_actions=("sync",),
    )
    out_of_range = DecodedBlock(
        header_sync=MatchResult(0x4489, 0),
        checksum=MatchResult(9, 0),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(200, 0),
        data=b"\x02" * 64,
    )
    track = VbsTrackDump(
        source_track_index=3,
        start_frame=100,
        track_nr=7,
        present_block_count=2,
        missing_block_count=92,
        selected_bad_checksum=0,
        selected_sum_checksum=2,
        selected_crc8_checksum=0,
        blocks=(selected_repaired, out_of_range),
        frame_reports=(
            VbsFrameReport(
                frame_number=100,
                start_index=0,
                block_count=2,
                slot_errors=(VbsFrameSlotError("Out of range", 1, 6),),
            ),
        ),
    )

    entries = repaired_block_entries_from_track(track)

    assert entries == (
        RepairedBlockEntry(
            source_track_index=3,
            track_nr=7,
            frame_number=100,
            slot_index=0,
            block_number=5,
            repair_actions=("sync",),
            selected=False,
        ),
        RepairedBlockEntry(
            source_track_index=3,
            track_nr=7,
            frame_number=100,
            slot_index=1,
            block_number=6,
            repair_actions=("block number remap",),
            selected=False,
        ),
    )


def test_merge_vbs_dumps_combines_block_candidates(monkeypatch):
    block_a = _make_block(5, checksum=5)
    block_b = _make_block(6, checksum=6)
    dump_a = VbsDiskDump(
        label="Disk A",
        source_path="capture.avi",
        first_data_frame=100,
        detected_vbs_version="2.x+",
        invocation=None,
        tracks=(
            VbsTrackDump(
                source_track_index=3,
                start_frame=154,
                track_nr=7,
                present_block_count=1,
                missing_block_count=93,
                selected_bad_checksum=0,
                selected_sum_checksum=1,
                selected_crc8_checksum=0,
                blocks=(block_a,),
            ),
        ),
    )
    dump_b = VbsDiskDump(
        label="Disk A",
        source_path="capture.avi",
        first_data_frame=102,
        detected_vbs_version="2.x+",
        invocation=None,
        tracks=(
            VbsTrackDump(
                source_track_index=3,
                start_frame=172,
                track_nr=7,
                present_block_count=1,
                missing_block_count=93,
                selected_bad_checksum=0,
                selected_sum_checksum=1,
                selected_crc8_checksum=0,
                blocks=(block_b,),
            ),
        ),
    )

    raw_track = bytes(SECTOR_SIZE * SECTORS_PER_TRACK + 4)
    monkeypatch.setattr(
        "vbsdecode._vbs_merge.assemble_track_from_blocks",
        lambda blocks, repair=True, desperate_repair=False, quiet_repair=False, **_kwargs: SimpleNamespace(
            raw_track=raw_track, present_blocks=(5, 6), missing_blocks=tuple(range(92)), repair_report=None
        ),
    )
    monkeypatch.setattr(
        "vbsdecode._vbs_merge.decode_track_sectors",
        lambda raw_track, **_kwargs: tuple(
            DecodedSector(sector_nr=index, track_nr=7, payload=b"\x00" * 512, checksum_ok=True) for index in range(11)
        ),
    )
    monkeypatch.setattr("vbsdecode._vbs_merge.select_best_track_blocks", lambda blocks, **_kwargs: blocks)

    merged = merge_vbs_dumps((dump_a, dump_b))

    assert len(merged) == 1
    assert merged[0].track_nr == 7
    assert merged[0].candidate_count == 2
    assert merged[0].present_block_count == 2
    assert merged[0].selected_sum_checksum == 2


def test_merge_vbs_dumps_multi_file_groups_by_logical_track_number(monkeypatch):
    block_a = _make_block(5, checksum=5)
    block_b = _make_block(6, checksum=6)
    dump_a = VbsDiskDump(
        label="Disk A",
        source_path="capture-a.avi",
        first_data_frame=100,
        detected_vbs_version="2.x+",
        invocation=None,
        tracks=(
            VbsTrackDump(
                source_track_index=3,
                start_frame=154,
                track_nr=7,
                present_block_count=1,
                missing_block_count=93,
                selected_bad_checksum=0,
                selected_sum_checksum=1,
                selected_crc8_checksum=0,
                blocks=(block_a,),
            ),
        ),
    )
    dump_b = VbsDiskDump(
        label="Disk A",
        source_path="capture-b.avi",
        first_data_frame=102,
        detected_vbs_version="2.x+",
        invocation=None,
        tracks=(
            VbsTrackDump(
                source_track_index=4,
                start_frame=172,
                track_nr=7,
                present_block_count=1,
                missing_block_count=93,
                selected_bad_checksum=0,
                selected_sum_checksum=1,
                selected_crc8_checksum=0,
                blocks=(block_b,),
            ),
        ),
    )

    raw_track = bytes(SECTOR_SIZE * SECTORS_PER_TRACK + 4)
    monkeypatch.setattr(
        "vbsdecode._vbs_merge.assemble_track_from_blocks",
        lambda blocks, repair=True, desperate_repair=False, quiet_repair=False, **_kwargs: SimpleNamespace(
            raw_track=raw_track,
            present_blocks=tuple(block.normalized_block_number for block in blocks),
            missing_blocks=tuple(range(max(0, 94 - len(blocks)))),
            repair_report=None,
        ),
    )
    monkeypatch.setattr(
        "vbsdecode._vbs_merge.decode_track_sectors",
        lambda raw_track, **_kwargs: tuple(
            DecodedSector(sector_nr=index, track_nr=7, payload=b"\x00" * 512, checksum_ok=True) for index in range(11)
        ),
    )
    monkeypatch.setattr("vbsdecode._vbs_merge.select_best_track_blocks", lambda blocks, **_kwargs: blocks)

    merged = merge_vbs_dumps((dump_a, dump_b))

    assert len(merged) == 1
    assert merged[0].group_key == 7
    assert merged[0].track_nr == 7
    assert merged[0].candidate_count == 2


def test_merge_vbs_dumps_multi_file_uses_shared_block_pool_before_repair(monkeypatch):
    assemble_calls: list[tuple[int, ...]] = []
    block_a = _make_block(5, checksum=5, fill=0x11)
    block_b = _make_block(5, checksum=5, fill=0x22)
    dump_a = VbsDiskDump(
        label="Disk A",
        source_path="capture-a.avi",
        first_data_frame=100,
        detected_vbs_version="2.x+",
        invocation=None,
        tracks=(
            VbsTrackDump(
                source_track_index=3,
                start_frame=154,
                track_nr=7,
                present_block_count=1,
                missing_block_count=93,
                selected_bad_checksum=0,
                selected_sum_checksum=1,
                selected_crc8_checksum=0,
                blocks=(block_a,),
            ),
        ),
    )
    dump_b = VbsDiskDump(
        label="Disk A",
        source_path="capture-b.avi",
        first_data_frame=102,
        detected_vbs_version="2.x+",
        invocation=None,
        tracks=(
            VbsTrackDump(
                source_track_index=4,
                start_frame=172,
                track_nr=7,
                present_block_count=1,
                missing_block_count=93,
                selected_bad_checksum=0,
                selected_sum_checksum=1,
                selected_crc8_checksum=0,
                blocks=(block_b,),
            ),
        ),
    )

    def fake_assemble_track_from_blocks(blocks, repair=True, desperate_repair=False, quiet_repair=False, **kwargs):
        del repair, desperate_repair, quiet_repair, kwargs
        fills = tuple(sorted(block.normalized_data[0] for block in blocks))
        assemble_calls.append(fills)
        return SimpleNamespace(
            raw_track=bytes(fills),
            present_blocks=(5,),
            missing_blocks=tuple(range(93)),
            repair_report=None,
        )

    monkeypatch.setattr("vbsdecode._vbs_merge.assemble_track_from_blocks", fake_assemble_track_from_blocks)
    monkeypatch.setattr(
        "vbsdecode._vbs_merge.decode_track_sectors",
        lambda raw_track, **_kwargs: tuple(
            DecodedSector(sector_nr=index, track_nr=7, payload=raw_track[:1] * 512, checksum_ok=True)
            for index in range(11)
        ),
    )
    monkeypatch.setattr("vbsdecode._vbs_merge.select_best_track_blocks", lambda blocks, **_kwargs: blocks)

    merged = merge_vbs_dumps((dump_a, dump_b))

    assert len(merged) == 1
    assert assemble_calls == [(0x11, 0x22)]
    assert merged[0].candidate_count == 2


def test_merge_vbs_dumps_does_not_combine_candidates_across_source_track_indices(monkeypatch):
    assemble_calls: list[tuple[int, ...]] = []
    block_a = _make_block(5, checksum=5, fill=0x11)
    block_b = _make_block(5, checksum=5, fill=0x22)
    dump = VbsDiskDump(
        label="Disk A",
        source_path="capture.avi",
        first_data_frame=100,
        detected_vbs_version="2.x+",
        invocation=None,
        tracks=(
            VbsTrackDump(
                source_track_index=3,
                start_frame=154,
                track_nr=7,
                present_block_count=1,
                missing_block_count=93,
                selected_bad_checksum=0,
                selected_sum_checksum=1,
                selected_crc8_checksum=0,
                blocks=(block_a,),
            ),
            VbsTrackDump(
                source_track_index=4,
                start_frame=172,
                track_nr=7,
                present_block_count=1,
                missing_block_count=93,
                selected_bad_checksum=0,
                selected_sum_checksum=1,
                selected_crc8_checksum=0,
                blocks=(block_b,),
            ),
        ),
    )

    def fake_assemble_track_from_blocks(blocks, repair=True, desperate_repair=False, quiet_repair=False, **_kwargs):
        del repair, desperate_repair, quiet_repair
        fills = tuple(sorted(block.normalized_data[0] for block in blocks))
        assemble_calls.append(fills)
        return SimpleNamespace(
            raw_track=bytes(fills), present_blocks=(5,), missing_blocks=tuple(range(93)), repair_report=None
        )

    monkeypatch.setattr("vbsdecode._vbs_merge.assemble_track_from_blocks", fake_assemble_track_from_blocks)
    monkeypatch.setattr(
        "vbsdecode._vbs_merge.decode_track_sectors",
        lambda raw_track, **_kwargs: tuple(
            DecodedSector(sector_nr=index, track_nr=7, payload=raw_track[:1] * 512, checksum_ok=True)
            for index in range(11)
        ),
    )
    monkeypatch.setattr("vbsdecode._vbs_merge.select_best_track_blocks", lambda blocks, **_kwargs: blocks)

    merged = merge_vbs_dumps((dump,))

    assert len(merged) == 1
    assert merged[0].track_nr == 7
    assert merged[0].candidate_count == 1
    assert (0x11, 0x22) not in assemble_calls


def test_merge_vbs_dumps_single_dump_considers_duplicate_track_windows(monkeypatch):
    assemble_calls: list[tuple[int, ...]] = []
    block_a = _make_block(5, checksum=5, fill=0x11)
    block_b = _make_block(5, checksum=5, fill=0x22)
    dump = VbsDiskDump(
        label="Disk A",
        source_path="capture.avi",
        first_data_frame=100,
        detected_vbs_version="2.x+",
        invocation=None,
        tracks=(
            VbsTrackDump(
                source_track_index=3,
                start_frame=154,
                track_nr=7,
                present_block_count=1,
                missing_block_count=93,
                selected_bad_checksum=0,
                selected_sum_checksum=1,
                selected_crc8_checksum=0,
                blocks=(block_a,),
                extra_candidate_blocks=tuple(_make_block(10 + index, checksum=1, fill=index) for index in range(10)),
            ),
            VbsTrackDump(
                source_track_index=3,
                start_frame=160,
                track_nr=7,
                present_block_count=1,
                missing_block_count=93,
                selected_bad_checksum=0,
                selected_sum_checksum=1,
                selected_crc8_checksum=0,
                blocks=(block_b,),
                extra_candidate_blocks=(),
            ),
        ),
    )

    def fake_assemble_track_from_blocks(blocks, repair=True, desperate_repair=False, quiet_repair=False, **kwargs):
        del repair, desperate_repair, quiet_repair, kwargs
        fills = tuple(sorted(block.normalized_data[0] for block in blocks))
        assemble_calls.append(fills)
        return SimpleNamespace(
            raw_track=bytes(fills), present_blocks=(5,), missing_blocks=tuple(range(93)), repair_report=None
        )

    monkeypatch.setattr("vbsdecode._vbs_merge.assemble_track_from_blocks", fake_assemble_track_from_blocks)
    monkeypatch.setattr(
        "vbsdecode._vbs_merge.decode_track_sectors",
        lambda raw_track, **_kwargs: tuple(
            DecodedSector(sector_nr=index, track_nr=7, payload=raw_track[:1] * 512, checksum_ok=True)
            for index in range(11)
        ),
    )
    monkeypatch.setattr("vbsdecode._vbs_merge.select_best_track_blocks", lambda blocks, **_kwargs: blocks)

    merged = merge_vbs_dumps((dump,))

    assert len(merged) == 1
    assert merged[0].candidate_count == 1
    assert (0x11, 0x22) in assemble_calls


def test_merge_vbs_dumps_single_dump_checks_all_perfect_candidates_before_selecting(monkeypatch):
    dump = VbsDiskDump(
        label="Disk A",
        source_path="capture.avi",
        first_data_frame=100,
        detected_vbs_version="2.x+",
        invocation=None,
        tracks=(
            VbsTrackDump(
                source_track_index=3,
                start_frame=154,
                track_nr=7,
                present_block_count=1,
                missing_block_count=93,
                selected_bad_checksum=0,
                selected_sum_checksum=1,
                selected_crc8_checksum=0,
                blocks=(_make_block(5, checksum=5, fill=0x11),),
                extra_candidate_blocks=tuple(_make_block(20 + index, checksum=1, fill=index) for index in range(10)),
            ),
            VbsTrackDump(
                source_track_index=4,
                start_frame=160,
                track_nr=7,
                present_block_count=1,
                missing_block_count=93,
                selected_bad_checksum=0,
                selected_sum_checksum=1,
                selected_crc8_checksum=0,
                blocks=(_make_block(5, checksum=5, fill=0x22),),
                extra_candidate_blocks=(),
            ),
        ),
    )

    def fake_assemble_track_from_blocks(blocks, repair=True, desperate_repair=False, quiet_repair=False, **kwargs):
        del repair, desperate_repair, quiet_repair
        fill = blocks[0].normalized_data[0]
        selected_blocks = {block.normalized_block_number: block for block in blocks}
        candidate_blocks = {block.normalized_block_number: (block,) for block in blocks}
        if kwargs.get("extra_candidate_blocks"):
            for block in kwargs["extra_candidate_blocks"]:
                candidate_blocks.setdefault(block.normalized_block_number, tuple())
                existing_candidates = candidate_blocks[block.normalized_block_number]
                candidate_blocks[block.normalized_block_number] = existing_candidates + (block,)
        return SimpleNamespace(
            raw_track=bytes([fill]),
            present_blocks=(5,),
            missing_blocks=tuple(range(93)),
            repair_report=None,
            selected_blocks=selected_blocks,
            candidate_blocks=candidate_blocks,
        )

    def fake_decode_track_sectors(raw_track, **_kwargs):
        checksum_ok = raw_track != bytes([0x11])
        return tuple(
            DecodedSector(sector_nr=index, track_nr=7, payload=raw_track * 512, checksum_ok=checksum_ok)
            for index in range(11)
        )

    monkeypatch.setattr("vbsdecode._vbs_merge.assemble_track_from_blocks", fake_assemble_track_from_blocks)
    monkeypatch.setattr("vbsdecode._vbs_merge.decode_track_sectors", fake_decode_track_sectors)
    monkeypatch.setattr("vbsdecode._vbs_merge.select_best_track_blocks", lambda blocks, **_kwargs: blocks)

    merged = merge_vbs_dumps((dump,))

    assert len(merged) == 1
    assert merged[0].raw_track == bytes([0x22])


def test_merge_vbs_dumps_single_dump_prefers_fewer_extras_over_larger_candidate_pool(monkeypatch):
    dump = VbsDiskDump(
        label="Disk A",
        source_path="capture.avi",
        first_data_frame=100,
        detected_vbs_version="2.x+",
        invocation=None,
        tracks=(
            VbsTrackDump(
                source_track_index=3,
                start_frame=154,
                track_nr=7,
                present_block_count=1,
                missing_block_count=93,
                selected_bad_checksum=0,
                selected_sum_checksum=1,
                selected_crc8_checksum=0,
                blocks=(_make_block(5, checksum=5, fill=0x11),),
                extra_candidate_blocks=tuple(_make_block(20 + index, checksum=1, fill=index) for index in range(10)),
            ),
            VbsTrackDump(
                source_track_index=4,
                start_frame=160,
                track_nr=7,
                present_block_count=1,
                missing_block_count=93,
                selected_bad_checksum=0,
                selected_sum_checksum=1,
                selected_crc8_checksum=0,
                blocks=(_make_block(5, checksum=5, fill=0x22),),
                extra_candidate_blocks=(),
            ),
        ),
    )

    orig_blocks_with_out_of_range_candidates = vbs_merge_module._blocks_with_out_of_range_candidates

    def fake_blocks_with_out_of_range_candidates(track, **kwargs):
        del kwargs
        if track.start_frame == 154:
            return track.blocks + (_make_block(6, checksum=6, fill=0x33), _make_block(7, checksum=7, fill=0x44))
        return track.blocks

    def fake_assemble_track_from_blocks(blocks, repair=True, desperate_repair=False, quiet_repair=False, **kwargs):
        del repair, desperate_repair, quiet_repair, kwargs
        fill = blocks[0].normalized_data[0]
        selected_blocks = {block.normalized_block_number: block for block in blocks}
        candidate_blocks = {block.normalized_block_number: (block,) for block in blocks}
        return SimpleNamespace(
            raw_track=bytes([fill]),
            present_blocks=tuple(range(94)),
            missing_blocks=(),
            repair_report=None,
            selected_blocks=selected_blocks,
            candidate_blocks=candidate_blocks,
        )

    monkeypatch.setattr(
        "vbsdecode._vbs_merge._blocks_with_out_of_range_candidates",
        fake_blocks_with_out_of_range_candidates,
    )
    monkeypatch.setattr("vbsdecode._vbs_merge.assemble_track_from_blocks", fake_assemble_track_from_blocks)
    monkeypatch.setattr(
        "vbsdecode._vbs_merge.decode_track_sectors",
        lambda raw_track, **_kwargs: tuple(
            DecodedSector(sector_nr=index, track_nr=7, payload=raw_track * 512, checksum_ok=True) for index in range(11)
        ),
    )
    monkeypatch.setattr("vbsdecode._vbs_merge.select_best_track_blocks", lambda blocks, **_kwargs: blocks)

    try:
        merged = merge_vbs_dumps((dump,))
    finally:
        vbs_merge_module._blocks_with_out_of_range_candidates = orig_blocks_with_out_of_range_candidates

    assert len(merged) == 1
    assert merged[0].raw_track == bytes([0x22])


def test_merge_vbs_dumps_adds_out_of_range_expected_block_candidate(monkeypatch):
    captured_blocks: list[tuple[DecodedBlock, ...]] = []
    out_of_range_block = _make_block(8244, checksum=6, fill=0x22)
    track_blocks = (
        _make_block(10, checksum=6, fill=0x10),
        _make_block(11, checksum=6, fill=0x11),
        _make_block(12, checksum=6, fill=0x12),
        _make_block(13, checksum=6, fill=0x13),
        out_of_range_block,
    )
    dump = VbsDiskDump(
        label="Disk A",
        source_path="a.avi",
        first_data_frame=100,
        detected_vbs_version="2.x+",
        invocation=None,
        tracks=(
            VbsTrackDump(
                source_track_index=3,
                start_frame=154,
                track_nr=7,
                present_block_count=5,
                missing_block_count=89,
                selected_bad_checksum=1,
                selected_sum_checksum=4,
                selected_crc8_checksum=0,
                blocks=track_blocks,
                frame_reports=(
                    VbsFrameReport(
                        frame_number=154,
                        start_index=0,
                        block_count=5,
                        slot_errors=(VbsFrameSlotError("Out of range", 4, 14),),
                    ),
                ),
            ),
        ),
    )

    def fake_assemble_track_from_blocks(blocks, repair=True, desperate_repair=False, quiet_repair=False, **_kwargs):
        captured_blocks.append(tuple(blocks))
        return SimpleNamespace(
            raw_track=b"raw", present_blocks=(10, 11, 12, 13, 14), missing_blocks=tuple(range(89)), repair_report=None
        )

    monkeypatch.setattr("vbsdecode._vbs_merge.assemble_track_from_blocks", fake_assemble_track_from_blocks)
    monkeypatch.setattr(
        "vbsdecode._vbs_merge.decode_track_sectors",
        lambda raw_track, **_kwargs: tuple(
            DecodedSector(sector_nr=index, track_nr=7, payload=b"\x00" * 512, checksum_ok=True) for index in range(11)
        ),
    )
    monkeypatch.setattr("vbsdecode._vbs_merge.select_best_track_blocks", lambda blocks, **_kwargs: blocks)

    merged = merge_vbs_dumps((dump,))

    assert any(
        block.normalized_block_number == 14 and block.normalized_data == bytes([0x22]) * 64
        for block in captured_blocks[0]
    )
    assert merged[0].candidate_count == 6


def test_merge_vbs_dumps_suppresses_zero_run_candidate_when_only_bad_alternatives_exist(monkeypatch):
    captured_blocks: list[tuple[DecodedBlock, ...]] = []
    zero_run_blocks = tuple(
        replace(_make_crc8_block(block_number, fill=0x00, checksum_ok=True), data_distance_sum=8192)
        for block_number in range(16, 32)
    )
    bad_alt_a = _make_crc8_block(21, fill=0x11, checksum_ok=False)
    bad_alt_b = _make_crc8_block(21, fill=0x22, checksum_ok=False)
    track_blocks = zero_run_blocks + (bad_alt_a, bad_alt_b)
    dump = VbsDiskDump(
        label="Disk A",
        source_path="a.avi",
        first_data_frame=100,
        detected_vbs_version="1.0",
        invocation=None,
        tracks=(
            VbsTrackDump(
                source_track_index=20,
                start_frame=100,
                track_nr=20,
                present_block_count=18,
                missing_block_count=76,
                selected_bad_checksum=2,
                selected_sum_checksum=0,
                selected_crc8_checksum=16,
                blocks=track_blocks,
                frame_reports=(
                    VbsFrameReport(frame_number=100, start_index=0, block_count=16),
                    VbsFrameReport(frame_number=101, start_index=16, block_count=2),
                ),
            ),
        ),
    )

    def fake_assemble_track_from_blocks(blocks, repair=True, desperate_repair=False, quiet_repair=False, **_kwargs):
        captured_blocks.append(tuple(blocks))
        return SimpleNamespace(
            raw_track=b"raw",
            present_blocks=tuple(range(16, 32)),
            missing_blocks=tuple(range(32, 94)),
            repair_report=None,
        )

    monkeypatch.setattr("vbsdecode._vbs_merge.assemble_track_from_blocks", fake_assemble_track_from_blocks)
    monkeypatch.setattr(
        "vbsdecode._vbs_merge.decode_track_sectors",
        lambda raw_track, **_kwargs: tuple(
            DecodedSector(sector_nr=index, track_nr=20, payload=b"\x00" * 512, checksum_ok=True) for index in range(11)
        ),
    )
    monkeypatch.setattr("vbsdecode._vbs_merge.select_best_track_blocks", lambda blocks, **_kwargs: blocks)

    set_active_checksum_mode("crc8")
    try:
        merged = merge_vbs_dumps((dump,))
    finally:
        set_active_checksum_mode("auto")

    kept_block_21_payloads = [
        block.normalized_data for block in captured_blocks[0] if block.normalized_block_number == 21
    ]

    assert bytes(64) not in kept_block_21_payloads
    assert kept_block_21_payloads == [bytes([0x11]) * 64, bytes([0x22]) * 64]
    assert merged[0].candidate_count == len(track_blocks) - 1


def test_merge_vbs_dumps_keeps_strong_zero_run_candidate_over_bad_alternatives(monkeypatch):
    captured_blocks: list[tuple[DecodedBlock, ...]] = []
    zero_run_blocks = tuple(
        _make_crc8_block(block_number, fill=0x00, checksum_ok=True) for block_number in range(16, 32)
    )
    bad_alt_a = replace(_make_crc8_block(21, fill=0x11, checksum_ok=False), data_distance_sum=8192)
    bad_alt_b = replace(_make_crc8_block(21, fill=0x22, checksum_ok=False), data_distance_sum=8192)
    track_blocks = zero_run_blocks + (bad_alt_a, bad_alt_b)
    dump = VbsDiskDump(
        label="Disk A",
        source_path="a.avi",
        first_data_frame=100,
        detected_vbs_version="1.0",
        invocation=None,
        tracks=(
            VbsTrackDump(
                source_track_index=20,
                start_frame=100,
                track_nr=20,
                present_block_count=18,
                missing_block_count=76,
                selected_bad_checksum=2,
                selected_sum_checksum=0,
                selected_crc8_checksum=16,
                blocks=track_blocks,
                frame_reports=(
                    VbsFrameReport(frame_number=100, start_index=0, block_count=16),
                    VbsFrameReport(frame_number=101, start_index=16, block_count=2),
                ),
            ),
        ),
    )

    def fake_assemble_track_from_blocks(blocks, repair=True, desperate_repair=False, quiet_repair=False, **_kwargs):
        captured_blocks.append(tuple(blocks))
        return SimpleNamespace(
            raw_track=b"raw",
            present_blocks=tuple(range(16, 32)),
            missing_blocks=tuple(range(32, 94)),
            repair_report=None,
        )

    monkeypatch.setattr("vbsdecode._vbs_merge.assemble_track_from_blocks", fake_assemble_track_from_blocks)
    monkeypatch.setattr(
        "vbsdecode._vbs_merge.decode_track_sectors",
        lambda raw_track, **_kwargs: tuple(
            DecodedSector(sector_nr=index, track_nr=20, payload=b"\x00" * 512, checksum_ok=True) for index in range(11)
        ),
    )
    monkeypatch.setattr("vbsdecode._vbs_merge.select_best_track_blocks", lambda blocks, **_kwargs: blocks)

    set_active_checksum_mode("crc8")
    try:
        merged = merge_vbs_dumps((dump,))
    finally:
        set_active_checksum_mode("auto")

    kept_block_21_payloads = [
        block.normalized_data for block in captured_blocks[0] if block.normalized_block_number == 21
    ]

    assert bytes(64) in kept_block_21_payloads
    assert merged[0].candidate_count == len(track_blocks)


def test_merge_vbs_dumps_suppresses_conflicting_repeat_family_by_track_vote(monkeypatch):
    assemble_calls: list[tuple[DecodedBlock, ...]] = []
    repeat0_block = _make_crc8_block(20, fill=0x10, checksum_ok=True)
    repeat1_block = _make_crc8_block(20, fill=0x20, checksum_ok=True)
    repeat2_block = _make_crc8_block(20, fill=0x30, checksum_ok=True)
    track_blocks = (repeat0_block, repeat1_block, repeat2_block)

    frame_reports = []
    block_index = 0
    for report_index in range(18):
        if report_index in (0, 6, 12):
            frame_reports.append(
                VbsFrameReport(
                    frame_number=100 + report_index,
                    start_index=block_index,
                    block_count=1,
                )
            )
            block_index += 1
        else:
            frame_reports.append(
                VbsFrameReport(
                    frame_number=100 + report_index,
                    start_index=block_index,
                    block_count=0,
                )
            )

    dump = VbsDiskDump(
        label="Disk A",
        source_path="a.avi",
        first_data_frame=100,
        detected_vbs_version="1.0",
        invocation=None,
        tracks=(
            VbsTrackDump(
                source_track_index=7,
                start_frame=100,
                track_nr=7,
                present_block_count=3,
                missing_block_count=91,
                selected_bad_checksum=0,
                selected_sum_checksum=0,
                selected_crc8_checksum=3,
                blocks=track_blocks,
                frame_reports=tuple(frame_reports),
            ),
        ),
    )

    def fake_assemble_track_from_blocks(blocks, repair=True, desperate_repair=False, quiet_repair=False, **_kwargs):
        assemble_calls.append(tuple(blocks))
        fills = {block.normalized_data[0] for block in blocks}
        if fills == {0x10}:
            raw_track = b"repeat0"
        elif fills == {0x20}:
            raw_track = b"repeat1"
        elif fills == {0x30}:
            raw_track = b"repeat2"
        else:
            raw_track = b"merged"
        return SimpleNamespace(
            raw_track=raw_track,
            present_blocks=(20,),
            missing_blocks=tuple(range(21, 94)),
            repair_report=None,
        )

    def fake_decode_track_sectors(raw_track, **_kwargs):
        if raw_track == b"repeat0":
            good_track_nr = 7
            good_count = 7
        elif raw_track in (b"repeat1", b"repeat2"):
            good_track_nr = 9
            good_count = 6
        else:
            good_track_nr = 7
            good_count = 7
        return tuple(
            DecodedSector(
                sector_nr=index,
                track_nr=good_track_nr,
                payload=b"\x00" * 512,
                checksum_ok=index < good_count,
            )
            for index in range(11)
        )

    monkeypatch.setattr("vbsdecode._vbs_merge.assemble_track_from_blocks", fake_assemble_track_from_blocks)
    monkeypatch.setattr("vbsdecode._vbs_merge.decode_track_sectors", fake_decode_track_sectors)
    monkeypatch.setattr("vbsdecode._vbs_merge.select_best_track_blocks", lambda blocks, **_kwargs: blocks)

    merged = merge_vbs_dumps((dump,))

    kept_payloads = [block.normalized_data[0] for block in assemble_calls[-1] if block.normalized_block_number == 20]
    assert kept_payloads == [0x10]
    assert merged[0].candidate_count == 1


def test_suppressed_conflicting_repeats_prefer_target_track_over_stronger_neighbor():
    repeat_summaries = (
        ((0, 1), 7, 8),
        ((2, 3), 9, 10),
    )

    assert vbs_merge_module._suppressed_conflicting_repeat_indices(7, repeat_summaries) == frozenset({2, 3})


def test_conflicting_repeat_candidate_indices_skips_desperate_repair_when_votes_exist(monkeypatch):
    assemble_flags: list[bool] = []
    repeat0_block = _make_crc8_block(20, fill=0x10, checksum_ok=True)
    repeat1_block = _make_crc8_block(20, fill=0x20, checksum_ok=True)
    repeat2_block = _make_crc8_block(20, fill=0x30, checksum_ok=True)
    track = VbsTrackDump(
        source_track_index=7,
        start_frame=100,
        track_nr=7,
        present_block_count=3,
        missing_block_count=91,
        selected_bad_checksum=0,
        selected_sum_checksum=0,
        selected_crc8_checksum=3,
        blocks=(repeat0_block, repeat1_block, repeat2_block),
        frame_reports=tuple(
            VbsFrameReport(
                frame_number=100 + report_index,
                start_index=0 if report_index < 6 else 1 if report_index < 12 else 2,
                block_count=1 if report_index in (0, 6, 12) else 0,
            )
            for report_index in range(18)
        ),
    )

    def fake_assemble(
        blocks,
        *,
        block_selection,
        extra_candidate_blocks=(),
        repair=True,
        desperate_repair=False,
        quiet_repair=False,
        repair_budget=None,
        **_kwargs,
    ):
        del block_selection, extra_candidate_blocks, repair, quiet_repair, repair_budget
        assemble_flags.append(desperate_repair)
        return SimpleNamespace(
            raw_track=bytes([blocks[0].normalized_data[0]]),
            present_blocks=(20,),
            missing_blocks=tuple(range(21, 94)),
            repair_report=None,
        )

    def fake_decode(raw_track, **_kwargs):
        if raw_track == b"\x10":
            good_track_nr = 7
            good_count = 7
        else:
            good_track_nr = 9
            good_count = 6
        return tuple(
            DecodedSector(
                sector_nr=index,
                track_nr=good_track_nr,
                payload=b"\x00" * 512,
                checksum_ok=index < good_count,
            )
            for index in range(11)
        )

    monkeypatch.setattr(vbs_merge_module, "_assemble_track_from_blocks_for_mode", fake_assemble)
    monkeypatch.setattr(vbs_merge_module, "decode_track_sectors", fake_decode)

    suppressed = vbs_merge_module._conflicting_repeat_candidate_indices(track)

    assert suppressed == frozenset({1, 2})
    assert assemble_flags == [False, False, False]


def test_conflicting_repeat_candidate_indices_falls_back_to_desperate_repair_when_vote_missing(monkeypatch):
    assemble_flags: list[bool] = []
    repeat0_block = _make_crc8_block(20, fill=0x10, checksum_ok=True)
    repeat1_block = _make_crc8_block(20, fill=0x20, checksum_ok=True)
    repeat2_block = _make_crc8_block(20, fill=0x30, checksum_ok=True)
    track = VbsTrackDump(
        source_track_index=7,
        start_frame=100,
        track_nr=7,
        present_block_count=3,
        missing_block_count=91,
        selected_bad_checksum=0,
        selected_sum_checksum=0,
        selected_crc8_checksum=3,
        blocks=(repeat0_block, repeat1_block, repeat2_block),
        frame_reports=tuple(
            VbsFrameReport(
                frame_number=100 + report_index,
                start_index=0 if report_index < 6 else 1 if report_index < 12 else 2,
                block_count=1 if report_index in (0, 6, 12) else 0,
            )
            for report_index in range(18)
        ),
    )

    def fake_assemble(
        blocks,
        *,
        block_selection,
        extra_candidate_blocks=(),
        repair=True,
        desperate_repair=False,
        quiet_repair=False,
        repair_budget=None,
        **_kwargs,
    ):
        del block_selection, extra_candidate_blocks, repair, quiet_repair, repair_budget
        assemble_flags.append(desperate_repair)
        suffix = b"slow" if desperate_repair else b"fast"
        return SimpleNamespace(
            raw_track=bytes([blocks[0].normalized_data[0]]) + suffix,
            present_blocks=(20,),
            missing_blocks=tuple(range(21, 94)),
            repair_report=None,
        )

    def fake_decode(raw_track, **_kwargs):
        if raw_track == b"\x10fast":
            good_track_nr = 7
            good_count = 7
        elif raw_track == b"\x20fast":
            good_track_nr = 0
            good_count = 0
        elif raw_track == b"\x30fast":
            good_track_nr = 9
            good_count = 6
        elif raw_track == b"\x10slow":
            good_track_nr = 7
            good_count = 7
        else:
            good_track_nr = 9
            good_count = 6
        return tuple(
            DecodedSector(
                sector_nr=index,
                track_nr=good_track_nr,
                payload=b"\x00" * 512,
                checksum_ok=index < good_count,
            )
            for index in range(11)
        )

    monkeypatch.setattr(vbs_merge_module, "_assemble_track_from_blocks_for_mode", fake_assemble)
    monkeypatch.setattr(vbs_merge_module, "decode_track_sectors", fake_decode)

    suppressed = vbs_merge_module._conflicting_repeat_candidate_indices(track)

    assert suppressed == frozenset({1, 2})
    assert assemble_flags == [False, False, False, True, True, True]


def test_merge_vbs_dumps_no_repair_skips_repeat_vote_repairs(monkeypatch):
    repeat_vote_flags: list[tuple[bool, bool]] = []
    repeat0_block = _make_crc8_block(20, fill=0x10, checksum_ok=True)
    repeat1_block = _make_crc8_block(20, fill=0x20, checksum_ok=True)
    repeat2_block = _make_crc8_block(20, fill=0x30, checksum_ok=True)
    dump = VbsDiskDump(
        label="Disk A",
        source_path="a.avi",
        first_data_frame=100,
        detected_vbs_version="1.0",
        invocation=None,
        tracks=(
            VbsTrackDump(
                source_track_index=7,
                start_frame=100,
                track_nr=7,
                present_block_count=3,
                missing_block_count=91,
                selected_bad_checksum=0,
                selected_sum_checksum=0,
                selected_crc8_checksum=3,
                blocks=(repeat0_block, repeat1_block, repeat2_block),
                frame_reports=tuple(
                    VbsFrameReport(
                        frame_number=100 + report_index,
                        start_index=0 if report_index < 6 else 1 if report_index < 12 else 2,
                        block_count=1 if report_index in (0, 6, 12) else 0,
                    )
                    for report_index in range(18)
                ),
            ),
        ),
    )

    def fake_assemble(
        blocks,
        *,
        block_selection,
        extra_candidate_blocks=(),
        repair=True,
        desperate_repair=False,
        quiet_repair=False,
        repair_budget=None,
        **_kwargs,
    ):
        del block_selection, extra_candidate_blocks, repair_budget
        if len(blocks) == 1 and quiet_repair:
            repeat_vote_flags.append((repair, desperate_repair))
        return SimpleNamespace(
            raw_track=bytes([blocks[0].normalized_data[0]]),
            present_blocks=(20,),
            missing_blocks=tuple(range(21, 94)),
            repair_report=None,
        )

    def fake_decode(raw_track, **_kwargs):
        if raw_track == b"\x10":
            good_track_nr = 7
            good_count = 7
        else:
            good_track_nr = 9
            good_count = 6
        return tuple(
            DecodedSector(
                sector_nr=index,
                track_nr=good_track_nr,
                payload=b"\x00" * 512,
                checksum_ok=index < good_count,
            )
            for index in range(11)
        )

    monkeypatch.setattr(vbs_merge_module, "_assemble_track_from_blocks_for_mode", fake_assemble)
    monkeypatch.setattr(vbs_merge_module, "decode_track_sectors", fake_decode)
    monkeypatch.setattr("vbsdecode._vbs_merge.select_best_track_blocks", lambda blocks, **_kwargs: blocks)

    merged = merge_vbs_dumps((dump,), repair=False, desperate_repair=False)

    assert merged[0].candidate_count == 3
    assert repeat_vote_flags == []


def test_merge_vbs_dumps_runs_dos_crc_repair_when_verify_enabled(monkeypatch):
    block = _make_block(5, checksum=5)
    dump = VbsDiskDump(
        label="Disk A",
        source_path="a.avi",
        first_data_frame=100,
        detected_vbs_version="2.x+",
        invocation=None,
        tracks=(
            VbsTrackDump(
                source_track_index=3,
                start_frame=154,
                track_nr=7,
                present_block_count=1,
                missing_block_count=93,
                selected_bad_checksum=0,
                selected_sum_checksum=1,
                selected_crc8_checksum=0,
                blocks=(block,),
            ),
        ),
    )

    selected_blocks = {5: block}
    dos_report = SelectionRepairReport(
        applied_passes=(
            SelectionRepairPass(
                slot_index=2,
                candidate_block_numbers=(4, 5, 6, 7),
                changed_blocks=((5, 1),),
                total_combinations=2,
                tried_combinations=1,
                bad_slots_before=1,
                bad_slots_after=0,
            ),
        ),
        skipped_slots=(),
    )
    calls: list[tuple[bytes, dict[int, DecodedBlock], int, bool]] = []

    monkeypatch.setattr(
        "vbsdecode._vbs_merge.assemble_track_from_blocks",
        lambda blocks, repair=True, desperate_repair=False, quiet_repair=False, **_kwargs: SimpleNamespace(
            raw_track=b"raw-before",
            present_blocks=(5,),
            missing_blocks=tuple(range(93)),
            repair_report=None,
            selected_blocks=selected_blocks,
        ),
    )

    def fake_decode_track_sectors(raw_track: bytes, **_kwargs):
        track_nr = 7
        payload = b"good" if raw_track == b"raw-after" else b"bad"
        return tuple(
            DecodedSector(sector_nr=index, track_nr=track_nr, payload=payload, checksum_ok=True) for index in range(11)
        )

    def fake_dos_crc_repair_track(
        raw_track,
        selected_blocks_arg,
        candidate_blocks,
        track_nr,
        repair_progress_prefix="",
        quiet_repair=False,
        return_selected_blocks=False,
    ):
        calls.append((raw_track, selected_blocks_arg, track_nr, quiet_repair))
        assert candidate_blocks[5][0] is block
        if return_selected_blocks:
            return b"raw-after", dos_report, selected_blocks_arg
        return b"raw-after", dos_report

    monkeypatch.setattr("vbsdecode._vbs_merge.collect_track_block_candidates", lambda blocks, **_kwargs: {5: (block,)})
    monkeypatch.setattr("vbsdecode._vbs_merge.decode_track_sectors", fake_decode_track_sectors)
    monkeypatch.setattr("vbsdecode._vbs_merge.dos_crc_repair_track", fake_dos_crc_repair_track)
    monkeypatch.setattr("vbsdecode._vbs_merge.select_best_track_blocks", lambda blocks, **_kwargs: blocks)

    merged = merge_vbs_dumps((dump,), verify_amiga_dos=True)

    assert calls == [(b"raw-before", selected_blocks, 7, False)]
    assert merged[0].raw_track == b"raw-after"
    assert merged[0].sectors[0].payload == b"good"
    assert merged[0].repair_report == dos_report
    assert merged[0].selected_blocks == selected_blocks
    assert merged[0].candidate_blocks == {5: (block,)}


def test_merge_vbs_dumps_no_repair_skips_dos_crc_repair_when_verify_enabled(monkeypatch):
    block = _make_block(5, checksum=5)
    dump = VbsDiskDump(
        label="Disk A",
        source_path="a.avi",
        first_data_frame=100,
        detected_vbs_version="2.x+",
        invocation=None,
        tracks=(
            VbsTrackDump(
                source_track_index=3,
                start_frame=154,
                track_nr=7,
                present_block_count=1,
                missing_block_count=93,
                selected_bad_checksum=0,
                selected_sum_checksum=1,
                selected_crc8_checksum=0,
                blocks=(block,),
            ),
        ),
    )

    selected_blocks = {5: block}

    monkeypatch.setattr(
        "vbsdecode._vbs_merge.assemble_track_from_blocks",
        lambda blocks, repair=True, desperate_repair=False, quiet_repair=False, **_kwargs: SimpleNamespace(
            raw_track=b"raw-before",
            present_blocks=(5,),
            missing_blocks=tuple(range(93)),
            repair_report=None,
            selected_blocks=selected_blocks,
        ),
    )
    monkeypatch.setattr("vbsdecode._vbs_merge.collect_track_block_candidates", lambda blocks, **_kwargs: {5: (block,)})
    monkeypatch.setattr(
        "vbsdecode._vbs_merge.decode_track_sectors",
        lambda raw_track, **_kwargs: tuple(
            DecodedSector(sector_nr=index, track_nr=7, payload=b"bad", checksum_ok=True) for index in range(11)
        ),
    )
    monkeypatch.setattr(
        "vbsdecode._vbs_merge.dos_crc_repair_track",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("dos crc repair should be skipped")),
    )
    monkeypatch.setattr("vbsdecode._vbs_merge.select_best_track_blocks", lambda blocks, **_kwargs: blocks)

    merged = merge_vbs_dumps((dump,), verify_amiga_dos=True, repair=False)

    assert merged[0].raw_track == b"raw-before"
    assert merged[0].repair_report is None
    assert merged[0].sectors[0].payload == b"bad"
    assert merged[0].selected_blocks == selected_blocks
    assert merged[0].candidate_blocks == {5: (block,)}


def test_repair_merged_tracks_dos_crc_uses_quiet_progress_with_callback(monkeypatch):
    block = _make_block(5, checksum=5)
    calls: list[bool] = []
    progress_updates: list[tuple[int, int]] = []
    track = MergedVbsTrack(
        group_key=7,
        track_nr=7,
        raw_track=b"raw-before",
        present_block_count=1,
        missing_block_count=93,
        selected_bad_checksum=0,
        selected_sum_checksum=1,
        selected_crc8_checksum=0,
        candidate_count=1,
        sectors=tuple(
            DecodedSector(sector_nr=index, track_nr=7, payload=b"bad", checksum_ok=True) for index in range(11)
        ),
        repair_report=None,
        candidate_blocks={5: (block,)},
        selected_blocks={5: block},
    )

    def fake_dos_crc_repair_track(
        raw_track,
        selected_blocks_arg,
        candidate_blocks,
        track_nr,
        repair_progress_prefix="",
        quiet_repair=False,
        return_selected_blocks=False,
    ):
        calls.append(quiet_repair)
        assert raw_track == b"raw-before"
        assert selected_blocks_arg == {5: block}
        assert candidate_blocks == {5: (block,)}
        assert track_nr == 7
        if return_selected_blocks:
            return b"raw-after", None, selected_blocks_arg
        return b"raw-after", None

    monkeypatch.setattr("vbsdecode._vbs_merge.dos_crc_repair_track", fake_dos_crc_repair_track)
    monkeypatch.setattr(
        "vbsdecode._vbs_merge.decode_track_sectors",
        lambda raw_track, **_kwargs: tuple(
            DecodedSector(sector_nr=index, track_nr=7, payload=raw_track, checksum_ok=True) for index in range(11)
        ),
    )

    repaired = repair_merged_tracks_dos_crc(
        (track,),
        on_track_done=lambda completed, total: progress_updates.append((completed, total)),
        quiet_repair=True,
    )

    assert calls == [True]
    assert progress_updates == [(1, 1)]
    assert repaired[0].raw_track == b"raw-after"
    assert repaired[0].sectors[0].payload == b"raw-after"


def test_merge_vbs_dumps_parallelizes_track_groups_when_progress_callback_present(monkeypatch):
    block = _make_block(5, checksum=5)
    progress_updates: list[tuple[int, int]] = []
    captured: dict[str, object] = {}
    dump = VbsDiskDump(
        label="Disk A",
        source_path="a.avi",
        first_data_frame=100,
        detected_vbs_version="2.x+",
        invocation=None,
        tracks=(
            VbsTrackDump(
                source_track_index=0,
                start_frame=100,
                track_nr=0,
                present_block_count=1,
                missing_block_count=93,
                selected_bad_checksum=0,
                selected_sum_checksum=1,
                selected_crc8_checksum=0,
                blocks=(block,),
            ),
            VbsTrackDump(
                source_track_index=1,
                start_frame=106,
                track_nr=1,
                present_block_count=1,
                missing_block_count=93,
                selected_bad_checksum=0,
                selected_sum_checksum=1,
                selected_crc8_checksum=0,
                blocks=(block,),
            ),
        ),
    )

    def fake_run_phase2_process_pool(worker_fn, job_specs, *, worker_count, on_job_done=None):
        captured["worker_fn"] = worker_fn
        captured["job_specs"] = job_specs
        captured["worker_count"] = worker_count
        if on_job_done is not None:
            on_job_done(1, len(job_specs))
            on_job_done(2, len(job_specs))
        return (
            SimpleNamespace(group_key=0, sectors=()),
            SimpleNamespace(group_key=1, sectors=()),
        )

    monkeypatch.setattr(vbs_merge_module, "_phase2_parallel_worker_count", lambda total_items, show_progress: 2)
    monkeypatch.setattr(vbs_merge_module, "_run_phase2_process_pool", fake_run_phase2_process_pool)

    merged = merge_vbs_dumps(
        (dump,),
        on_track_done=lambda completed, total: progress_updates.append((completed, total)),
    )

    assert [track.group_key for track in merged] == [0, 1]
    assert captured["worker_fn"] is vbs_merge_module._merge_single_file_track_group_worker
    assert captured["worker_count"] == 2
    assert len(captured["job_specs"]) == 2
    assert progress_updates == [(1, 2), (2, 2)]


def test_repair_merged_tracks_dos_crc_parallelizes_tracks_with_progress(monkeypatch):
    block_a = _make_block(5, checksum=5)
    block_b = _make_block(6, checksum=6)
    progress_updates: list[tuple[int, int]] = []
    captured: dict[str, object] = {}
    tracks = (
        MergedVbsTrack(
            group_key=7,
            track_nr=7,
            raw_track=b"raw-before-a",
            present_block_count=1,
            missing_block_count=93,
            selected_bad_checksum=0,
            selected_sum_checksum=1,
            selected_crc8_checksum=0,
            candidate_count=1,
            sectors=tuple(
                DecodedSector(sector_nr=index, track_nr=7, payload=b"bad-a", checksum_ok=True) for index in range(11)
            ),
            repair_report=None,
            candidate_blocks={5: (block_a,)},
            selected_blocks={5: block_a},
        ),
        MergedVbsTrack(
            group_key=8,
            track_nr=8,
            raw_track=b"raw-before-b",
            present_block_count=1,
            missing_block_count=93,
            selected_bad_checksum=0,
            selected_sum_checksum=1,
            selected_crc8_checksum=0,
            candidate_count=1,
            sectors=tuple(
                DecodedSector(sector_nr=index, track_nr=8, payload=b"bad-b", checksum_ok=True) for index in range(11)
            ),
            repair_report=None,
            candidate_blocks={6: (block_b,)},
            selected_blocks={6: block_b},
        ),
    )

    def fake_run_phase2_process_pool(worker_fn, job_specs, *, worker_count, on_job_done=None):
        captured["worker_fn"] = worker_fn
        captured["job_specs"] = job_specs
        captured["worker_count"] = worker_count
        if on_job_done is not None:
            on_job_done(1, len(job_specs))
            on_job_done(2, len(job_specs))
        return (
            replace(tracks[0], raw_track=b"raw-after-7"),
            replace(tracks[1], raw_track=b"raw-after-8"),
        )

    monkeypatch.setattr(vbs_merge_module, "_phase2_parallel_worker_count", lambda total_items, show_progress: 2)
    monkeypatch.setattr(vbs_merge_module, "_run_phase2_process_pool", fake_run_phase2_process_pool)

    repaired = repair_merged_tracks_dos_crc(
        tracks,
        on_track_done=lambda completed, total: progress_updates.append((completed, total)),
        quiet_repair=True,
    )

    assert [track.group_key for track in repaired] == [7, 8]
    assert repaired[0].raw_track == b"raw-after-7"
    assert repaired[1].raw_track == b"raw-after-8"
    assert captured["worker_fn"] is vbs_merge_module._repair_merged_track_dos_crc_worker
    assert captured["worker_count"] == 2
    assert len(captured["job_specs"]) == 2
    assert progress_updates == [(1, 2), (2, 2)]


def test_phase2_parallel_worker_count_ignores_legacy_repair_profile_environment(monkeypatch) -> None:
    monkeypatch.setenv("VBS_REPAIR_PROFILE", "1")
    monkeypatch.setattr(vbs_merge_module.os, "cpu_count", lambda: 4)

    assert vbs_merge_module._phase2_parallel_worker_count(2, show_progress=True) == 2


def test_block_dict_round_trips_uncertain_bits_only_when_present() -> None:
    plain = _make_block(3)
    uncertain = replace(plain, uncertain_bits=(17, 4, 518))

    assert "ub" not in block_to_dict(plain)
    assert block_to_dict(uncertain)["ub"] == [17, 4, 518]
    assert block_from_dict(block_to_dict(uncertain)).uncertain_bits == (17, 4, 518)
    assert block_from_dict(block_to_dict(plain)).uncertain_bits == ()


def test_canonical_slot_block_numbers_replace_invalid_numbers_with_expected_ones():
    from vbsdecode._decode_types import _FrameDecodeBlocks
    from vbsdecode.constants import HEADERSYNC0

    set_active_checksum_mode("crc8")
    try:
        blocks = [_make_crc8_block(16 + slot, fill=slot, checksum_ok=True) for slot in range(13)]
        blocks.append(_make_crc8_block(50, fill=13, checksum_ok=False))  # wrong number, bad checksum
        blocks.append(_make_crc8_block(300, fill=14, checksum_ok=True))  # out of range
        unknown = _make_crc8_block(31, fill=15, checksum_ok=True)
        blocks.append(replace(unknown, header_sync=MatchResult(0x00, 0)))  # header not recognized
        expected_header = MatchResult(HEADERSYNC0, 0)
        blocks = [
            block if block.header_sync.value == 0x00 else replace(block, header_sync=expected_header)
            for block in blocks
        ]
        report = _FrameDecodeBlocks(frame_number=7, start_index=0, blocks=tuple(blocks))

        numbers = phase1_vbs_dump._canonical_slot_block_numbers(report, 0, None)
    finally:
        set_active_checksum_mode("auto")

    assert numbers[:13] == tuple(range(16, 29))
    assert numbers[13:] == (29, 30, None)


def test_bad_candidate_slot_errors_flag_block_numbers_without_any_valid_read():
    from vbsdecode._decode_types import _FrameDecodeBlocks
    from vbsdecode.constants import HEADERSYNC0

    def info(*, eligible: bool, checksum_ok: bool) -> BlockSelectionInfo:
        return BlockSelectionInfo(
            mode="vbss",
            eligible=eligible,
            selected=False,
            candidate_count=0,
            candidate_rank=None,
            selection_reason=None,
            checksum_ok=checksum_ok,
            checksum_kind="bad",
            checksum_distance=0,
            header_distance=0,
            average_data_distance=0.0,
            plausibility_score=0.0,
        )

    header = MatchResult(HEADERSYNC0, 0)
    bad_41 = [replace(_make_crc8_block(41, fill=index, checksum_ok=False), header_sync=header) for index in range(3)]
    foreign_41 = replace(_make_crc8_block(41, fill=9, checksum_ok=False), header_sync=header)
    good_7 = replace(_make_crc8_block(7, fill=1, checksum_ok=True), header_sync=header)
    blocks = (*bad_41, foreign_41, good_7, good_7)
    infos = (
        info(eligible=True, checksum_ok=False),
        info(eligible=True, checksum_ok=False),
        info(eligible=True, checksum_ok=False),
        info(eligible=False, checksum_ok=False),  # another track pass does not count
        info(eligible=True, checksum_ok=False),
        info(eligible=True, checksum_ok=True),
    )

    categories = phase1_vbs_dump._bad_candidate_categories(blocks, infos)
    report = _FrameDecodeBlocks(frame_number=3, start_index=0, blocks=(good_7, bad_41[0]))
    set_active_checksum_mode("crc8")
    try:
        slot_errors = phase1_vbs_dump._bad_candidate_slot_errors(report, categories)
    finally:
        set_active_checksum_mode("auto")

    assert categories == {41: "3 bad candidates"}
    assert slot_errors == (VbsFrameSlotError("3 bad candidates", 1, 41),)


def test_remap_block_sources_link_appended_remaps_to_their_out_of_range_slot():
    from vbsdecode._decode_types import _FrameDecodeBlocks
    from vbsdecode.block_decode import BLOCK_NUMBER_REMAP_REPAIR, repair_block_header
    from vbsdecode.constants import HEADERSYNC0

    header = MatchResult(HEADERSYNC0, 0)
    good = replace(_make_block(5, fill=1), header_sync=header)
    out_of_range = replace(_make_block(300, fill=7), header_sync=header)
    remap = repair_block_header(out_of_range, block_number=12, repair_actions=(BLOCK_NUMBER_REMAP_REPAIR,))
    reports = (
        _FrameDecodeBlocks(frame_number=40, start_index=0, blocks=(good, good)),
        _FrameDecodeBlocks(frame_number=46, start_index=2, blocks=(good, out_of_range)),
    )

    sources = phase1_vbs_dump._remap_block_sources((good, good, good, out_of_range, remap), reports)

    assert sources == ((4, 46, 1),)
