from __future__ import annotations

import struct
import sys
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vbsdecode import _ambiguity_outputs as ambiguity_outputs
from vbsdecode import _cli_decode_pipeline as decode_pipeline
from vbsdecode import _disk_identification_helpers as disk_id_helpers
from vbsdecode import _merge_disk_identification as merge_disk_identification
from vbsdecode import _phase2_merge as phase2_merge
from vbsdecode import _vbs_merge as vbs_merge_module
from vbsdecode import adfw_identification as adfw_identification_module
from vbsdecode import disk_identification as disk_identification_module
from vbsdecode.adfw_identification import AdfwMatch
from vbsdecode.block_decode import DecodedBlock, MatchResult
from vbsdecode.constants import HEADERSYNC0
from vbsdecode.disk_identification import TosecMatch, TosecQueryTimings
from vbsdecode.floppy_restore import ChecksumTrackVariant, DecodedSector, SelectionRepairPass, SelectionRepairReport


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


def _checksum_valid_block(data: bytes) -> SimpleNamespace:
    return SimpleNamespace(normalized_data=data, normalized_checksum_matches=True)


def test_identification_payload_saves_only_five_similar_matches():
    matches = tuple(
        AdfwMatch(
            disk_id=index,
            name=f"Test Game (1990)(Publisher)(Disk {index + 1})",
            matched_tracks=160 - index,
            total_tracks=160,
            similarity_ratio=(160 - index) / 160,
        )
        for index in range(9)
    )
    payload = disk_id_helpers._disk_identification_payload("0" * 32, adfw_matches=matches)
    assert payload["adfw"]["similar_match_count"] == 9
    assert [match["name"] for match in payload["adfw"]["similar_matches"]] == [match.name for match in matches[:5]]
    assert payload["adfw"]["best_match"]["name"] == matches[0].name


def _conflicting_blocks() -> tuple[SimpleNamespace, ...]:
    """Two checksum-valid reads with different payloads: the condition for the --id ambiguity scan."""
    return (_checksum_valid_block(b"A" * 64), _checksum_valid_block(b"B" * 64))


def _patch_identification_without_matches(monkeypatch) -> None:
    monkeypatch.setattr(disk_identification_module, "identify_adf_by_md5", lambda md5_hex, **kwargs: ())
    monkeypatch.setattr(adfw_identification_module, "identify_adf_with_adfw", lambda adf_bytes, **kwargs: ())
    monkeypatch.setattr(
        adfw_identification_module,
        "load_or_build_adfw_index",
        lambda *args, **kwargs: SimpleNamespace(disk_names=(), disk_signatures_np=np.zeros((0, 160), dtype=np.uint16)),
    )


def test_ambiguity_sector_map_uses_header_sector_numbers():
    # Slot 2 of this track holds sector 5: the map must report the header number, not the slot position.
    sectors = tuple(
        DecodedSector(sector_nr=(slot_index + 3) % 11, track_nr=1, payload=b"\x00" * 512, checksum_ok=True)
        for slot_index in range(11)
    )
    variant = ChecksumTrackVariant(raw_track=b"x", sectors=sectors, changed_blocks=((1, 1),), changed_slot_indices=(2,))

    assert ambiguity_outputs._ambiguity_sector_map({1: (variant,)}) == {1: (11 + 5,)}


def test_merge_vbs_to_adf_shows_post_merge_progress_for_ambiguity_scan(monkeypatch, tmp_path: Path):
    class InteractiveStringIO(StringIO):
        def isatty(self) -> bool:
            return True

    selected_block = DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 0),
        checksum=MatchResult(0, 0),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(0, 0),
        data=b"\x00" * 64,
    )
    merged_track = SimpleNamespace(
        group_key=0,
        track_nr=0,
        raw_track=b"\xff" * (94 * 128 + 4),
        present_block_count=94,
        missing_block_count=0,
        selected_bad_checksum=0,
        selected_sum_checksum=1,
        selected_crc8_checksum=0,
        candidate_count=1,
        sectors=tuple(
            DecodedSector(sector_nr=index, track_nr=0, payload=b"\x00" * 512, checksum_ok=True) for index in range(11)
        ),
        repair_report=None,
        candidate_blocks={0: (selected_block, _checksum_valid_block(b"\x01" * 64))},
        selected_blocks={0: selected_block},
    )

    monkeypatch.setattr(vbs_merge_module, "merge_vbs_dumps", lambda dumps, **kwargs: (merged_track,))
    monkeypatch.setattr(phase2_merge, "find_checksum_valid_track_variants", lambda *args, **kwargs: ())
    _patch_identification_without_matches(monkeypatch)

    stream = InteractiveStringIO()
    monkeypatch.setattr(sys, "stdout", stream)

    decode_pipeline._merge_vbs_to_adf(
        input_paths=(),
        output_path=tmp_path / "progress.adf",
        verify_amiga_dos=False,
        repair=True,
        desperate_repair=False,
        dry_run=True,
        vbs_mode="auto",
        verbose=True,
        identify_disk=True,
        _vbs_track_dumps=(),
        _disk_label="Test Disk",
    )

    captured = stream.getvalue()

    assert "Scanning checksum-valid alternatives:" in captured
    assert "Unresolved checksum-valid alternatives:" not in captured


def test_merge_vbs_to_adf_skips_ambiguity_scan_by_default(
    monkeypatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
):
    selected_block = DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 0),
        checksum=MatchResult(0, 0),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(0, 0),
        data=b"\x00" * 64,
    )
    merged_track = SimpleNamespace(
        group_key=0,
        track_nr=0,
        raw_track=b"\xff" * (94 * 128 + 4),
        present_block_count=94,
        missing_block_count=0,
        selected_bad_checksum=0,
        selected_sum_checksum=1,
        selected_crc8_checksum=0,
        candidate_count=1,
        sectors=tuple(
            DecodedSector(sector_nr=index, track_nr=0, payload=b"\x00" * 512, checksum_ok=True) for index in range(11)
        ),
        repair_report=None,
        candidate_blocks={0: (selected_block,)},
        selected_blocks={0: selected_block},
    )

    monkeypatch.setattr(vbs_merge_module, "merge_vbs_dumps", lambda dumps, **kwargs: (merged_track,))

    called = False

    def fake_find_checksum_valid_track_variants(*args, **kwargs):
        nonlocal called
        called = True
        return ()

    monkeypatch.setattr(phase2_merge, "find_checksum_valid_track_variants", fake_find_checksum_valid_track_variants)

    decode_pipeline._merge_vbs_to_adf(
        input_paths=(),
        output_path=tmp_path / "out.adf",
        verify_amiga_dos=False,
        repair=True,
        desperate_repair=False,
        dry_run=True,
        vbs_mode="auto",
        _vbs_track_dumps=(),
        _disk_label="Test Disk",
    )

    captured = capsys.readouterr().out

    assert not called
    assert "Scanning checksum-valid alternatives:" not in captured
    assert "Checksum-valid alternatives:" not in captured


def test_merge_vbs_to_adf_reports_unresolved_alternatives_when_verbose(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    raw_track = b"\xff" * (94 * 128 + 4)
    merged_track = SimpleNamespace(
        group_key=0,
        track_nr=0,
        raw_track=raw_track,
        present_block_count=94,
        missing_block_count=0,
        selected_bad_checksum=0,
        selected_sum_checksum=0,
        selected_crc8_checksum=0,
        candidate_count=288,
        sectors=tuple(
            DecodedSector(
                sector_nr=index,
                track_nr=0,
                payload=(b"A" if index == 2 else b"\x00") * 512,
                checksum_ok=True,
            )
            for index in range(11)
        ),
        repair_report=None,
        candidate_blocks={1: _conflicting_blocks()},
        selected_blocks={1: object()},
    )
    alt_variant = ChecksumTrackVariant(
        raw_track=raw_track,
        sectors=tuple(
            DecodedSector(
                sector_nr=index,
                track_nr=0,
                payload=(b"B" if index == 2 else b"\x00") * 512,
                checksum_ok=True,
            )
            for index in range(11)
        ),
        changed_blocks=((1, 1),),
        changed_slot_indices=(2,),
    )

    monkeypatch.setattr(vbs_merge_module, "merge_vbs_dumps", lambda dumps, **kwargs: (merged_track,))
    monkeypatch.setattr(phase2_merge, "find_checksum_valid_track_variants", lambda *args, **kwargs: (alt_variant,))
    _patch_identification_without_matches(monkeypatch)

    decode_pipeline._merge_vbs_to_adf(
        input_paths=(),
        output_path=tmp_path / "out.adf",
        verify_amiga_dos=False,
        repair=True,
        desperate_repair=False,
        dry_run=False,
        vbs_mode="auto",
        verbose=True,
        identify_disk=True,
        _vbs_track_dumps=(),
        _disk_label="Test Disk",
    )

    captured = capsys.readouterr().out

    assert "Checksum-valid alternatives:" not in captured
    assert "Track 000 (T00.0):" in captured
    assert "Unresolved checksum-valid alternatives: 1 tracks, 1 sectors" in captured
    assert "variants=1 sectors=2" in captured
    assert "ambiguous ADF" not in captured


def test_merge_vbs_to_adf_resolves_ambiguity_variant_from_adfw_signature(
    monkeypatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    raw_track = b"\xff" * (94 * 128 + 4)
    merged_track = SimpleNamespace(
        group_key=0,
        track_nr=0,
        raw_track=raw_track,
        present_block_count=94,
        missing_block_count=0,
        selected_bad_checksum=0,
        selected_sum_checksum=0,
        selected_crc8_checksum=0,
        candidate_count=288,
        sectors=tuple(
            DecodedSector(
                sector_nr=index,
                track_nr=0,
                payload=(b"A" if index == 2 else b"\x00") * 512,
                checksum_ok=True,
            )
            for index in range(11)
        ),
        repair_report=None,
        candidate_blocks={1: _conflicting_blocks()},
        selected_blocks={1: object()},
    )
    alt_variant = ChecksumTrackVariant(
        raw_track=raw_track,
        sectors=tuple(
            DecodedSector(
                sector_nr=index,
                track_nr=0,
                payload=(b"B" if index == 2 else b"\x00") * 512,
                checksum_ok=True,
            )
            for index in range(11)
        ),
        changed_blocks=((1, 1),),
        changed_slot_indices=(2,),
    )

    monkeypatch.setattr(vbs_merge_module, "merge_vbs_dumps", lambda dumps, **kwargs: (merged_track,))
    monkeypatch.setattr(phase2_merge, "find_checksum_valid_track_variants", lambda *args, **kwargs: (alt_variant,))
    monkeypatch.setattr(disk_identification_module, "identify_adf_by_md5", lambda md5_hex, **kwargs: ())

    def fake_identify_adf_with_adfw(adf_bytes, **kwargs):
        if kwargs.get("similarity_threshold", 0.8) != 0.0:
            return ()
        return (
            AdfwMatch(
                disk_id=0,
                name="Workbench 3.0 (Disk 2)",
                matched_tracks=126,
                total_tracks=160,
                similarity_ratio=63 / 80,
            ),
        )

    monkeypatch.setattr(adfw_identification_module, "identify_adf_with_adfw", fake_identify_adf_with_adfw)

    expected_signature_blob = bytes.fromhex("11112222") + b"\x00" * 316
    monkeypatch.setattr(
        adfw_identification_module,
        "load_or_build_adfw_index",
        lambda *args, **kwargs: SimpleNamespace(
            disk_names=("Workbench 3.0 (Disk 2)",),
            disk_signatures_np=np.frombuffer(expected_signature_blob, dtype=np.dtype(">u2"))
            .astype(np.uint16)
            .reshape(1, 160),
        ),
    )

    signature_calls = iter(
        [
            0xAAAA,
            0x1111,
        ]
    )

    def fake_compute_adfw_track_signatures(adf_bytes):
        return (SimpleNamespace(crc16=next(signature_calls)),)

    monkeypatch.setattr(adfw_identification_module, "compute_adfw_track_signatures", fake_compute_adfw_track_signatures)

    summary = decode_pipeline._merge_vbs_to_adf(
        input_paths=(),
        output_path=tmp_path / "out.adf",
        verify_amiga_dos=False,
        repair=True,
        desperate_repair=False,
        dry_run=False,
        vbs_mode="auto",
        verbose=True,
        identify_disk=True,
        _vbs_track_dumps=(),
        _disk_label="Test Disk",
    )

    captured = capsys.readouterr().out

    assert summary.output_path.exists()
    assert summary.output_path.read_bytes()[2 * 512 : 3 * 512] == b"B" * 512
    assert "ADF-W ambiguity resolution:" in captured
    assert "T00.0: selected ambiguity variant 1 via ADF-W signature" in captured
    assert "Unresolved checksum-valid alternatives:" not in captured


def test_merge_vbs_to_adf_skips_ambiguity_scan_for_tracks_without_checksum_valid_conflicts(
    monkeypatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    raw_track = b"\xff" * (94 * 128 + 4)
    merged_track = SimpleNamespace(
        group_key=0,
        track_nr=0,
        raw_track=raw_track,
        present_block_count=94,
        missing_block_count=0,
        selected_bad_checksum=0,
        selected_sum_checksum=0,
        selected_crc8_checksum=0,
        candidate_count=288,
        sectors=tuple(
            DecodedSector(
                sector_nr=index,
                track_nr=0,
                payload=(b"A" if index == 2 else b"\x00") * 512,
                checksum_ok=True,
            )
            for index in range(11)
        ),
        repair_report=None,
        candidate_blocks={1: (object(),)},
        selected_blocks={1: object()},
    )
    alt_variant = ChecksumTrackVariant(
        raw_track=raw_track,
        sectors=tuple(
            DecodedSector(
                sector_nr=index,
                track_nr=0,
                payload=(b"B" if index == 2 else b"\x00") * 512,
                checksum_ok=True,
            )
            for index in range(11)
        ),
        changed_blocks=((1, 1),),
        changed_slot_indices=(2,),
    )

    monkeypatch.setattr(vbs_merge_module, "merge_vbs_dumps", lambda dumps, **kwargs: (merged_track,))
    monkeypatch.setattr(phase2_merge, "find_checksum_valid_track_variants", lambda *args, **kwargs: (alt_variant,))
    monkeypatch.setattr(disk_identification_module, "identify_adf_by_md5", lambda md5_hex, **kwargs: ())

    summary = decode_pipeline._merge_vbs_to_adf(
        input_paths=(),
        output_path=tmp_path / "out.adf",
        verify_amiga_dos=False,
        repair=True,
        desperate_repair=False,
        dry_run=False,
        vbs_mode="auto",
        verbose=True,
        identify_disk=True,
        _vbs_track_dumps=(),
        _disk_label="Test Disk",
    )

    captured = capsys.readouterr().out

    assert summary.output_path.exists()
    assert summary.output_path.read_bytes()[2 * 512 : 3 * 512] == b"A" * 512
    assert "ADF-W ambiguity resolution:" not in captured
    assert "Scanning checksum-valid alternatives" not in captured
    assert "Checksum-valid alternatives:" not in captured


def test_merge_vbs_to_adf_lists_amigados_details_when_very_verbose(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    def _u32_at(data: bytearray, offset: int, value: int) -> None:
        data[offset : offset + 4] = struct.pack(">I", value & 0xFFFFFFFF)

    def _checksummed_block(block_type: int, sec_type: int) -> bytes:
        raw = bytearray(512)
        _u32_at(raw, 0, block_type)
        raw[508:512] = struct.pack(">i", sec_type)
        _u32_at(raw, 20, 0)
        total = 0
        for index in range(0, 512, 4):
            if index == 20:
                continue
            total = (total + struct.unpack(">I", raw[index : index + 4])[0]) & 0xFFFFFFFF
        _u32_at(raw, 20, (-total) & 0xFFFFFFFF)
        return bytes(raw)

    boot0 = bytearray(512)
    boot0[:4] = b"DOS\x00"
    root_payload = _checksummed_block(2, 1)
    header_payload = _checksummed_block(2, 1)

    track0 = SimpleNamespace(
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
            DecodedSector(
                sector_nr=index,
                track_nr=0,
                payload=header_payload if index == 2 else (bytes(boot0) if index == 0 else b"\x00" * 512),
                checksum_ok=True,
            )
            for index in range(11)
        ),
        repair_report=None,
    )
    track80 = SimpleNamespace(
        group_key=80,
        track_nr=80,
        raw_track=b"\xff" * (94 * 128 + 4),
        present_block_count=94,
        missing_block_count=0,
        selected_bad_checksum=0,
        selected_sum_checksum=0,
        selected_crc8_checksum=0,
        candidate_count=288,
        sectors=tuple(
            DecodedSector(
                sector_nr=index,
                track_nr=80,
                payload=root_payload if index == 0 else b"\x00" * 512,
                checksum_ok=True,
            )
            for index in range(11)
        ),
        repair_report=None,
    )

    monkeypatch.setattr(vbs_merge_module, "merge_vbs_dumps", lambda dumps, **kwargs: (track0, track80))

    decode_pipeline._merge_vbs_to_adf(
        input_paths=(),
        output_path=tmp_path / "dos-verbose.adf",
        verify_amiga_dos=True,
        repair=True,
        desperate_repair=False,
        dry_run=True,
        vbs_mode="auto",
        very_verbose=True,
        _vbs_track_dumps=(),
        _disk_label="Test Disk",
    )

    captured = capsys.readouterr().out

    assert "Track 000 (T00.0): Blocks 94/94 | CRC 94/94 | Sectors 11/11" in captured
    assert "\n                   VBS Slots: 288 decoded | AmigaDOS CRC: 1 correct, 0 bad, 10 not checked" in captured
    assert "MFM Sector 02 (track ???) - Checksum: Header unknown, Data OK" in captured
    assert "Track sector 02 (Block 002) - Checksum OK" in captured


def test_merge_vbs_to_adf_reports_vbs_repair_transition(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    repair_report = SelectionRepairReport(
        applied_passes=(
            SelectionRepairPass(
                slot_index=0,
                candidate_block_numbers=(10, 11, 12, 13, 14),
                changed_blocks=((10, 1), (11, 1), (12, 1), (13, 1), (14, 1)),
                total_combinations=1,
                tried_combinations=1,
                bad_slots_before=1,
                bad_slots_after=0,
            ),
        ),
        skipped_slots=(),
    )
    merged_track = SimpleNamespace(
        group_key=0,
        track_nr=0,
        raw_track=b"\xff" * (94 * 128 + 4),
        present_block_count=94,
        missing_block_count=0,
        selected_bad_checksum=5,
        selected_sum_checksum=0,
        selected_crc8_checksum=0,
        candidate_count=288,
        sectors=tuple(
            DecodedSector(sector_nr=index, track_nr=0, payload=b"\x00" * 512, checksum_ok=True) for index in range(11)
        ),
        repair_report=repair_report,
        known_repaired_sector_nrs=(3,),
        selected_blocks={
            10: DecodedBlock(
                header_sync=MatchResult(HEADERSYNC0, 0),
                checksum=MatchResult(10, 0),
                block_high=MatchResult(0, 0),
                block_low=MatchResult(10, 0),
                data=b"\x0a" * 64,
                repair_actions=("sync", "block number", "checksum"),
            ),
            11: DecodedBlock(
                header_sync=MatchResult(HEADERSYNC0, 0),
                checksum=MatchResult(11, 0),
                block_high=MatchResult(0, 0),
                block_low=MatchResult(11, 0),
                data=b"\x0b" * 64,
                repair_actions=("column-mix",),
            ),
        },
    )

    monkeypatch.setattr(vbs_merge_module, "merge_vbs_dumps", lambda dumps, **kwargs: (merged_track,))

    summary = decode_pipeline._merge_vbs_to_adf(
        input_paths=(),
        output_path=tmp_path / "repaired.adf",
        verify_amiga_dos=False,
        repair=True,
        desperate_repair=False,
        dry_run=True,
        vbs_mode="auto",
        verbose=True,
        _vbs_track_dumps=(),
        _disk_label="Test Disk",
    )

    captured = capsys.readouterr().out

    assert summary.bad_sectors == 0
    assert "Track 000 (T00.0): Blocks 94/94 | CRC 94/94 | Sectors 11/11" in captured
    assert "VBS block repairs: sync=1, number=1, column-mix=1" in captured
    assert captured.count("Sector repairs: known=1") == 2
    assert "\n                   VBS Slots: 288 decoded | VBS issues: checksum 5->0" in captured


def test_id_uses_known_repaired_sector_track_checksum(monkeypatch, tmp_path: Path) -> None:
    fixture_path = Path(__file__).parent / "fixtures" / "known-sector" / "alien-breed-ii-sector-0725-d34.bin"
    corrupted_payload = fixture_path.read_bytes()
    repaired_sectors, repaired_sector_nrs = vbs_merge_module._repair_known_sector_payloads(
        (
            DecodedSector(
                sector_nr=0,
                track_nr=0,
                payload=corrupted_payload,
                checksum_ok=False,
                stored_data_checksum=0,
            ),
        ),
        enabled=True,
    )
    repaired_payload = repaired_sectors[0].payload
    merged_track = SimpleNamespace(
        group_key=0,
        track_nr=0,
        raw_track=b"\xff" * (94 * 128 + 4),
        present_block_count=94,
        missing_block_count=0,
        selected_bad_checksum=0,
        selected_sum_checksum=0,
        selected_crc8_checksum=94,
        candidate_count=94,
        sectors=repaired_sectors
        + tuple(
            DecodedSector(sector_nr=index, track_nr=0, payload=b"\x00" * 512, checksum_ok=True)
            for index in range(1, 11)
        ),
        repair_report=None,
        candidate_blocks=None,
        selected_blocks=None,
        known_repaired_sector_nrs=repaired_sector_nrs,
    )
    captured: dict[str, object] = {}

    monkeypatch.setattr(vbs_merge_module, "merge_vbs_dumps", lambda dumps, **kwargs: (merged_track,))
    monkeypatch.setattr(disk_identification_module, "identify_adf_by_md5", lambda md5_hex, **kwargs: ())
    monkeypatch.setattr(adfw_identification_module, "load_or_build_adfw_index", lambda *args, **kwargs: object())

    def fake_identify_adf_with_adfw(adf_metadata, **kwargs):
        captured["adf_metadata"] = adf_metadata
        return ()

    monkeypatch.setattr(adfw_identification_module, "identify_adf_with_adfw", fake_identify_adf_with_adfw)

    summary = decode_pipeline._merge_vbs_to_adf(
        input_paths=(),
        output_path=tmp_path / "known-id.adf",
        verify_amiga_dos=False,
        repair=True,
        desperate_repair=False,
        dry_run=True,
        vbs_mode="auto",
        identify_disk=True,
        _vbs_track_dumps=(),
        _disk_label="Test Disk",
    )

    track_tail = b"\x00" * (10 * 512)
    corrected_crc = adfw_identification_module.compute_adfw_track_signatures(repaired_payload + track_tail)[0].crc16
    corrupted_crc = adfw_identification_module.compute_adfw_track_signatures(corrupted_payload + track_tail)[0].crc16
    adf_metadata = captured["adf_metadata"]

    assert summary.bad_sectors == 0
    assert corrected_crc != corrupted_crc
    assert adf_metadata.tracks[0].crc16 == corrected_crc


def test_merge_vbs_to_adf_uses_tosec_name_for_auto_output_path(monkeypatch, tmp_path: Path) -> None:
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

    monkeypatch.setattr(vbs_merge_module, "merge_vbs_dumps", lambda dumps, **kwargs: (merged_track,))
    monkeypatch.setattr(
        disk_identification_module,
        "identify_adf_by_md5",
        lambda md5_hex, **kwargs: (
            TosecMatch(
                game_name="Project-X (1992)(Team 17)(Disk 1 of 4)[cr SR]",
                rom_name="project-x.adf",
                md5_hex=md5_hex,
                source_dat="sample.dat",
            ),
        ),
    )

    summary = decode_pipeline._merge_vbs_to_adf(
        input_paths=(tmp_path / "capture.vbss",),
        output_path=None,
        verify_amiga_dos=False,
        repair=False,
        desperate_repair=False,
        dry_run=True,
        vbs_mode="auto",
        identify_disk=True,
        _vbs_track_dumps=(),
        _disk_label="Test Disk",
    )

    assert summary.label == "Project-X (1992)(Team 17)(Disk 1 of 4)[cr SR]"
    assert summary.output_path.name.startswith("Project-X (1992)(Team 17)(Disk 1 of 4)[cr SR][TOSEC]")


def test_merge_vbs_to_adf_uses_adfw_name_when_tosec_has_no_match(monkeypatch, tmp_path: Path) -> None:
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

    monkeypatch.setattr(vbs_merge_module, "merge_vbs_dumps", lambda dumps, **kwargs: (merged_track,))
    monkeypatch.setattr(disk_identification_module, "identify_adf_by_md5", lambda md5_hex, **kwargs: ())
    monkeypatch.setattr(
        adfw_identification_module,
        "load_or_build_adfw_index",
        lambda *args, **kwargs: SimpleNamespace(
            frequent_prefixes=(
                "Warez scene - Soft CD3 od kol Lech - GRY",
                "Warez scene - Soft CD3 od kol Lech - GRY - JAMESPON",
            )
        ),
    )
    monkeypatch.setattr(
        adfw_identification_module,
        "identify_adf_with_adfw",
        lambda adf_bytes, **kwargs: (
            AdfwMatch(
                disk_id=0,
                name="Simon the Sorcerer (1993)(Adventure Soft)(AGA)(Disk 6 of 9)[cr CSL]",
                matched_tracks=158,
                total_tracks=160,
                similarity_ratio=79 / 80,
            ),
        ),
    )

    summary = decode_pipeline._merge_vbs_to_adf(
        input_paths=(tmp_path / "capture.vbss",),
        output_path=None,
        verify_amiga_dos=False,
        repair=False,
        desperate_repair=False,
        dry_run=True,
        vbs_mode="auto",
        identify_disk=True,
        _vbs_track_dumps=(),
        _disk_label="Test Disk",
    )

    assert summary.label == "Simon the Sorcerer (1993)(Adventure Soft)(AGA)(Disk 6 of 9)[cr CSL]"
    assert summary.output_path.name.startswith(
        "Simon the Sorcerer (1993)(Adventure Soft)(AGA)(Disk 6 of 9)[cr CSL][ADF-W 98.8%]"
    )
    assert summary.disk_identification is not None
    assert summary.disk_identification["selected_source"] == "adfw"
    assert (
        summary.disk_identification["selected_label"]
        == "Simon the Sorcerer (1993)(Adventure Soft)(AGA)(Disk 6 of 9)[cr CSL]"
    )
    assert summary.disk_identification["selected_similarity_ratio"] == 79 / 80
    assert isinstance(summary.disk_identification.get("md5"), str)
    assert isinstance(summary.disk_identification.get("adf_crc32"), str)
    assert summary.disk_identification["adfw"] == {
        "similar_match_count": 1,
        "best_match": {
            "name": "Simon the Sorcerer (1993)(Adventure Soft)(AGA)(Disk 6 of 9)[cr CSL]",
            "matched_tracks": 158,
            "total_tracks": 160,
            "similarity_ratio": 79 / 80,
            "match_method": "track_similarity",
        },
        "similar_matches": [
            {
                "name": "Simon the Sorcerer (1993)(Adventure Soft)(AGA)(Disk 6 of 9)[cr CSL]",
                "matched_tracks": 158,
                "total_tracks": 160,
                "similarity_ratio": 79 / 80,
                "match_method": "track_similarity",
            }
        ],
    }


def test_merge_vbs_to_adf_keeps_longer_restored_label_over_shorter_adfw_shorthand(monkeypatch, tmp_path: Path) -> None:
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

    monkeypatch.setattr(vbs_merge_module, "merge_vbs_dumps", lambda dumps, **kwargs: (merged_track,))
    monkeypatch.setattr(disk_identification_module, "identify_adf_by_md5", lambda md5_hex, **kwargs: ())
    monkeypatch.setattr(
        adfw_identification_module,
        "load_or_build_adfw_index",
        lambda *args, **kwargs: SimpleNamespace(
            frequent_prefixes=(
                "Warez scene - Soft CD3 od kol Lech - GRY",
                "Warez scene - Soft CD3 od kol Lech - GRY - JAMESPON",
            )
        ),
    )
    monkeypatch.setattr(
        adfw_identification_module,
        "identify_adf_with_adfw",
        lambda adf_bytes, **kwargs: (
            AdfwMatch(
                disk_id=0,
                name="Warez scene - Soft CD3 od kol Lech - GRY - JAMESPON - JAMESPON",
                matched_tracks=92,
                total_tracks=98,
                similarity_ratio=92 / 98,
            ),
        ),
    )

    summary = decode_pipeline._merge_vbs_to_adf(
        input_paths=(tmp_path / "capture.vbss",),
        output_path=None,
        verify_amiga_dos=False,
        repair=False,
        desperate_repair=False,
        dry_run=True,
        vbs_mode="auto",
        identify_disk=True,
        _vbs_track_dumps=(),
        _disk_label="JAMES POND - KTS`90",
    )

    assert summary.label == "JAMES POND - KTS`90"
    assert summary.output_path.name.startswith("JAMES POND - KTS`90")
    assert summary.disk_identification is not None
    assert summary.disk_identification["selected_source"] == "adfw"
    assert summary.disk_identification["selected_label"] == "JAMESPON"


def test_merge_vbs_to_adf_includes_partial_adfw_ratio_in_output_filename_before_bad_suffix(
    monkeypatch, tmp_path: Path
) -> None:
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
                payload=(b"X" * 512) if index == 3 else b"\x00" * 512,
                checksum_ok=(index != 3),
            )
            for index in range(11)
        ),
        repair_report=None,
        candidate_blocks=None,
        selected_blocks=None,
    )

    monkeypatch.setattr(vbs_merge_module, "merge_vbs_dumps", lambda dumps, **kwargs: (merged_track,))
    monkeypatch.setattr(disk_identification_module, "identify_adf_by_md5", lambda md5_hex, **kwargs: ())
    monkeypatch.setattr(adfw_identification_module, "load_or_build_adfw_index", lambda *args, **kwargs: object())
    monkeypatch.setattr(
        adfw_identification_module,
        "identify_adf_with_adfw",
        lambda adf_bytes, **kwargs: (
            AdfwMatch(
                disk_id=0,
                name="Project-X (1992)(Team 17)(Disk 3 of 4)[cr SR]",
                matched_tracks=158,
                total_tracks=160,
                similarity_ratio=79 / 80,
            ),
        ),
    )

    summary = decode_pipeline._merge_vbs_to_adf(
        input_paths=(tmp_path / "capture.vbss",),
        output_path=None,
        verify_amiga_dos=False,
        repair=False,
        desperate_repair=False,
        dry_run=True,
        vbs_mode="auto",
        identify_disk=True,
        _vbs_track_dumps=(),
        _disk_label="Test Disk",
    )

    assert summary.label == "Project-X (1992)(Team 17)(Disk 3 of 4)[cr SR]"
    assert summary.output_path.name.startswith("Project-X (1992)(Team 17)(Disk 3 of 4)[cr SR][ADF-W 98.8%][b ")


@pytest.mark.parametrize(
    ("method", "existing_tag", "expected_tag"),
    [
        ("doscopy", "", "[m doscopy]"),
        ("bamcopy", "", "[m bamcopy]"),
        ("crc32", "", ""),
        ("track_similarity", "", ""),
        ("doscopy", "[m doscopy]", "[m doscopy]"),
        ("bamcopy", "[m BAMCopy]", "[m BAMCopy]"),
        ("doscopy", "[m bamcopy,doscopy]", "[m bamcopy,doscopy]"),
        ("doscopy", "[m bamcopy]", "[m bamcopy][m doscopy]"),
    ],
)
def test_disk_identification_output_label_preserves_copy_method(
    method: str, existing_tag: str, expected_tag: str
) -> None:
    title = "Magicway (1992)(Schatztruhe)[cr GOD][a]"
    payload = disk_id_helpers._disk_identification_payload(
        "deadbeefdeadbeefdeadbeefdeadbeef",
        adfw_matches=(
            AdfwMatch(
                disk_id=0,
                name=title + existing_tag,
                matched_tracks=160,
                total_tracks=160,
                similarity_ratio=1.0,
                match_method=method,
            ),
        ),
    )

    assert payload is not None
    assert payload["adfw"]["best_match"]["match_method"] == method
    assert payload["adfw"]["similar_matches"][0]["match_method"] == method
    assert disk_id_helpers._disk_identification_output_label(payload) == title + expected_tag + "[ADF-W]"


@pytest.mark.parametrize("method", ["crc32", "doscopy", "bamcopy"])
def test_descriptive_label_preserves_exact_confidence_and_method(method: str) -> None:
    exact = AdfwMatch(
        disk_id=0,
        name="scene-alias",
        matched_tracks=160,
        total_tracks=160,
        similarity_ratio=1.0,
        match_method=method,
    )
    descriptive = AdfwMatch(
        disk_id=1,
        name="Battletoads (1994)(Mindscape)(Disk 2 of 2)",
        matched_tracks=159,
        total_tracks=160,
        similarity_ratio=159 / 160,
    )
    payload = disk_id_helpers._disk_identification_payload(
        "deadbeefdeadbeefdeadbeefdeadbeef",
        adfw_matches=(exact, descriptive),
    )

    assert payload is not None
    assert payload["selected_similarity_ratio"] == 1.0
    assert payload["adfw"]["best_match"]["match_method"] == "track_similarity"
    assert payload["adfw"]["best_match"]["similarity_ratio"] == 159 / 160
    assert payload["adfw"]["exact_match"] == disk_id_helpers._serialize_adfw_match(exact)
    method_tag = f"[m {method}]" if method in ("doscopy", "bamcopy") else ""
    assert disk_id_helpers._disk_identification_output_label(payload) == descriptive.name + method_tag + "[ADF-W]"


def test_disk_identification_output_label_keeps_alias_when_descriptive_beyond_margin() -> None:
    # The descriptive candidate trails the top alias by more than the descriptive
    # margin (33% vs 15%), so it is treated as a different disk and the alias wins.
    payload = disk_id_helpers._disk_identification_payload(
        "deadbeefdeadbeefdeadbeefdeadbeef",
        adfw_matches=(
            AdfwMatch(
                disk_id=0,
                name="Buck Rogers - Disk 2",
                matched_tracks=114,
                total_tracks=160,
                similarity_ratio=0.7125,
            ),
            AdfwMatch(
                disk_id=1,
                name="Unknown gray disk",
                matched_tracks=114,
                total_tracks=160,
                similarity_ratio=0.7125,
            ),
            AdfwMatch(
                disk_id=2,
                name="Postman Pat 3 - To the Rescue! (1992)(Alternative)[cr TEST]",
                matched_tracks=61,
                total_tracks=160,
                similarity_ratio=0.38125,
            ),
        ),
    )

    assert payload is not None
    assert payload["selected_label"] == "Buck Rogers - Disk 2"
    assert payload["selected_similarity_ratio"] == 0.7125
    assert disk_id_helpers._disk_identification_output_label(payload) == "Buck Rogers - Disk 2 [ADF-W 71.2%]"


def test_disk_identification_payload_promotes_catalog_title_alias_over_short_code() -> None:
    payload = disk_id_helpers._disk_identification_payload(
        "deadbeefdeadbeefdeadbeefdeadbeef",
        adfw_matches=(
            AdfwMatch(
                disk_id=0,
                name="Warez scene - Bird CD 02 - 379 yogi-greatescape - 1dysk",
                matched_tracks=157,
                total_tracks=160,
                similarity_ratio=0.98125,
            ),
            AdfwMatch(
                disk_id=1,
                name="Warez scene - Arcade Games - ARCADE - Y02",
                matched_tracks=157,
                total_tracks=160,
                similarity_ratio=0.98125,
            ),
            AdfwMatch(
                disk_id=2,
                name="Yori's Unrenamed part 026 - yogi-greatescape",
                matched_tracks=157,
                total_tracks=160,
                similarity_ratio=0.98125,
            ),
        ),
        adfw_prefixes=(
            "Warez scene - Bird CD 02",
            "Warez scene - Arcade Games - ARCADE",
            "Yori's Unrenamed part 026",
        ),
    )

    assert payload is not None
    assert payload["selected_label"] == "Yogi-Greatescape (Disk 1)"
    assert disk_id_helpers._disk_identification_output_label(payload) == "Yogi-Greatescape (Disk 1)[ADF-W 98.1%]"


def test_disk_identification_output_label_prefers_tosec_like_candidate_with_small_ratio_gap() -> None:
    payload = disk_id_helpers._disk_identification_payload(
        "deadbeefdeadbeefdeadbeefdeadbeef",
        adfw_matches=(
            AdfwMatch(
                disk_id=0,
                name="CYWIL_PL - CIVILPL1",
                matched_tracks=117,
                total_tracks=142,
                similarity_ratio=117 / 142,
            ),
            AdfwMatch(
                disk_id=1,
                name="ZZZ_UNK__CIVILPL1",
                matched_tracks=117,
                total_tracks=142,
                similarity_ratio=117 / 142,
            ),
            AdfwMatch(
                disk_id=2,
                name="Civilization v855.01 (1992)(MicroProse)(Disk 1 of 4)[cr CSL][tr pl]",
                matched_tracks=105,
                total_tracks=142,
                similarity_ratio=105 / 142,
            ),
        ),
    )

    assert payload is not None
    assert payload["selected_label"] == "Civilization v855.01 (1992)(MicroProse)(Disk 1 of 4)[cr CSL][tr pl]"
    assert payload["selected_similarity_ratio"] == 105 / 142
    assert disk_id_helpers._disk_identification_output_label(payload) == (
        "Civilization v855.01 (1992)(MicroProse)(Disk 1 of 4)[cr CSL][tr pl][ADF-W 73.9%]"
    )


def test_disk_identification_output_label_prefers_tosec_like_candidate_with_twelve_point_gap() -> None:
    payload = disk_id_helpers._disk_identification_payload(
        "deadbeefdeadbeefdeadbeefdeadbeef",
        adfw_matches=(
            AdfwMatch(
                disk_id=0,
                name="CYWIL_PL - CIVILPL2",
                matched_tracks=144,
                total_tracks=160,
                similarity_ratio=144 / 160,
            ),
            AdfwMatch(
                disk_id=1,
                name="ZZZ_UNK__CIVILPL2",
                matched_tracks=144,
                total_tracks=160,
                similarity_ratio=144 / 160,
            ),
            AdfwMatch(
                disk_id=2,
                name="Civilization v855.01 (1992)(MicroProse)(Disk 2 of 4)[tr pl]",
                matched_tracks=126,
                total_tracks=160,
                similarity_ratio=126 / 160,
            ),
        ),
    )

    assert payload is not None
    assert payload["selected_label"] == "Civilization v855.01 (1992)(MicroProse)(Disk 2 of 4)[tr pl]"
    assert payload["selected_similarity_ratio"] == 126 / 160
    assert disk_id_helpers._disk_identification_output_label(payload) == (
        "Civilization v855.01 (1992)(MicroProse)(Disk 2 of 4)[tr pl][ADF-W 78.8%]"
    )


def test_disk_identification_output_label_prefers_any_tosec_like_candidate_without_threshold() -> None:
    payload = disk_id_helpers._disk_identification_payload(
        "deadbeefdeadbeefdeadbeefdeadbeef",
        adfw_matches=(
            AdfwMatch(
                disk_id=0,
                name="Warez scene - AGAMES2 - SILENT22",
                matched_tracks=86,
                total_tracks=160,
                similarity_ratio=86 / 160,
            ),
            AdfwMatch(
                disk_id=1,
                name="Silent Service II v1.01 (1991-08-07)(MicroProse)(Disk 2 of 2)(ORIGINAL)",
                matched_tracks=84,
                total_tracks=160,
                similarity_ratio=84 / 160,
            ),
        ),
    )

    assert payload is not None
    assert payload["selected_label"] == "Silent Service II v1.01 (1991-08-07)(MicroProse)(Disk 2 of 2)(ORIGINAL)"
    assert payload["selected_similarity_ratio"] == 84 / 160
    assert disk_id_helpers._disk_identification_output_label(payload) == (
        "Silent Service II v1.01 (1991-08-07)(MicroProse)(Disk 2 of 2)(ORIGINAL)[ADF-W 52.5%]"
    )


def test_disk_identification_output_label_prefers_tosec_like_candidate_at_forty_six_percent() -> None:
    payload = disk_id_helpers._disk_identification_payload(
        "deadbeefdeadbeefdeadbeefdeadbeef",
        adfw_matches=(
            AdfwMatch(
                disk_id=0,
                name="Warez scene - AGAMES2 - SILENT22",
                matched_tracks=85,
                total_tracks=160,
                similarity_ratio=85 / 160,
            ),
            AdfwMatch(
                disk_id=1,
                name="Silent Service II v1.01 (1991-08-07)(MicroProse)(Disk 2 of 2)(ORIGINAL)",
                matched_tracks=74,
                total_tracks=160,
                similarity_ratio=74 / 160,
            ),
        ),
    )

    assert payload is not None
    assert payload["selected_label"] == "Silent Service II v1.01 (1991-08-07)(MicroProse)(Disk 2 of 2)(ORIGINAL)"
    assert payload["selected_similarity_ratio"] == 74 / 160
    assert disk_id_helpers._disk_identification_output_label(payload) == (
        "Silent Service II v1.01 (1991-08-07)(MicroProse)(Disk 2 of 2)(ORIGINAL)[ADF-W 46.2%]"
    )


def test_disk_identification_output_label_prefers_tosec_like_candidate_at_twenty_eight_percent() -> None:
    payload = disk_id_helpers._disk_identification_payload(
        "deadbeefdeadbeefdeadbeefdeadbeef",
        adfw_matches=(
            AdfwMatch(
                disk_id=0,
                name="Warez scene - SSC (Soft Selling Company) - 1472 - SuperFrog     (4-4)",
                matched_tracks=46,
                total_tracks=160,
                similarity_ratio=46 / 160,
            ),
            AdfwMatch(
                disk_id=1,
                name="Superfrog (1993)(Team 17)(Disk 4 of 4)[cr CSL]",
                matched_tracks=46,
                total_tracks=160,
                similarity_ratio=46 / 160,
            ),
        ),
    )

    assert payload is not None
    assert payload["selected_label"] == "Superfrog (1993)(Team 17)(Disk 4 of 4)[cr CSL]"
    assert payload["selected_similarity_ratio"] == 46 / 160
    assert disk_id_helpers._disk_identification_output_label(payload) == (
        "Superfrog (1993)(Team 17)(Disk 4 of 4)[cr CSL][ADF-W 28.7%]"
    )


def test_disk_identification_output_label_falls_back_to_last_adfw_segment_when_no_tosec_like_candidate() -> None:
    payload = disk_id_helpers._disk_identification_payload(
        "deadbeefdeadbeefdeadbeefdeadbeef",
        adfw_matches=(
            AdfwMatch(
                disk_id=0,
                name="Warez scene - SSC (Soft Selling Company) - 3842 - Flight Of The (3-A)",
                matched_tracks=143,
                total_tracks=160,
                similarity_ratio=0.89,
            ),
        ),
        adfw_prefixes=("Warez scene - SSC (Soft Selling Company) - 3842",),
    )

    assert payload is not None
    assert payload["selected_label"] == "Flight Of The (3-A)"
    assert disk_id_helpers._disk_identification_output_label(payload) == "Flight Of The (3-A)[ADF-W 89.0%]"


def test_clean_adfw_candidate_name_keeps_separator_inside_brackets_and_parentheses() -> None:
    # Tags are kept (only the hash dump tag is dropped); the " - " inside brackets
    # and parentheses must not be mistaken for a scene-prefix separator.
    candidate = (
        "Stardust (1993)(Bloodhouse - Daze Marketing)(Disk 2 of 3)[cr CLS - ZNT][m empty sectors][768C9CE9][ALT]"
    )

    assert (
        disk_id_helpers._clean_adfw_candidate_name(candidate)
        == "Stardust (1993)(Bloodhouse - Daze Marketing)(Disk 2 of 3)[cr CLS - ZNT][m empty sectors][ALT]"
    )


def test_clean_adfw_candidate_name_strips_numeric_prefix_and_hash_keeps_other_tags() -> None:
    candidate = "082 - JAMESPON[b 396,442,491,528,575,685][768C9CE9][ALT]"

    assert disk_id_helpers._clean_adfw_candidate_name(candidate) == "JAMESPON[b 396,442,491,528,575,685][ALT]"


def test_clean_adfw_candidate_name_removes_longest_dynamic_prefix() -> None:
    candidate = "Warez scene - Abaddon Games #2 - ECS - Super - Gra[m]"

    assert (
        disk_id_helpers._clean_adfw_candidate_name(
            candidate,
            removable_prefixes=(
                "Warez scene - Abaddon Games #2",
                "Warez scene - Abaddon Games #2 - ECS",
            ),
        )
        == "Super - Gra[m]"
    )


def test_clean_adfw_candidate_name_removes_frequent_single_segment_prefix_and_keeps_title_prefix() -> None:
    candidate = "Yori's Unrenamed part 101 - UFO - Enemy Unknown (1995 MicroProse)(M3)(Disk 5 of 5)"

    assert (
        disk_id_helpers._clean_adfw_candidate_name(
            candidate,
            removable_prefixes=("Yori's Unrenamed part 101",),
        )
        == "UFO - Enemy Unknown (1995 MicroProse)(M3)(Disk 5 of 5)"
    )


def test_clean_adfw_candidate_name_keeps_title_prefix_for_two_part_tosec_names() -> None:
    candidate = "Ishar 3 - The Seven Gates of Infinity (1994)(Silmarils)(AGA)(M3)(Disk 2 of 8)[m]"

    assert (
        disk_id_helpers._clean_adfw_candidate_name(candidate)
        == "Ishar 3 - The Seven Gates of Infinity (1994)(Silmarils)(AGA)(M3)(Disk 2 of 8)[m]"
    )


def test_clean_adfw_candidate_name_keeps_short_title_prefix_and_drops_hash_tag() -> None:
    candidate = "UFO - Enemy Unknown (1994)(MicroProse)(AGA)(M3)(Disk 1 of 4)[cr PSG][m doscopy][24C23253][ALT]"

    assert (
        disk_id_helpers._clean_adfw_candidate_name(candidate)
        == "UFO - Enemy Unknown (1994)(MicroProse)(AGA)(M3)(Disk 1 of 4)[cr PSG][m doscopy][ALT]"
    )


def test_clean_adfw_candidate_name_keeps_u_tag() -> None:
    candidate = "Project-X (1992)(Team 17)(Disk 3 of 4)[u]"

    assert disk_id_helpers._clean_adfw_candidate_name(candidate) == "Project-X (1992)(Team 17)(Disk 3 of 4)[u]"


def test_clean_adfw_candidate_name_keeps_o_tag() -> None:
    candidate = "Project-X (1992)(Team 17)(Disk 3 of 4)[o]"

    assert disk_id_helpers._clean_adfw_candidate_name(candidate) == "Project-X (1992)(Team 17)(Disk 3 of 4)[o]"


def test_disk_identification_output_label_adds_space_before_similarity_tag_for_plain_names() -> None:
    payload = disk_id_helpers._disk_identification_payload(
        "deadbeefdeadbeefdeadbeefdeadbeef",
        adfw_matches=(
            AdfwMatch(
                disk_id=0,
                name="082 - JAMESPON",
                matched_tracks=150,
                total_tracks=160,
                similarity_ratio=0.9375,
            ),
        ),
    )

    assert payload is not None
    assert payload["selected_label"] == "JAMESPON"
    assert disk_id_helpers._disk_identification_output_label(payload) == "JAMESPON [ADF-W 93.8%]"


def test_disk_identification_output_label_adds_plain_adfw_tag_for_exact_match() -> None:
    payload = disk_id_helpers._disk_identification_payload(
        "deadbeefdeadbeefdeadbeefdeadbeef",
        adfw_matches=(
            AdfwMatch(
                disk_id=0,
                name="Reunion (1993)(Grandslam)(Disk 1 of 6)",
                matched_tracks=160,
                total_tracks=160,
                similarity_ratio=1.0,
            ),
        ),
    )

    assert payload is not None
    assert payload["selected_label"] == "Reunion (1993)(Grandslam)(Disk 1 of 6)"
    assert disk_id_helpers._disk_identification_output_label(payload) == (
        "Reunion (1993)(Grandslam)(Disk 1 of 6)[ADF-W]"
    )


def test_disk_identification_payload_falls_back_to_rootblock_for_ambiguous_save_disk() -> None:
    # A near-empty save disk ties many unrelated games at the top ratio, so the
    # descriptive titles disagree and the similarity result is non-discriminative;
    # the disk's own rootblock name wins and no [ADF-W] tag is attached.
    payload = disk_id_helpers._disk_identification_payload(
        "deadbeefdeadbeefdeadbeefdeadbeef",
        adfw_matches=(
            AdfwMatch(
                disk_id=0,
                name="Leisure Suit Larry 5 - Passionate Patti v1.000 (1991-12-21)(Sierra)[save disk]",
                matched_tracks=146,
                total_tracks=160,
                similarity_ratio=0.9125,
            ),
            AdfwMatch(
                disk_id=1,
                name="Future Wars - Time Travellers v1.04 (1989)(U.S. Gold)(PAL)[save disk]",
                matched_tracks=146,
                total_tracks=160,
                similarity_ratio=0.9125,
            ),
            AdfwMatch(
                disk_id=2,
                name="Bard's Tale II, The - The Destiny Knight (1988)(Electronic Arts)[save disk]",
                matched_tracks=146,
                total_tracks=160,
                similarity_ratio=0.9125,
            ),
        ),
        rootblock_disk_name="Rearc_v2.08",
    )

    assert payload is not None
    assert payload["selected_source"] == "rootblock"
    assert payload["selected_label"] == "Rearc_v2.08"
    assert "selected_similarity_ratio" not in payload
    assert disk_id_helpers._disk_identification_output_label(payload) == "Rearc_v2.08"


def test_disk_identification_payload_keeps_descriptive_when_titles_agree() -> None:
    # Many near-top entries, but the descriptive ones all share one title, so the
    # match is discriminative: promote the description rather than the rootblock.
    payload = disk_id_helpers._disk_identification_payload(
        "deadbeefdeadbeefdeadbeefdeadbeef",
        adfw_matches=(
            AdfwMatch(
                disk_id=0,
                name="Warez scene - MBL Compilation 06 - GRY - FOTGLORY.AGA - DYSK_2",
                matched_tracks=158,
                total_tracks=160,
                similarity_ratio=0.9875,
            ),
            AdfwMatch(
                disk_id=1,
                name="Football Glory v1.01 rev20.31 (1994)(Black Legend)(AGA)(Disk 2 of 3)[f TRD][a]",
                matched_tracks=157,
                total_tracks=160,
                similarity_ratio=0.98125,
            ),
            AdfwMatch(
                disk_id=2,
                name="Football Glory v1.01 rev20.31 (1994)(Black Legend)(AGA)(Disk 2 of 3)[b corrupt file]",
                matched_tracks=157,
                total_tracks=160,
                similarity_ratio=0.98125,
            ),
        ),
        rootblock_disk_name="FootballGloryAGA Disk2",
    )

    assert payload is not None
    assert payload["selected_source"] == "adfw"
    assert payload["selected_label"] == "Football Glory v1.01 rev20.31 (1994)(Black Legend)(AGA)(Disk 2 of 3)[f TRD][a]"
    assert payload["selected_similarity_ratio"] == 0.98125


def _close_descriptive_adfw_matches() -> tuple[AdfwMatch, ...]:
    return (
        AdfwMatch(
            disk_id=0,
            name="Warez scene - MBL Compilation 06 - GRY - FOTGLORY.AGA - DYSK_2",
            matched_tracks=160,
            total_tracks=160,
            similarity_ratio=1.0,
        ),
        AdfwMatch(
            disk_id=1,
            name="Football Glory v1.01 rev20.31 (1994)(Black Legend)(AGA)(Disk 2 of 3)[f TRD][a]",
            matched_tracks=159,
            total_tracks=160,
            similarity_ratio=159 / 160,
        ),
        AdfwMatch(
            disk_id=2,
            name="Another Game (1995)(Team)(Disk 2 of 2)",
            matched_tracks=159,
            total_tracks=160,
            similarity_ratio=159 / 160,
        ),
        AdfwMatch(
            disk_id=3,
            name="Third Game (1996)(Team)(Disk 1 of 2)",
            matched_tracks=158,
            total_tracks=160,
            similarity_ratio=158 / 160,
        ),
    )


def test_disk_identification_payload_promotes_close_descriptive_match_without_previous_backup() -> None:
    payload = disk_id_helpers._disk_identification_payload(
        "deadbeefdeadbeefdeadbeefdeadbeef",
        adfw_matches=_close_descriptive_adfw_matches(),
        rootblock_disk_name="Fotbg.Loa (Disk 2)",
    )

    assert payload is not None
    assert payload["selected_source"] == "adfw"
    assert payload["selected_label"] == (
        "Football Glory v1.01 rev20.31 (1994)(Black Legend)(AGA)(Disk 2 of 3)[f TRD][a]"
    )
    assert payload["selected_similarity_ratio"] == 159 / 160


def test_disk_identification_payload_requires_previous_backup_title_when_available() -> None:
    matches = _close_descriptive_adfw_matches()
    payload = disk_id_helpers._disk_identification_payload(
        "deadbeefdeadbeefdeadbeefdeadbeef",
        adfw_matches=matches,
        rootblock_disk_name="Fotbg.Loa (Disk 2)",
        previous_backup_label="Other unrelated title (1995)(Team)(Disk 1 of 2)",
    )

    assert payload is not None
    assert payload["selected_source"] == "rootblock"
    assert payload["selected_label"] == "Fotbg.Loa (Disk 2)"

    payload = disk_id_helpers._disk_identification_payload(
        "deadbeefdeadbeefdeadbeefdeadbeef",
        adfw_matches=matches,
        rootblock_disk_name="Fotbg.Loa (Disk 2)",
        previous_backup_label="Football Glory v1.01 rev20.31 (1994)(Black Legend)(AGA)(Disk 1 of 3)",
    )

    assert payload is not None
    assert payload["selected_source"] == "adfw"
    assert payload["selected_label"] == (
        "Football Glory v1.01 rev20.31 (1994)(Black Legend)(AGA)(Disk 2 of 3)[f TRD][a]"
    )


def test_merge_vbs_to_adf_uses_only_clean_tracks_for_adfw_identification(
    monkeypatch,
    tmp_path: Path,
) -> None:
    clean_track = SimpleNamespace(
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
            DecodedSector(sector_nr=index, track_nr=0, payload=b"A" * 512, checksum_ok=True) for index in range(11)
        ),
        repair_report=None,
        candidate_blocks=None,
        selected_blocks=None,
    )
    dirty_track = SimpleNamespace(
        group_key=1,
        track_nr=1,
        raw_track=b"\xee" * (94 * 128 + 4),
        present_block_count=94,
        missing_block_count=0,
        selected_bad_checksum=0,
        selected_sum_checksum=0,
        selected_crc8_checksum=0,
        candidate_count=94,
        sectors=tuple(
            DecodedSector(
                sector_nr=index,
                track_nr=1,
                payload=b"B" * 512,
                checksum_ok=index != 0,
            )
            for index in range(11)
        ),
        repair_report=None,
        candidate_blocks=None,
        selected_blocks=None,
    )
    captured: dict[str, object] = {}

    monkeypatch.setattr(vbs_merge_module, "merge_vbs_dumps", lambda dumps, **kwargs: (clean_track, dirty_track))
    monkeypatch.setattr(disk_identification_module, "identify_adf_by_md5", lambda md5_hex, **kwargs: ())
    monkeypatch.setattr(adfw_identification_module, "load_or_build_adfw_index", lambda *args, **kwargs: object())

    def fake_identify_adf_with_adfw(adf_bytes, **kwargs):
        captured["adf_metadata"] = adf_bytes
        return ()

    monkeypatch.setattr(adfw_identification_module, "identify_adf_with_adfw", fake_identify_adf_with_adfw)

    summary = decode_pipeline._merge_vbs_to_adf(
        input_paths=(tmp_path / "capture.vbss",),
        output_path=tmp_path / "clean-only-id.adf",
        verify_amiga_dos=False,
        repair=False,
        desperate_repair=False,
        dry_run=True,
        vbs_mode="auto",
        identify_disk=True,
        _vbs_track_dumps=(),
        _disk_label="Test Disk",
    )

    track_size = 11 * 512
    adf_metadata = captured["adf_metadata"]
    clean_track_crc = adfw_identification_module.compute_adfw_track_signatures(b"A" * track_size)[0].crc16
    zero_track_crc = adfw_identification_module.compute_adfw_track_signatures(b"\x00" * track_size)[0].crc16

    assert summary.disk_identification is None
    assert adf_metadata.tracks[0].crc16 == clean_track_crc
    assert adf_metadata.tracks[1].crc16 == zero_track_crc
    assert adf_metadata.tracks[2].crc16 == zero_track_crc


def test_disk_identification_output_label_adds_tosec_tag() -> None:
    payload = {
        "selected_source": "tosec",
        "selected_label": "Project-X (1992)(Team 17)(Disk 1 of 4)[cr SR]",
    }

    assert (
        disk_id_helpers._disk_identification_output_label(payload)
        == "Project-X (1992)(Team 17)(Disk 1 of 4)[cr SR][TOSEC]"
    )


def test_merge_vbs_to_adf_does_not_print_top_adfw_candidates_for_dry_run_without_verbose(
    monkeypatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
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

    monkeypatch.setattr(vbs_merge_module, "merge_vbs_dumps", lambda dumps, **kwargs: (merged_track,))
    monkeypatch.setattr(disk_identification_module, "identify_adf_by_md5", lambda md5_hex, **kwargs: ())
    monkeypatch.setattr(adfw_identification_module, "load_or_build_adfw_index", lambda *args, **kwargs: object())

    def fake_identify_adf_with_adfw(adf_bytes, **kwargs):
        return (
            AdfwMatch(
                disk_id=0,
                name="Workbench 3.0 (Disk 1)",
                matched_tracks=86,
                total_tracks=160,
                similarity_ratio=43 / 80,
            ),
            AdfwMatch(
                disk_id=1,
                name="Workbench 3.0 (Disk 2)",
                matched_tracks=82,
                total_tracks=160,
                similarity_ratio=41 / 80,
            ),
        )

    monkeypatch.setattr(adfw_identification_module, "identify_adf_with_adfw", fake_identify_adf_with_adfw)

    summary = decode_pipeline._merge_vbs_to_adf(
        input_paths=(tmp_path / "capture.vbss",),
        output_path=tmp_path / "verbose-match.adf",
        verify_amiga_dos=False,
        repair=False,
        desperate_repair=False,
        dry_run=True,
        vbs_mode="auto",
        identify_disk=True,
        _vbs_track_dumps=(),
        _disk_label="Test Disk",
    )

    output = capsys.readouterr().out

    assert summary.label == "Test Disk"
    assert summary.disk_identification is None
    assert "ADF-W ID: no similar match" in output
    assert "ADF-W Top 2:" not in output
    assert "1. Workbench 3.0 (Disk 1) [53.8%, 86/160 tracks]" not in output
    assert "2. Workbench 3.0 (Disk 2) [51.2%, 82/160 tracks]" not in output


def test_merge_vbs_to_adf_prints_top_adfw_candidates_for_verbose_match(
    monkeypatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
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

    thresholds: list[float] = []

    monkeypatch.setattr(vbs_merge_module, "merge_vbs_dumps", lambda dumps, **kwargs: (merged_track,))
    monkeypatch.setattr(disk_identification_module, "identify_adf_by_md5", lambda md5_hex, **kwargs: ())
    monkeypatch.setattr(adfw_identification_module, "load_or_build_adfw_index", lambda *args, **kwargs: object())

    def fake_identify_adf_with_adfw(adf_bytes, **kwargs):
        threshold = kwargs.get("similarity_threshold", 0.55)
        thresholds.append(threshold)
        if threshold >= 0.55:
            return (
                AdfwMatch(
                    disk_id=0,
                    name="Simon the Sorcerer (1993)(Adventure Soft)(AGA)(Disk 6 of 9)[cr CSL]",
                    matched_tracks=158,
                    total_tracks=160,
                    similarity_ratio=79 / 80,
                ),
            )
        return (
            AdfwMatch(
                disk_id=0,
                name="Simon the Sorcerer (1993)(Adventure Soft)(AGA)(Disk 6 of 9)[cr CSL]",
                matched_tracks=158,
                total_tracks=160,
                similarity_ratio=79 / 80,
            ),
            AdfwMatch(
                disk_id=1,
                name="Simon the Sorcerer (1993)(Adventure Soft)(AGA)(Disk 5 of 9)[cr CSL]",
                matched_tracks=150,
                total_tracks=160,
                similarity_ratio=75 / 80,
            ),
        )

    monkeypatch.setattr(adfw_identification_module, "identify_adf_with_adfw", fake_identify_adf_with_adfw)
    monkeypatch.setattr(
        merge_disk_identification,
        "_adfw_mismatched_track_labels",
        lambda **kwargs: ("T00.1", "T79.0"),
    )

    summary = decode_pipeline._merge_vbs_to_adf(
        input_paths=(tmp_path / "capture.vbss",),
        output_path=tmp_path / "verbose-no-match.adf",
        verify_amiga_dos=False,
        repair=False,
        desperate_repair=False,
        dry_run=False,
        vbs_mode="auto",
        identify_disk=True,
        verbose=True,
        _vbs_track_dumps=(),
        _disk_label="Test Disk",
    )

    output = capsys.readouterr().out

    assert summary.label == "Simon the Sorcerer (1993)(Adventure Soft)(AGA)(Disk 6 of 9)[cr CSL]"
    assert "ADF-W ID: Simon the Sorcerer (1993)(Adventure Soft)(AGA)(Disk 6 of 9)[cr CSL] [98.8%]" in output
    assert "ADF-W mismatched tracks: T00.1, T79.0" in output
    assert "ADF-W Top 2:" in output
    assert "1. Simon the Sorcerer (1993)(Adventure Soft)(AGA)(Disk 6 of 9)[cr CSL] [98.8%, 158/160 tracks]" in output
    assert "2. Simon the Sorcerer (1993)(Adventure Soft)(AGA)(Disk 5 of 9)[cr CSL] [93.8%, 150/160 tracks]" in output
    assert thresholds == [0.0]


def test_merge_vbs_to_adf_prints_top_adfw_candidates_for_verbose_without_similar_match(
    monkeypatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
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

    monkeypatch.setattr(vbs_merge_module, "merge_vbs_dumps", lambda dumps, **kwargs: (merged_track,))
    monkeypatch.setattr(disk_identification_module, "identify_adf_by_md5", lambda md5_hex, **kwargs: ())
    monkeypatch.setattr(adfw_identification_module, "load_or_build_adfw_index", lambda *args, **kwargs: object())

    def fake_identify_adf_with_adfw(adf_bytes, **kwargs):
        return (
            AdfwMatch(
                disk_id=0,
                name="Workbench 3.0 (Disk 1)",
                matched_tracks=86,
                total_tracks=160,
                similarity_ratio=43 / 80,
            ),
            AdfwMatch(
                disk_id=1,
                name="Workbench 3.0 (Disk 2)",
                matched_tracks=82,
                total_tracks=160,
                similarity_ratio=41 / 80,
            ),
        )

    monkeypatch.setattr(adfw_identification_module, "identify_adf_with_adfw", fake_identify_adf_with_adfw)

    summary = decode_pipeline._merge_vbs_to_adf(
        input_paths=(tmp_path / "capture.vbss",),
        output_path=tmp_path / "verbose-no-match.adf",
        verify_amiga_dos=False,
        repair=False,
        desperate_repair=False,
        dry_run=False,
        vbs_mode="auto",
        identify_disk=True,
        verbose=True,
        _vbs_track_dumps=(),
        _disk_label="Test Disk",
    )

    output = capsys.readouterr().out

    assert summary.label == "Test Disk"
    assert summary.disk_identification is None
    assert "ADF-W ID: no similar match" in output
    assert "ADF-W mismatched tracks:" not in output
    assert "ADF-W Top 2:" in output
    assert "1. Workbench 3.0 (Disk 1) [53.8%, 86/160 tracks]" in output
    assert "2. Workbench 3.0 (Disk 2) [51.2%, 82/160 tracks]" in output


def test_merge_vbs_to_adf_prefers_adfw_label_over_prefixed_dump_name(
    monkeypatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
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

    polluted_label = "Yori's Unrenamed part 030 - Dev Pack v3.04 (2D-Kick2) (Side 1)"
    identified_label = "Dev Pack v3.04 (2D-Kick2) (Side 1)"

    monkeypatch.setattr(vbs_merge_module, "merge_vbs_dumps", lambda dumps, **kwargs: (merged_track,))
    monkeypatch.setattr(disk_identification_module, "identify_adf_by_md5", lambda md5_hex, **kwargs: ())
    monkeypatch.setattr(adfw_identification_module, "load_or_build_adfw_index", lambda *args, **kwargs: object())
    monkeypatch.setattr(
        adfw_identification_module,
        "identify_adf_with_adfw",
        lambda adf_bytes, **kwargs: (
            AdfwMatch(
                disk_id=0,
                name=identified_label,
                matched_tracks=158,
                total_tracks=160,
                similarity_ratio=79 / 80,
            ),
        ),
    )

    summary = decode_pipeline._merge_vbs_to_adf(
        input_paths=(tmp_path / "capture.vbss",),
        output_path=None,
        verify_amiga_dos=False,
        repair=False,
        desperate_repair=False,
        dry_run=True,
        vbs_mode="auto",
        identify_disk=True,
        _vbs_track_dumps=(),
        _disk_label=polluted_label,
    )

    output = capsys.readouterr().out

    assert summary.label == identified_label
    assert summary.output_path.name == "Dev Pack v3.04 (2D-Kick2) (Side 1)[ADF-W 98.8%][b 11-1759].adf"
    assert "Backup partially restored:" in output
    assert polluted_label in output
    assert "Resolved backup label: Dev Pack v3.04 (2D-Kick2) (Side 1)" in output


def test_merge_vbs_to_adf_scales_adfw_threshold_by_good_track_ratio(monkeypatch, tmp_path: Path) -> None:
    good_track = SimpleNamespace(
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
    bad_track = SimpleNamespace(
        group_key=1,
        track_nr=1,
        raw_track=b"\xff" * (94 * 128 + 4),
        present_block_count=94,
        missing_block_count=0,
        selected_bad_checksum=0,
        selected_sum_checksum=0,
        selected_crc8_checksum=0,
        candidate_count=94,
        sectors=tuple(
            DecodedSector(sector_nr=index, track_nr=1, payload=b"\x00" * 512, checksum_ok=(index != 0))
            for index in range(11)
        ),
        repair_report=None,
        candidate_blocks=None,
        selected_blocks=None,
    )

    monkeypatch.setattr(vbs_merge_module, "merge_vbs_dumps", lambda dumps, **kwargs: (good_track, bad_track))
    monkeypatch.setattr(disk_identification_module, "identify_adf_by_md5", lambda md5_hex, **kwargs: ())
    monkeypatch.setattr(adfw_identification_module, "load_or_build_adfw_index", lambda *args, **kwargs: object())
    captured_thresholds: list[float] = []

    def fake_identify_adf_with_adfw(adf_bytes, **kwargs):
        captured_thresholds.append(kwargs.get("similarity_threshold", 0.55))
        return (
            AdfwMatch(
                disk_id=0,
                name="Workbench 3.0 (Disk 2)",
                matched_tracks=76,
                total_tracks=160,
                similarity_ratio=38 / 80,
            ),
        )

    monkeypatch.setattr(adfw_identification_module, "identify_adf_with_adfw", fake_identify_adf_with_adfw)

    summary = decode_pipeline._merge_vbs_to_adf(
        input_paths=(tmp_path / "capture.vbss",),
        output_path=None,
        verify_amiga_dos=False,
        repair=False,
        desperate_repair=False,
        dry_run=True,
        vbs_mode="auto",
        identify_disk=True,
        _vbs_track_dumps=(),
        _disk_label="Test Disk",
    )

    assert captured_thresholds == [0.0]
    assert summary.label == "Workbench 3.0 (Disk 2)"
    assert summary.disk_identification is not None
    assert summary.disk_identification["selected_source"] == "adfw"


def test_merge_vbs_to_adf_keeps_non_placeholder_backup_label_for_low_confidence_adfw(
    monkeypatch, tmp_path: Path
) -> None:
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

    monkeypatch.setattr(vbs_merge_module, "merge_vbs_dumps", lambda dumps, **kwargs: (merged_track,))
    monkeypatch.setattr(disk_identification_module, "identify_adf_by_md5", lambda md5_hex, **kwargs: ())
    monkeypatch.setattr(adfw_identification_module, "load_or_build_adfw_index", lambda *args, **kwargs: object())
    monkeypatch.setattr(
        adfw_identification_module,
        "identify_adf_with_adfw",
        lambda adf_bytes, **kwargs: (
            AdfwMatch(
                disk_id=0,
                name="Final Conflict, The (1990)(Impressions)",
                matched_tracks=117,
                total_tracks=160,
                similarity_ratio=117 / 160,
            ),
        ),
    )

    summary = decode_pipeline._merge_vbs_to_adf(
        input_paths=(tmp_path / "capture.vbss",),
        output_path=None,
        verify_amiga_dos=False,
        repair=False,
        desperate_repair=False,
        dry_run=True,
        vbs_mode="auto",
        identify_disk=True,
        _vbs_track_dumps=(),
        _disk_label="Gobliiins1",
    )

    assert summary.label == "Gobliiins1"
    assert summary.output_path.name.startswith("Gobliiins1")
    assert summary.disk_identification is not None
    assert summary.disk_identification["selected_source"] == "adfw"
    assert summary.disk_identification["selected_label"] == "Final Conflict, The (1990)(Impressions)"


def test_merge_vbs_to_adf_expands_compact_disk_alias_when_adfw_disk_number_matches(monkeypatch, tmp_path: Path) -> None:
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

    monkeypatch.setattr(vbs_merge_module, "merge_vbs_dumps", lambda dumps, **kwargs: (merged_track,))
    monkeypatch.setattr(disk_identification_module, "identify_adf_by_md5", lambda md5_hex, **kwargs: ())
    monkeypatch.setattr(adfw_identification_module, "load_or_build_adfw_index", lambda *args, **kwargs: object())
    monkeypatch.setattr(
        adfw_identification_module,
        "identify_adf_with_adfw",
        lambda adf_bytes, **kwargs: (
            AdfwMatch(
                disk_id=0,
                name="Civilization v855.01 (1992)(MicroProse)(Disk 1 of 4)[tr pl]",
                matched_tracks=117,
                total_tracks=160,
                similarity_ratio=117 / 160,
            ),
        ),
    )

    summary = decode_pipeline._merge_vbs_to_adf(
        input_paths=(tmp_path / "capture.vbss",),
        output_path=None,
        verify_amiga_dos=False,
        repair=False,
        desperate_repair=False,
        dry_run=True,
        vbs_mode="auto",
        identify_disk=True,
        _vbs_track_dumps=(),
        _disk_label="CIV1",
    )

    assert summary.label == "Civilization v855.01 (1992)(MicroProse)(Disk 1 of 4)[tr pl]"
    assert summary.output_path.name.startswith(
        "Civilization v855.01 (1992)(MicroProse)(Disk 1 of 4)[tr pl][ADF-W 73.1%]"
    )
    assert summary.disk_identification is not None
    assert summary.disk_identification["selected_source"] == "adfw"


def test_should_apply_identified_label_respects_override_threshold() -> None:
    accepted_disk_identification = {
        "selected_source": "adfw",
        "selected_similarity_ratio": 0.85,
        "adfw": {"best_match": {"similarity_ratio": 0.85}},
    }
    rejected_disk_identification = {
        "selected_source": "adfw",
        "selected_similarity_ratio": 0.84375,
        "adfw": {"best_match": {"similarity_ratio": 0.84375}},
    }
    # Default 85% threshold accepts an 85.0% match over a meaningful backup.
    assert (
        merge_disk_identification._should_apply_identified_label(
            "030 - PD Pack #2",
            "64 Plus 4 i Amiga Public Domain Pack #02 (1991-02)(ABUK)(PL)",
            disk_identification=accepted_disk_identification,
        )
        is True
    )
    # One ADF-W track below the default still keeps the meaningful backup label.
    assert (
        merge_disk_identification._should_apply_identified_label(
            "030 - PD Pack #2",
            "64 Plus 4 i Amiga Public Domain Pack #02 (1991-02)(ABUK)(PL)",
            disk_identification=rejected_disk_identification,
        )
        is False
    )
    # Lowering the threshold below the match ratio adopts the ADF-W name.
    assert (
        merge_disk_identification._should_apply_identified_label(
            "030 - PD Pack #2",
            "64 Plus 4 i Amiga Public Domain Pack #02 (1991-02)(ABUK)(PL)",
            disk_identification=rejected_disk_identification,
            override_similarity_threshold=0.80,
        )
        is True
    )


def test_identify_merged_disk_records_tosec_query_timings() -> None:
    class NoopReporter:
        def __init__(self, **kwargs) -> None:
            _ = kwargs

        def finish(self) -> None:
            pass

    tosec_timings = TosecQueryTimings()
    preloaded_tosec_index = object()
    captured_kwargs: dict[str, object] = {}

    def fake_identify_adf_by_md5(md5_hex: str, **kwargs):
        captured_kwargs["md5_hex"] = md5_hex
        captured_kwargs.update(kwargs)
        timings = kwargs["timings"]
        timings.query_seconds += 0.012
        timings.query_measured = True
        return (
            TosecMatch(
                game_name="TOSEC Disk",
                rom_name="tosec-disk.adf",
                md5_hex=md5_hex,
                source_dat="sample.dat",
            ),
        )

    request = merge_disk_identification._MergedDiskIdentificationRequest(
        identify_disk=True,
        brief=True,
        verbose=False,
        stream=StringIO(),
        label="Backup Disk",
        output_label="Backup Disk",
        disk_identification=None,
        adfw_index=object(),
        adf_data=b"",
        adfw_query_metadata=SimpleNamespace(rootblock_disk_name=None),
        adfw_present_track_nrs=(),
        adfw_ignored_track_nrs=(),
        adf_md5="0" * 32,
        adf_crc32=0,
        correct_tracks=160,
        bad_tracks=0,
        preloaded_tosec_index=preloaded_tosec_index,
        paint=lambda text, *args, **kwargs: text,
        tosec_reporter_type=NoopReporter,
        adfw_reporter_type=NoopReporter,
        identify_adf_by_md5=fake_identify_adf_by_md5,
        load_or_build_adfw_index=lambda **kwargs: pytest.fail("unexpected ADF-W index load"),
        identify_adf_with_adfw=lambda *args, **kwargs: (),
        effective_adfw_similarity_threshold=lambda **kwargs: 0.55,
        disk_identification_payload=lambda md5_hex, **kwargs: {
            "selected_source": "tosec",
            "selected_label": "TOSEC Disk",
        },
        disk_identification_label=lambda payload: payload["selected_label"] if payload else None,
        disk_identification_output_label=lambda payload: f"{payload['selected_label']}[TOSEC]" if payload else None,
        format_disk_identification_summary=lambda payload: payload["selected_label"] if payload else None,
        print_adfw_top_candidates=lambda *args, **kwargs: None,
        top_candidate_limit=100,
        tosec_timings=tosec_timings,
    )

    result = merge_disk_identification._identify_merged_disk(request=request)

    assert captured_kwargs["index"] is preloaded_tosec_index
    assert captured_kwargs["timings"] is tosec_timings
    assert tosec_timings.query_measured is True
    assert result.label == "TOSEC Disk"
    assert result.output_label == "TOSEC Disk[TOSEC]"


def test_should_apply_identified_label_accepts_exact_adfw_match_over_polluted_backup() -> None:
    disk_identification = {
        "selected_source": "adfw",
        "selected_similarity_ratio": 1.0,
        "adfw": {"best_match": {"similarity_ratio": 1.0}},
    }

    assert (
        merge_disk_identification._should_apply_identified_label(
            "058 - 533_v-lab 4.0 - 1dysk [ADF-W]",
            "V-Lab 4.0 - 1dysk",
            disk_identification=disk_identification,
        )
        is True
    )


def test_has_matching_compact_disk_alias_ignores_numeric_prefix_and_bad_suffix() -> None:
    assert merge_disk_identification._has_matching_compact_disk_alias(
        "001 - CIV1 [b 411 sectors]",
        "Civilization v855.01 (1992)(MicroProse)(Disk 1 of 4)[tr pl]",
    )
