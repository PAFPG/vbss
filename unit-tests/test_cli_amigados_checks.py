from __future__ import annotations

import struct
from pathlib import Path
from types import SimpleNamespace

import pytest

from vbsdecode import _amigados_summary as amigados_summary
from vbsdecode import _cli_decode_pipeline as decode_pipeline
from vbsdecode import _vbs_merge as vbs_merge
from vbsdecode.amigados_verify import DOS_ROOT_BLOCK_INDEX
from vbsdecode.constants import SECTORS_PER_TRACK
from vbsdecode.floppy_restore import DecodedSector


def _merge_vbs_to_adf(input_paths, **kwargs):
    return decode_pipeline._merge_vbs_to_adf(
        input_paths,
        options=decode_pipeline._MergeToAdfOptions(**kwargs),
    )


def test_summarize_amigados_checks_requires_valid_rootblock_and_skips_placeholder_bootblock_checksum():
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
    boot1 = bytearray(512)
    root_payload = _checksummed_block(2, 1)

    summary = amigados_summary._summarize_amigados_checks(
        {
            0: {0: bytes(boot0), 1: bytes(boot1)},
            80: {0: root_payload},
        }
    )

    assert summary.disk_detected is True
    assert summary.checks_total == 1
    assert summary.checks_failed == 0
    assert summary.bad_sector_nrs_by_track == {}


def test_summarize_amigados_checks_counts_unused_bad_sectors_from_bitmap():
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

    def _checksummed_bitmap_block(*, used_blocks: tuple[int, ...]) -> bytes:
        raw = bytearray(512)
        for index in range(4, 512, 4):
            _u32_at(raw, index, 0xFFFFFFFF)
        for block_index in used_blocks:
            relative_block_index = block_index - 2
            word_offset = 4 + (relative_block_index // 32) * 4
            word = struct.unpack(">I", raw[word_offset : word_offset + 4])[0]
            word &= ~(1 << (relative_block_index % 32))
            _u32_at(raw, word_offset, word)
        _u32_at(raw, 0, 0)
        total = 0
        for index in range(4, 512, 4):
            total = (total + struct.unpack(">I", raw[index : index + 4])[0]) & 0xFFFFFFFF
        _u32_at(raw, 0, (-total) & 0xFFFFFFFF)
        return bytes(raw)

    def _root_block_with_bitmap(bitmap_block_index: int) -> bytes:
        raw = bytearray(512)
        _u32_at(raw, 0, 2)
        raw[508:512] = struct.pack(">i", 1)
        raw[312:316] = struct.pack(">i", -1)
        _u32_at(raw, 316, bitmap_block_index)
        _u32_at(raw, 20, 0)
        total = 0
        for index in range(0, 512, 4):
            if index == 20:
                continue
            total = (total + struct.unpack(">I", raw[index : index + 4])[0]) & 0xFFFFFFFF
        _u32_at(raw, 20, (-total) & 0xFFFFFFFF)
        return bytes(raw)

    used_bad_sector = 66
    unused_bad_sector = 178
    used_track, used_sector = divmod(used_bad_sector, 11)
    unused_track, unused_sector = divmod(unused_bad_sector, 11)

    broken_used_payload = bytearray(_checksummed_block(2, 1))
    broken_used_payload[64] ^= 0x01
    broken_unused_payload = bytearray(_checksummed_block(2, 1))
    broken_unused_payload[96] ^= 0x01

    root_block_index = 880
    bitmap_block_index = 881
    root_track, root_sector = divmod(root_block_index, 11)
    bitmap_track, bitmap_sector = divmod(bitmap_block_index, 11)

    summary = amigados_summary._summarize_amigados_checks(
        {
            root_track: {
                root_sector: _root_block_with_bitmap(bitmap_block_index),
                bitmap_sector: _checksummed_bitmap_block(
                    used_blocks=(used_bad_sector, root_block_index, bitmap_block_index)
                ),
            },
            used_track: {used_sector: bytes(broken_used_payload)},
            unused_track: {unused_sector: bytes(broken_unused_payload)},
        }
    )

    assert summary.disk_detected is True
    assert summary.checks_failed == 2
    assert summary.bad_unused_sectors == 1
    assert summary.sector_usage_known is True
    assert used_bad_sector in summary.used_block_nrs
    assert unused_bad_sector not in summary.used_block_nrs
    assert amigados_summary._format_bad_sector_entry(used_track, used_sector, summary) == "66 (used!)"
    assert amigados_summary._format_bad_sector_entry(unused_track, unused_sector, summary) == "178 (unused)"


def test_summarize_amigados_checks_tracks_used_non_checksummed_sectors_from_bitmap():
    def _u32_at(data: bytearray, offset: int, value: int) -> None:
        data[offset : offset + 4] = struct.pack(">I", value & 0xFFFFFFFF)

    def _checksummed_root_block(bitmap_block_index: int) -> bytes:
        raw = bytearray(512)
        _u32_at(raw, 0, 2)
        raw[508:512] = struct.pack(">i", 1)
        raw[312:316] = struct.pack(">i", -1)
        _u32_at(raw, 316, bitmap_block_index)
        _u32_at(raw, 20, 0)
        total = 0
        for index in range(0, 512, 4):
            if index == 20:
                continue
            total = (total + struct.unpack(">I", raw[index : index + 4])[0]) & 0xFFFFFFFF
        _u32_at(raw, 20, (-total) & 0xFFFFFFFF)
        return bytes(raw)

    def _checksummed_bitmap_block(*, used_blocks: tuple[int, ...]) -> bytes:
        raw = bytearray(512)
        for index in range(4, 512, 4):
            _u32_at(raw, index, 0xFFFFFFFF)
        for block_index in used_blocks:
            relative_block_index = block_index - 2
            word_offset = 4 + (relative_block_index // 32) * 4
            word = struct.unpack(">I", raw[word_offset : word_offset + 4])[0]
            word &= ~(1 << (relative_block_index % 32))
            _u32_at(raw, word_offset, word)
        _u32_at(raw, 0, 0)
        total = 0
        for index in range(4, 512, 4):
            total = (total + struct.unpack(">I", raw[index : index + 4])[0]) & 0xFFFFFFFF
        _u32_at(raw, 0, (-total) & 0xFFFFFFFF)
        return bytes(raw)

    root_block_index = DOS_ROOT_BLOCK_INDEX
    bitmap_block_index = root_block_index + 1
    used_raw_block_index = 66
    root_track, root_sector = divmod(root_block_index, 11)
    bitmap_track, bitmap_sector = divmod(bitmap_block_index, 11)
    used_track, used_sector = divmod(used_raw_block_index, 11)

    summary = amigados_summary._summarize_amigados_checks(
        {
            root_track: {
                root_sector: _checksummed_root_block(bitmap_block_index),
                bitmap_sector: _checksummed_bitmap_block(
                    used_blocks=(used_raw_block_index, root_block_index, bitmap_block_index)
                ),
            },
            used_track: {
                used_sector: bytes([0x44, 0x6F, 0x57, 0x83]) * 128,
            },
        }
    )

    assert summary.disk_detected is True
    assert summary.bitmap_block_index == bitmap_block_index
    assert summary.checks_total == 2
    assert summary.checks_failed == 0
    assert summary.used_non_checksummed_sector_nrs_by_track == {used_track: frozenset((used_sector,))}


def test_merge_vbs_to_adf_reports_used_non_checksummed_sectors(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    def _u32_at(data: bytearray, offset: int, value: int) -> None:
        data[offset : offset + 4] = struct.pack(">I", value & 0xFFFFFFFF)

    def _checksummed_root_block(bitmap_block_index: int) -> bytes:
        raw = bytearray(512)
        _u32_at(raw, 0, 2)
        raw[508:512] = struct.pack(">i", 1)
        raw[312:316] = struct.pack(">i", -1)
        _u32_at(raw, 316, bitmap_block_index)
        _u32_at(raw, 20, 0)
        total = 0
        for index in range(0, 512, 4):
            if index == 20:
                continue
            total = (total + struct.unpack(">I", raw[index : index + 4])[0]) & 0xFFFFFFFF
        _u32_at(raw, 20, (-total) & 0xFFFFFFFF)
        return bytes(raw)

    def _checksummed_bitmap_block(*, used_blocks: tuple[int, ...]) -> bytes:
        raw = bytearray(512)
        for index in range(4, 512, 4):
            _u32_at(raw, index, 0xFFFFFFFF)
        for block_index in used_blocks:
            relative_block_index = block_index - 2
            word_offset = 4 + (relative_block_index // 32) * 4
            word = struct.unpack(">I", raw[word_offset : word_offset + 4])[0]
            word &= ~(1 << (relative_block_index % 32))
            _u32_at(raw, word_offset, word)
        _u32_at(raw, 0, 0)
        total = 0
        for index in range(4, 512, 4):
            total = (total + struct.unpack(">I", raw[index : index + 4])[0]) & 0xFFFFFFFF
        _u32_at(raw, 0, (-total) & 0xFFFFFFFF)
        return bytes(raw)

    root_block_index = DOS_ROOT_BLOCK_INDEX
    bitmap_block_index = root_block_index + 1
    used_raw_block_index = 66
    root_track, root_sector = divmod(root_block_index, SECTORS_PER_TRACK)
    bitmap_track, bitmap_sector = divmod(bitmap_block_index, SECTORS_PER_TRACK)
    used_track, used_sector = divmod(used_raw_block_index, SECTORS_PER_TRACK)

    root_track_result = SimpleNamespace(
        group_key=root_track,
        track_nr=root_track,
        raw_track=b"\x00" * (94 * 128 + 4),
        present_block_count=94,
        missing_block_count=0,
        selected_bad_checksum=0,
        selected_sum_checksum=0,
        selected_crc8_checksum=0,
        candidate_count=94,
        sectors=tuple(
            DecodedSector(
                sector_nr=index,
                track_nr=root_track,
                payload=(
                    _checksummed_root_block(bitmap_block_index)
                    if index == root_sector
                    else _checksummed_bitmap_block(
                        used_blocks=(used_raw_block_index, root_block_index, bitmap_block_index)
                    )
                    if index == bitmap_sector
                    else b"\x00" * 512
                ),
                checksum_ok=True,
            )
            for index in range(SECTORS_PER_TRACK)
        ),
        repair_report=None,
    )
    used_track_result = SimpleNamespace(
        group_key=used_track,
        track_nr=used_track,
        raw_track=b"\x00" * (94 * 128 + 4),
        present_block_count=94,
        missing_block_count=0,
        selected_bad_checksum=0,
        selected_sum_checksum=0,
        selected_crc8_checksum=0,
        candidate_count=94,
        sectors=tuple(
            DecodedSector(
                sector_nr=index,
                track_nr=used_track,
                payload=bytes([0x44, 0x6F, 0x57, 0x83]) * 128 if index == used_sector else b"\x00" * 512,
                checksum_ok=True,
            )
            for index in range(SECTORS_PER_TRACK)
        ),
        repair_report=None,
    )

    monkeypatch.setattr(
        vbs_merge,
        "merge_vbs_dumps",
        lambda dumps, **kwargs: (used_track_result, root_track_result),
    )

    _merge_vbs_to_adf(
        (),
        output_path=tmp_path / "ffs-report.adf",
        verify_amiga_dos=True,
        repair=True,
        desperate_repair=False,
        dry_run=True,
        vbs_mode="auto",
        verbose=True,
        _vbs_track_dumps=(),
        _disk_label="Workbench3.0",
    )

    captured = capsys.readouterr().out

    assert "Track 006 (T03.0): Blocks 94/94 | CRC 94/94 | Sectors 11/11" in captured
    assert (
        "\n                   VBS Slots: 94 decoded | AmigaDOS CRC: 0 correct, 0 bad, "
        "1 used without checksum, 10 not checked" in captured
    )
    assert "AmigaDOS Sectors CRC: 2 correct, 0 bad, 1 used without checksum" in captured


def test_summarize_amigados_checks_skips_non_dos_without_valid_rootblock():
    boot0 = bytearray(512)
    boot0[:4] = b"DOS\x01"

    summary = amigados_summary._summarize_amigados_checks(
        {
            0: {0: bytes(boot0), 1: bytes(512)},
        }
    )

    assert summary.disk_detected is False
    assert summary.checks_total == 0
    assert summary.checks_failed == 0
