from __future__ import annotations

import struct

from vbsdecode.amigados_verify import (
    DOS_ROOT_BLOCK_INDEX,
    build_dos_block_usage_map,
    get_root_bitmap_block_index,
    get_root_disk_name,
    is_valid_dos_root_block,
    normalize_disk_label,
    should_verify_bootblock_checksum,
    split_bad_sectors_by_usage,
    verify_bootblock_checksum,
    verify_dos_sector,
    verify_normal_block_checksum,
)


def _u32_at(data: bytearray, offset: int, value: int) -> None:
    data[offset : offset + 4] = struct.pack(">I", value & 0xFFFFFFFF)


def _is_dos_bootblock_signature(block0: bytes) -> bool:
    return len(block0) >= 3 and block0[:3] == b"DOS"


def _refresh_checksum(data: bytearray, *, checksum_offset: int = 20) -> None:
    _u32_at(data, checksum_offset, 0)
    total = 0
    for index in range(0, 512, 4):
        if index == checksum_offset:
            continue
        total = (total + struct.unpack(">I", data[index : index + 4])[0]) & 0xFFFFFFFF
    _u32_at(data, checksum_offset, (-total) & 0xFFFFFFFF)


def _build_valid_bootblock() -> tuple[bytes, bytes]:
    raw = bytearray(1024)
    raw[0:4] = b"DOS\x01"
    _u32_at(raw, 8, 880)

    _u32_at(raw, 4, 0)
    checksum = 0
    for index in range(0, 1024, 4):
        value = struct.unpack(">I", raw[index : index + 4])[0]
        new_checksum = checksum + value
        if new_checksum > 0xFFFFFFFF:
            new_checksum = (new_checksum & 0xFFFFFFFF) + 1
        checksum = new_checksum
    _u32_at(raw, 4, (~checksum) & 0xFFFFFFFF)
    return bytes(raw[:512]), bytes(raw[512:])


def _build_checksummed_block(block_type: int, sec_type: int, *, checksum_offset: int = 20) -> bytes:
    raw = bytearray(512)
    _u32_at(raw, 0, block_type)
    raw[508:512] = struct.pack(">i", sec_type)

    _u32_at(raw, checksum_offset, 0)
    total = 0
    for index in range(0, 512, 4):
        if index == checksum_offset:
            continue
        total = (total + struct.unpack(">I", raw[index : index + 4])[0]) & 0xFFFFFFFF
    _u32_at(raw, checksum_offset, (-total) & 0xFFFFFFFF)
    return bytes(raw)


def _build_root_block(*, bitmap_block_index: int, bm_flag: int = -1, name: bytes = b"") -> bytes:
    raw = bytearray(512)
    _u32_at(raw, 0, 2)
    raw[508:512] = struct.pack(">i", 1)
    raw[312:316] = struct.pack(">i", bm_flag)
    _u32_at(raw, 316, bitmap_block_index)
    raw[432] = min(len(name), 79)
    raw[433 : 433 + raw[432]] = name[: raw[432]]

    _u32_at(raw, 20, 0)
    total = 0
    for index in range(0, 512, 4):
        if index == 20:
            continue
        total = (total + struct.unpack(">I", raw[index : index + 4])[0]) & 0xFFFFFFFF
    _u32_at(raw, 20, (-total) & 0xFFFFFFFF)
    return bytes(raw)


def _build_bitmap_block(*, used_blocks: tuple[int, ...]) -> bytes:
    raw = bytearray(512)
    for index in range(4, 512, 4):
        _u32_at(raw, index, 0xFFFFFFFF)

    for block_index in used_blocks:
        relative_block_index = block_index - 2
        assert relative_block_index >= 0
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


def test_split_bad_sectors_by_usage():
    image = bytearray(901120)
    image[880 * 512 : 881 * 512] = _build_root_block(bitmap_block_index=881)
    image[881 * 512 : 882 * 512] = _build_bitmap_block(used_blocks=(880, 881, 5))
    bad = ((0, 1), (0, 5), (111, 7), (170, 0))
    assert split_bad_sectors_by_usage(image, bad) == (((0, 1), (0, 5), (170, 0)), ((111, 7),))
    assert split_bad_sectors_by_usage(image, bad + ((80, 1),)) == (bad + ((80, 1),), ())
    image[881 * 512] ^= 1
    assert split_bad_sectors_by_usage(image, bad) == (bad, ())


def test_bootblock_signature_and_checksum_roundtrip():
    block0, block1 = _build_valid_bootblock()
    assert _is_dos_bootblock_signature(block0)
    assert verify_bootblock_checksum(block0, block1)


def test_bootblock_checksum_detects_corruption():
    block0, block1 = _build_valid_bootblock()
    broken = bytearray(block1)
    broken[16] ^= 0x5A
    assert not verify_bootblock_checksum(block0, bytes(broken))


def test_bootblock_checksum_skips_placeholder_values():
    raw = bytearray(512)
    raw[:4] = b"DOS\x00"
    assert not should_verify_bootblock_checksum(bytes(raw))

    raw[4:8] = b"DOS\x00"
    assert not should_verify_bootblock_checksum(bytes(raw))

    raw[4:8] = b"DOS\x01"
    assert not should_verify_bootblock_checksum(bytes(raw))

    block0, _block1 = _build_valid_bootblock()
    assert should_verify_bootblock_checksum(block0)


def test_verify_normal_block_checksum_detects_valid_and_invalid():
    block = _build_checksummed_block(2, 1)
    assert verify_normal_block_checksum(block)

    corrupted = bytearray(block)
    corrupted[64] ^= 0x01
    assert not verify_normal_block_checksum(bytes(corrupted))


def test_verify_dos_sector_checks_known_dos_block_types():
    header_block = _build_checksummed_block(2, 1)
    ext_block = _build_checksummed_block(16, -3)
    dircache_block = bytearray(_build_checksummed_block(33, 0))
    _u32_at(dircache_block, 4, 202)
    _u32_at(dircache_block, 8, DOS_ROOT_BLOCK_INDEX)
    _u32_at(dircache_block, 12, 0)
    _u32_at(dircache_block, 16, 0)
    _refresh_checksum(dircache_block)

    ofs_data = bytearray(_build_checksummed_block(8, 0))
    _u32_at(ofs_data, 4, DOS_ROOT_BLOCK_INDEX)
    _u32_at(ofs_data, 8, 1)
    _u32_at(ofs_data, 12, 488)
    _u32_at(ofs_data, 16, 0)
    _refresh_checksum(ofs_data)

    assert verify_dos_sector(200, header_block).checked
    assert verify_dos_sector(201, ext_block).checked
    assert verify_dos_sector(202, bytes(dircache_block)).checked
    assert verify_dos_sector(203, bytes(ofs_data)).checked


def test_verify_dos_sector_skips_implausible_data_and_dircache_payloads():
    accidental_ofs_data = bytearray(512)
    _u32_at(accidental_ofs_data, 0, 8)
    _u32_at(accidental_ofs_data, 4, 0xAAAAAAAE)
    _u32_at(accidental_ofs_data, 12, 16)
    assert not verify_dos_sector(279, bytes(accidental_ofs_data)).checked

    accidental_dircache = bytearray(512)
    _u32_at(accidental_dircache, 0, 33)
    _u32_at(accidental_dircache, 4, 0x80000038)
    _u32_at(accidental_dircache, 8, 0x1FFFFFF8)
    assert not verify_dos_sector(1678, bytes(accidental_dircache)).checked


def test_verify_dos_sector_skips_unknown_and_boot_blocks():
    unknown = bytes(512)
    assert not verify_dos_sector(0, unknown).checked
    assert not verify_dos_sector(1, unknown).checked
    assert not verify_dos_sector(123, unknown).checked


def test_is_valid_dos_root_block_requires_root_index_type_and_checksum():
    root_block = _build_checksummed_block(2, 1)
    assert is_valid_dos_root_block(DOS_ROOT_BLOCK_INDEX, root_block)

    wrong_type = _build_checksummed_block(2, 2)
    assert not is_valid_dos_root_block(DOS_ROOT_BLOCK_INDEX, wrong_type)

    corrupted = bytearray(root_block)
    corrupted[32] ^= 0x01
    assert not is_valid_dos_root_block(DOS_ROOT_BLOCK_INDEX, bytes(corrupted))
    assert not is_valid_dos_root_block(DOS_ROOT_BLOCK_INDEX - 1, root_block)


def test_bitmap_usage_map_requires_valid_root_flag_and_bitmap_checksum():
    root_block = _build_root_block(bitmap_block_index=DOS_ROOT_BLOCK_INDEX + 1)
    assert get_root_bitmap_block_index(root_block) == DOS_ROOT_BLOCK_INDEX + 1

    bitmap_block = _build_bitmap_block(used_blocks=(66, DOS_ROOT_BLOCK_INDEX, DOS_ROOT_BLOCK_INDEX + 1))
    usage_map = build_dos_block_usage_map(bitmap_block)

    assert usage_map is not None
    assert usage_map[66] is True
    assert usage_map[178] is False

    invalid_flag_root = _build_root_block(bitmap_block_index=DOS_ROOT_BLOCK_INDEX + 1, bm_flag=0)
    assert get_root_bitmap_block_index(invalid_flag_root) is None

    corrupted_bitmap = bytearray(bitmap_block)
    corrupted_bitmap[12] ^= 0x01
    assert build_dos_block_usage_map(bytes(corrupted_bitmap)) is None


def test_normalize_disk_label_uses_unknown_for_blank_or_non_printable_names():
    assert normalize_disk_label("  ") == "Unknown"
    assert normalize_disk_label("Foo\tBar") == "Unknown"
    assert normalize_disk_label(" unknown ") == "Unknown"
    assert normalize_disk_label("  Workbench 3.1  ") == "Workbench 3.1"


def test_get_root_disk_name_returns_printable_volume_name():
    root_block = _build_root_block(bitmap_block_index=DOS_ROOT_BLOCK_INDEX + 1, name=b"Workbench")

    assert get_root_disk_name(root_block) == "Workbench"


def test_get_root_disk_name_rejects_blank_or_non_printable_volume_name():
    blank_root = _build_root_block(bitmap_block_index=DOS_ROOT_BLOCK_INDEX + 1, name=b"   ")
    broken_root = _build_root_block(bitmap_block_index=DOS_ROOT_BLOCK_INDEX + 1, name=b"A\tB")

    assert get_root_disk_name(blank_root) is None
    assert get_root_disk_name(broken_root) is None
