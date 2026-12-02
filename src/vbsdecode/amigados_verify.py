from __future__ import annotations

from dataclasses import dataclass

SECTOR_SIZE = 512
_U32_MASK = 0xFFFFFFFF
_KNOWN_HEADER_SEC_TYPES = {1, 2, 3, 4, -3, -4}
DOS_ROOT_BLOCK_INDEX = 80 * 11
DOS_BLOCK_COUNT = 160 * 11
UNKNOWN_DISK_LABEL = "Unknown"
_BOOTBLOCK_CHECKSUM_SKIP_VALUES = {
    0x00000000,
    0x444F5300,
    0x444F5301,
}
_ROOT_BM_FLAG_OFFSET = SECTOR_SIZE - 200
_ROOT_BM_PAGES_OFFSET = SECTOR_SIZE - 196
_ROOT_NAME_OFFSET = 432
_VALID_BITMAP_FLAG = -1
_NO_BLOCK = 0xFFFFFFFF


@dataclass(frozen=True)
class DosSectorVerification:
    checked: bool
    checksum_ok: bool
    kind: str = ""


def _u32be(data: bytes, offset: int) -> int:
    return int.from_bytes(data[offset : offset + 4], "big", signed=False)


def _s32be(data: bytes, offset: int) -> int:
    return int.from_bytes(data[offset : offset + 4], "big", signed=True)


def normalize_disk_label(label: str | None) -> str:
    if not isinstance(label, str):
        return UNKNOWN_DISK_LABEL
    if not label.isprintable():
        return UNKNOWN_DISK_LABEL

    normalized = " ".join(label.split())
    if not normalized:
        return UNKNOWN_DISK_LABEL
    if normalized.lower() == "unknown":
        return UNKNOWN_DISK_LABEL
    return normalized


def should_verify_bootblock_checksum(block0: bytes) -> bool:
    if len(block0) != SECTOR_SIZE:
        return False
    return _u32be(block0, 4) not in _BOOTBLOCK_CHECKSUM_SKIP_VALUES


def verify_bootblock_checksum(block0: bytes, block1: bytes) -> bool:
    if len(block0) != SECTOR_SIZE or len(block1) != SECTOR_SIZE:
        return False

    raw = bytearray(block0 + block1)
    stored = _u32be(raw, 4)
    raw[4:8] = b"\x00\x00\x00\x00"

    checksum = 0
    for offset in range(0, len(raw), 4):
        value = _u32be(raw, offset)
        new_checksum = checksum + value
        if new_checksum > _U32_MASK:
            new_checksum = (new_checksum & _U32_MASK) + 1
        checksum = new_checksum

    computed = (~checksum) & _U32_MASK
    return computed == stored


def verify_normal_block_checksum(block: bytes, checksum_offset: int = 20) -> bool:
    if len(block) != SECTOR_SIZE:
        return False
    if checksum_offset < 0 or checksum_offset + 4 > SECTOR_SIZE:
        return False

    stored = _u32be(block, checksum_offset)
    total = 0
    for offset in range(0, SECTOR_SIZE, 4):
        if offset == checksum_offset:
            continue
        total = (total + _u32be(block, offset)) & _U32_MASK
    computed = (-total) & _U32_MASK
    return computed == stored


def _is_valid_file_block_index(block_index: int) -> bool:
    return 2 <= block_index < DOS_BLOCK_COUNT


def _is_valid_optional_file_block_index(block_index: int) -> bool:
    return block_index == 0 or block_index == _NO_BLOCK or _is_valid_file_block_index(block_index)


def _is_plausible_ofs_data_block(payload: bytes) -> bool:
    header_key = _u32be(payload, 4)
    sequence_number = _u32be(payload, 8)
    data_size = _u32be(payload, 12)
    next_data = _u32be(payload, 16)

    return (
        _is_valid_file_block_index(header_key)
        and sequence_number > 0
        and data_size <= SECTOR_SIZE - 24
        and _is_valid_optional_file_block_index(next_data)
    )


def _is_plausible_dircache_block(block_index: int, payload: bytes) -> bool:
    own_key = _u32be(payload, 4)
    parent = _u32be(payload, 8)
    record_count = _u32be(payload, 12)
    next_cache = _u32be(payload, 16)

    return (
        own_key == block_index
        and _is_valid_file_block_index(parent)
        and record_count <= 64
        and _is_valid_optional_file_block_index(next_cache)
    )


def is_valid_dos_root_block(block_index: int, payload: bytes) -> bool:
    if block_index != DOS_ROOT_BLOCK_INDEX:
        return False
    if len(payload) != SECTOR_SIZE:
        return False
    if _u32be(payload, 0) != 2:
        return False
    if _s32be(payload, SECTOR_SIZE - 4) != 1:
        return False
    return verify_normal_block_checksum(payload)


def get_root_bitmap_block_index(root_payload: bytes) -> int | None:
    if len(root_payload) != SECTOR_SIZE:
        return None
    if _s32be(root_payload, _ROOT_BM_FLAG_OFFSET) != _VALID_BITMAP_FLAG:
        return None

    bitmap_block_index = _u32be(root_payload, _ROOT_BM_PAGES_OFFSET)
    if bitmap_block_index <= 0 or bitmap_block_index >= DOS_BLOCK_COUNT:
        return None
    return bitmap_block_index


def get_root_disk_name(root_payload: bytes) -> str | None:
    if not is_valid_dos_root_block(DOS_ROOT_BLOCK_INDEX, root_payload):
        return None
    if len(root_payload) <= _ROOT_NAME_OFFSET:
        return None

    name_length = root_payload[_ROOT_NAME_OFFSET]
    if name_length <= 0:
        return None

    name_start = _ROOT_NAME_OFFSET + 1
    name_end = name_start + name_length
    if name_end > len(root_payload):
        return None

    label = normalize_disk_label(root_payload[name_start:name_end].decode("latin-1", errors="ignore"))
    if label == UNKNOWN_DISK_LABEL:
        return None
    return label


def build_dos_block_usage_map(bitmap_payload: bytes, *, total_blocks: int = DOS_BLOCK_COUNT) -> dict[int, bool] | None:
    if len(bitmap_payload) != SECTOR_SIZE:
        return None
    if total_blocks <= 2:
        return {}
    if not verify_normal_block_checksum(bitmap_payload, checksum_offset=0):
        return None

    tracked_blocks = min(total_blocks, 2 + (SECTOR_SIZE - 4) * 8)
    block_usage: dict[int, bool] = {}
    for block_index in range(2, tracked_blocks):
        relative_block_index = block_index - 2
        word_offset = 4 + (relative_block_index // 32) * 4
        bitmap_word = _u32be(bitmap_payload, word_offset)
        bit_mask = 1 << (relative_block_index % 32)
        is_free = bool(bitmap_word & bit_mask)
        block_usage[block_index] = not is_free
    return block_usage


def split_bad_sectors_by_usage(
    adf_data: bytes | bytearray, bad_sectors: tuple[tuple[int, int], ...]
) -> tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]:
    from .constants import SECTORS_PER_TRACK

    if not bad_sectors:
        return (), ()
    bad_blocks = {track * SECTORS_PER_TRACK + sector for track, sector in bad_sectors}
    root_payload = adf_data[DOS_ROOT_BLOCK_INDEX * SECTOR_SIZE : (DOS_ROOT_BLOCK_INDEX + 1) * SECTOR_SIZE]
    if DOS_ROOT_BLOCK_INDEX in bad_blocks or not is_valid_dos_root_block(DOS_ROOT_BLOCK_INDEX, root_payload):
        return bad_sectors, ()
    bitmap_index = get_root_bitmap_block_index(root_payload)
    if bitmap_index is None or bitmap_index in bad_blocks:
        return bad_sectors, ()
    bitmap_payload = adf_data[bitmap_index * SECTOR_SIZE : (bitmap_index + 1) * SECTOR_SIZE]
    usage = build_dos_block_usage_map(bitmap_payload)
    if usage is None:
        return bad_sectors, ()
    unused = tuple(
        item
        for item in bad_sectors
        if item[0] * SECTORS_PER_TRACK + item[1] not in (DOS_ROOT_BLOCK_INDEX, bitmap_index)
        and usage.get(item[0] * SECTORS_PER_TRACK + item[1]) is False
    )
    unused_set = set(unused)
    return tuple(item for item in bad_sectors if item not in unused_set), unused


def verify_dos_sector(block_index: int, payload: bytes) -> DosSectorVerification:
    if len(payload) != SECTOR_SIZE:
        return DosSectorVerification(checked=False, checksum_ok=False)

    if block_index in (0, 1):
        return DosSectorVerification(checked=False, checksum_ok=False)

    block_type = _u32be(payload, 0)
    if block_type == 2:
        sec_type = _s32be(payload, SECTOR_SIZE - 4)
        if sec_type not in _KNOWN_HEADER_SEC_TYPES:
            return DosSectorVerification(checked=False, checksum_ok=False)
        return DosSectorVerification(checked=True, checksum_ok=verify_normal_block_checksum(payload), kind="header")

    if block_type == 16:
        sec_type = _s32be(payload, SECTOR_SIZE - 4)
        if sec_type != -3:
            return DosSectorVerification(checked=False, checksum_ok=False)
        return DosSectorVerification(checked=True, checksum_ok=verify_normal_block_checksum(payload), kind="list")

    if block_type == 33:
        if not _is_plausible_dircache_block(block_index, payload):
            return DosSectorVerification(checked=False, checksum_ok=False)
        return DosSectorVerification(checked=True, checksum_ok=verify_normal_block_checksum(payload), kind="dircache")

    if block_type == 8:
        if not _is_plausible_ofs_data_block(payload):
            return DosSectorVerification(checked=False, checksum_ok=False)
        return DosSectorVerification(checked=True, checksum_ok=verify_normal_block_checksum(payload), kind="ofs-data")

    return DosSectorVerification(checked=False, checksum_ok=False)
