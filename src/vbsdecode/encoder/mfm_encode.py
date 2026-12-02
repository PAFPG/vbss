from __future__ import annotations

from ..constants import BLOCKS_PER_TRACK, SECTOR_SIZE, SECTORS_PER_TRACK
from ..floppy_restore import WORDS_PER_BLOCK, build_decodetab

ADF_TRACK_SIZE = SECTORS_PER_TRACK * 512
_RAW_TRACK_PREFIX_SIZE = SECTORS_PER_TRACK * SECTOR_SIZE
_RAW_TRACK_FILLER_SIZE = BLOCKS_PER_TRACK * WORDS_PER_BLOCK * 2 - _RAW_TRACK_PREFIX_SIZE
_RAW_TRACK_SIZE = BLOCKS_PER_TRACK * WORDS_PER_BLOCK * 2 + 4
_SYNC_PLACEHOLDER = b"\xaa\xaa\xaa\xaa"


def _encode_odd_even_long(value: int) -> tuple[bytes, bytes]:
    odd = ((value >> 1) & 0x55555555).to_bytes(4, "big")
    even = (value & 0x55555555).to_bytes(4, "big")
    return odd, even


def _encode_label(label: bytes) -> tuple[bytes, bytes]:
    if len(label) != 16:
        raise ValueError(f"expected 16 label bytes, got {len(label)}")
    odd_parts: list[bytes] = []
    even_parts: list[bytes] = []
    for offset in range(0, len(label), 4):
        odd, even = _encode_odd_even_long(int.from_bytes(label[offset : offset + 4], "big"))
        odd_parts.append(odd)
        even_parts.append(even)
    return b"".join(odd_parts), b"".join(even_parts)


def _data_checksum_and_streams(payload: bytes) -> tuple[int, bytes, bytes]:
    if len(payload) != 512:
        raise ValueError(f"expected 512 payload bytes, got {len(payload)}")

    checksum = 0
    odd_parts: list[bytes] = []
    even_parts: list[bytes] = []
    for offset in range(0, len(payload), 4):
        value = int.from_bytes(payload[offset : offset + 4], "big")
        odd_value = (value >> 1) & 0x55555555
        even_value = value & 0x55555555
        checksum ^= odd_value ^ even_value
        odd_parts.append(odd_value.to_bytes(4, "big"))
        even_parts.append(even_value.to_bytes(4, "big"))
    return checksum & 0x55555555, b"".join(odd_parts), b"".join(even_parts)


def _header_checksum(info_odd: bytes, info_even: bytes, label_odd: bytes, label_even: bytes) -> int:
    checksum = 0
    header = info_odd + info_even + label_odd + label_even
    for offset in range(0, len(header), 4):
        checksum ^= int.from_bytes(header[offset : offset + 4], "big")
    return checksum & 0x55555555


def format_amiga_sector(
    track_nr: int,
    sector_nr: int,
    payload: bytes,
    *,
    label: bytes | None = None,
) -> bytes:
    if not 0 <= track_nr <= 0xFF:
        raise ValueError(f"track_nr out of range: {track_nr}")
    if not 0 <= sector_nr < SECTORS_PER_TRACK:
        raise ValueError(f"sector_nr out of range: {sector_nr}")
    if len(payload) != 512:
        raise ValueError(f"expected 512 payload bytes, got {len(payload)}")

    sector_label = b"\x00" * 16 if label is None else label
    info = (0xFF << 24) | (track_nr << 16) | (sector_nr << 8) | (SECTORS_PER_TRACK - 1 - sector_nr)
    info_odd, info_even = _encode_odd_even_long(info)
    label_odd, label_even = _encode_label(sector_label)
    header_ck_odd, header_ck_even = _encode_odd_even_long(_header_checksum(info_odd, info_even, label_odd, label_even))
    data_checksum, data_odd, data_even = _data_checksum_and_streams(payload)
    data_ck_odd, data_ck_even = _encode_odd_even_long(data_checksum)

    sector = (
        _SYNC_PLACEHOLDER
        + info_odd
        + info_even
        + label_odd
        + label_even
        + header_ck_odd
        + header_ck_even
        + data_ck_odd
        + data_ck_even
        + data_odd
        + data_even
    )
    if len(sector) > SECTOR_SIZE:
        raise ValueError(f"formatted sector exceeds {SECTOR_SIZE} bytes")
    return sector + (b"\x00" * (SECTOR_SIZE - len(sector)))


def encode_track_to_raw_track(adf_track_bytes: bytes, track_nr: int) -> bytes:
    if len(adf_track_bytes) != ADF_TRACK_SIZE:
        raise ValueError(f"expected {ADF_TRACK_SIZE} track bytes, got {len(adf_track_bytes)}")

    sectors = [
        format_amiga_sector(track_nr, sector_nr, adf_track_bytes[sector_nr * 512 : (sector_nr + 1) * 512])
        for sector_nr in range(SECTORS_PER_TRACK)
    ]
    raw_prefix = b"".join(sectors)
    return raw_prefix + raw_prefix[: _RAW_TRACK_FILLER_SIZE + 4]


def _collapse_raw_words_to_vbs_bytes(raw_track: bytes) -> bytes:
    if len(raw_track) < BLOCKS_PER_TRACK * WORDS_PER_BLOCK * 2:
        raise ValueError("raw_track is too short to collapse into VBS bytes")
    decodetab = build_decodetab()
    collapsed = bytearray()
    for offset in range(0, BLOCKS_PER_TRACK * WORDS_PER_BLOCK * 2, 2):
        word = int.from_bytes(raw_track[offset : offset + 2], "big")
        collapsed.append(decodetab[word])
    return bytes(collapsed)


def encode_track(adf_track_bytes: bytes, track_nr: int) -> tuple[bytes, ...]:
    raw_track = encode_track_to_raw_track(adf_track_bytes, track_nr)
    collapsed = _collapse_raw_words_to_vbs_bytes(raw_track)
    return tuple(collapsed[offset : offset + WORDS_PER_BLOCK] for offset in range(0, len(collapsed), WORDS_PER_BLOCK))
