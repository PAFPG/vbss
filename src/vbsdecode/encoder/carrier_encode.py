from __future__ import annotations

import numpy as np

from ..block_decode import EVEN8_PATTERNS, EVEN9_PATTERNS, ODD8_PATTERNS
from ..constants import BLOCK_HEIGHT, HEADERSYNC0
from ..tables import load_tables


def encode_even8(value: int) -> bytes:
    if not 0 <= value <= 0xFF:
        raise ValueError(f"even8 value out of range: {value}")
    return EVEN8_PATTERNS[value]


def encode_odd8(value: int) -> bytes:
    if not 0 <= value <= 0xFF:
        raise ValueError(f"odd8 value out of range: {value}")
    return ODD8_PATTERNS[value]


def encode_even9(value: int) -> bytes:
    if not 0 <= value <= 0x1FF:
        raise ValueError(f"even9 value out of range: {value}")
    return EVEN9_PATTERNS[value]


def _compute_sum_checksum(block_number: int, data: bytes) -> int:
    return ((block_number >> 8) + (block_number & 0xFF) + sum(data)) & 0xFF


def _compute_crc8_checksum(block_number: int, data: bytes) -> int:
    crctab8 = load_tables()["crctab8"]
    crc = crctab8[(block_number >> 8) & 0xFF]
    crc = crctab8[crc ^ (block_number & 0xFF)]
    for byte in data:
        crc = crctab8[crc ^ byte]
    return crc


def compute_block_checksum(block_number: int, data: bytes, mode: str = "sum") -> int:
    if not 0 <= block_number <= 0xFFFF:
        raise ValueError(f"block_number out of range: {block_number}")
    if len(data) != 64:
        raise ValueError(f"expected 64 data bytes, got {len(data)}")
    if mode == "sum":
        return _compute_sum_checksum(block_number, data)
    if mode == "crc8":
        return _compute_crc8_checksum(block_number, data)
    raise ValueError(f"unsupported checksum mode: {mode}")


def encode_block_header_row(
    block_number: int,
    data: bytes,
    *,
    header_sync: int = HEADERSYNC0,
    checksum: int | None = None,
    checksum_mode: str = "sum",
) -> bytes:
    if checksum is None:
        checksum = compute_block_checksum(block_number, data, mode=checksum_mode)
    block_high = (block_number >> 8) & 0xFF
    block_low = block_number & 0xFF
    return b"".join(
        (
            encode_even9(header_sync),
            encode_odd8(checksum),
            encode_even8(block_high),
            encode_odd8(block_low),
        )
    )


def encode_data_row(row_bytes: bytes) -> bytes:
    if len(row_bytes) != 4:
        raise ValueError(f"expected 4 row bytes, got {len(row_bytes)}")
    return b"".join(
        (
            encode_even8(row_bytes[0]),
            encode_odd8(row_bytes[1]),
            encode_even8(row_bytes[2]),
            encode_odd8(row_bytes[3]),
        )
    )


def encode_block(
    block_number: int,
    data: bytes,
    *,
    header_sync: int = HEADERSYNC0,
    checksum: int | None = None,
    checksum_mode: str = "sum",
) -> np.ndarray:
    if len(data) != 64:
        raise ValueError(f"expected 64 data bytes, got {len(data)}")

    rows = [
        np.frombuffer(
            encode_block_header_row(
                block_number,
                data,
                header_sync=header_sync,
                checksum=checksum,
                checksum_mode=checksum_mode,
            ),
            dtype=np.uint8,
        )
    ]
    for row_index in range(BLOCK_HEIGHT - 1):
        start = row_index * 4
        rows.append(np.frombuffer(encode_data_row(data[start : start + 4]), dtype=np.uint8))
    return np.stack(rows, axis=0)
