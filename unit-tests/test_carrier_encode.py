from __future__ import annotations

import pytest

from vbsdecode.block_decode import decode_block, set_active_checksum_mode
from vbsdecode.constants import HEADERSYNC0, HEADERSYNC1
from vbsdecode.encoder.carrier_encode import (
    compute_block_checksum,
    encode_block,
    encode_even8,
    encode_even9,
    encode_odd8,
)


def test_encode_even8_matches_decoder_table_shape():
    assert len(encode_even8(0xA5)) == 10


def test_encode_odd8_matches_decoder_table_shape():
    assert len(encode_odd8(0xA5)) == 12


def test_encode_even9_matches_decoder_table_shape():
    assert len(encode_even9(0x155)) == 10


@pytest.mark.parametrize("header_sync", [HEADERSYNC0, HEADERSYNC1])
def test_encode_block_round_trip_sum_checksum(header_sync: int):
    data = bytes((index * 37 + 11) & 0xFF for index in range(64))
    encoded = encode_block(37, data, header_sync=header_sync)
    decoded = decode_block(encoded)

    assert decoded.header_sync.value == header_sync
    assert decoded.block_number == 37
    assert decoded.data == data
    assert decoded.checksum.value == compute_block_checksum(37, data, mode="sum")
    assert decoded.checksum_matches is True


def test_encode_block_round_trip_crc8_checksum():
    data = bytes((255 - index * 3) & 0xFF for index in range(64))
    encoded = encode_block(0x0123, data, checksum_mode="crc8")
    decoded = decode_block(encoded)

    assert decoded.block_number == 0x0123
    assert decoded.data == data
    assert decoded.checksum.value == compute_block_checksum(0x0123, data, mode="crc8")

    set_active_checksum_mode("crc8")
    try:
        assert decoded.normalized_checksum_matches is True
    finally:
        set_active_checksum_mode("auto")


def test_encode_block_rejects_wrong_data_length():
    with pytest.raises(ValueError, match="expected 64 data bytes"):
        encode_block(0, bytes(63))
