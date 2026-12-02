from __future__ import annotations

from vbsdecode.block_decode import DecodedBlock, MatchResult
from vbsdecode.constants import HEADERSYNC0, SECTOR_SIZE, SECTORS_PER_TRACK
from vbsdecode.encoder.mfm_encode import ADF_TRACK_SIZE, encode_track, encode_track_to_raw_track, format_amiga_sector
from vbsdecode.floppy_restore import decode_sector_payload, decode_track_sectors


def _block_from_encoded_bytes(block_number: int, data: bytes) -> DecodedBlock:
    checksum = ((block_number >> 8) + (block_number & 0xFF) + sum(data)) & 0xFF
    return DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 0),
        checksum=MatchResult(checksum, 0),
        block_high=MatchResult((block_number >> 8) & 0xFF, 0),
        block_low=MatchResult(block_number & 0xFF, 0),
        data=data,
    )


def test_format_amiga_sector_round_trip():
    payload = bytes((index * 29 + 7) & 0xFF for index in range(512))
    sector = format_amiga_sector(9, 4, payload)
    decoded = decode_sector_payload(sector.replace(b"\xaa\xaa\xaa\xaa", b"\x44\x89\x44\x89", 1))

    assert decoded.track_nr == 9
    assert decoded.sector_nr == 4
    assert decoded.payload == payload
    assert decoded.checksum_ok is True


def test_encode_track_to_raw_track_round_trip():
    track_nr = 12
    track_bytes = bytes((index * 11 + 3) & 0xFF for index in range(ADF_TRACK_SIZE))
    raw_track = encode_track_to_raw_track(track_bytes, track_nr)
    sectors = decode_track_sectors(raw_track)

    assert len(sectors) == SECTORS_PER_TRACK
    assert all(sector.checksum_ok for sector in sectors)
    assert b"".join(sector.payload for sector in sectors) == track_bytes
    assert all(sector.track_nr == track_nr for sector in sectors)


def test_encode_track_returns_94_vbs_blocks_that_decode_back():
    track_nr = 31
    track_bytes = bytes((index * 17 + 5) & 0xFF for index in range(ADF_TRACK_SIZE))
    encoded_blocks = encode_track(track_bytes, track_nr)

    assert len(encoded_blocks) == 94
    assert all(len(block) == 64 for block in encoded_blocks)

    from vbsdecode.floppy_restore import assemble_track_from_blocks

    decoded_blocks = tuple(
        _block_from_encoded_bytes(block_number, block_bytes) for block_number, block_bytes in enumerate(encoded_blocks)
    )
    raw_track = assemble_track_from_blocks(decoded_blocks).raw_track
    sectors = decode_track_sectors(raw_track)

    assert all(sector.checksum_ok for sector in sectors)
    assert b"".join(sector.payload for sector in sectors) == track_bytes


def test_encode_track_tail_wraps_to_beginning_instead_of_ff_padding():
    track_bytes = bytes((index * 17 + 5) & 0xFF for index in range(ADF_TRACK_SIZE))
    raw_track = encode_track_to_raw_track(track_bytes, 31)
    sector_data_size = SECTORS_PER_TRACK * SECTOR_SIZE

    assert len(raw_track) == 94 * 128 + 4
    assert raw_track[sector_data_size:] == raw_track[:68]
    encoded_blocks = encode_track(track_bytes, 31)
    assert encoded_blocks[93][-32:] == encoded_blocks[0][:32]
    assert encoded_blocks[93][-32:] != b"\xff" * 32
