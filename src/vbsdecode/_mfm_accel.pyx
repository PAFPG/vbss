# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""
Cython-accelerated MFM decode hot paths for VBS floppy restore.

Two functions:
  - decode_block_into_track: writes 64 encoded bytes as 128 MFM bytes into raw_track
  - decode_sector_payload_fast: decodes one 0x440-byte Amiga MFM sector
"""

from libc.string cimport memcpy
from libc.stdint cimport uint8_t, uint16_t, uint32_t

DEF BLOCKS_PER_TRACK = 94

# MFM encode lookup — 256 entries, each a uint16.
# Compiled from VBS 3.2 floppyencode incbin table.
cdef unsigned short _FLOPPYENCODE[256]
_FLOPPYENCODE[:] = [
    0xaaaa,0xaaa9,0xa92a,0xa929,0xaaa4,0xaaa5,0xa924,0xa925,
    0xa4aa,0xa4a9,0xa52a,0xa529,0xa4a4,0xa4a5,0xa524,0xa525,
    0xaa92,0xaa91,0xa912,0xa911,0xaa94,0xaa95,0xa914,0xa915,
    0xa492,0xa491,0xa512,0xa511,0xa494,0xa495,0xa514,0xa515,
    0x92aa,0x92a9,0x912a,0x9129,0x92a4,0x92a5,0x9124,0x9125,
    0x94aa,0x94a9,0x952a,0x9529,0x94a4,0x94a5,0x9524,0x9525,
    0x9292,0x9291,0x9112,0x9111,0x9294,0x9295,0x9114,0x9115,
    0x9492,0x9491,0x9512,0x9511,0x9494,0x9495,0x9514,0x9515,
    0xaa4a,0xaa49,0xa94a,0xa949,0xaa44,0xaa45,0xa944,0xa945,
    0xa44a,0xa449,0xa54a,0xa549,0xa444,0xa445,0xa544,0xa545,
    0xaa52,0xaa51,0xa952,0xa951,0xaa54,0xaa55,0xa954,0xa955,
    0xa452,0xa451,0xa552,0xa551,0xa454,0xa455,0xa554,0xa555,
    0x924a,0x9249,0x914a,0x9149,0x9244,0x9245,0x9144,0x9145,
    0x944a,0x9449,0x954a,0x9549,0x9444,0x9445,0x9544,0x9545,
    0x9252,0x9251,0x9152,0x9151,0x9254,0x9255,0x9154,0x9155,
    0x9452,0x9451,0x9552,0x9551,0x9454,0x9455,0x9554,0x9555,
    0x4aaa,0x4aa9,0x492a,0x4929,0x4aa4,0x4aa5,0x4924,0x4925,
    0x44aa,0x44a9,0x452a,0x4529,0x44a4,0x44a5,0x4524,0x4525,
    0x4a92,0x4a91,0x4912,0x4911,0x4a94,0x4a95,0x4914,0x4915,
    0x4492,0x4491,0x4512,0x4511,0x4494,0x4495,0x4514,0x4515,
    0x52aa,0x52a9,0x512a,0x5129,0x52a4,0x52a5,0x5124,0x5125,
    0x54aa,0x54a9,0x552a,0x5529,0x54a4,0x54a5,0x5524,0x5525,
    0x5292,0x5291,0x5112,0x5111,0x5294,0x5295,0x5114,0x5115,
    0x5492,0x5491,0x5512,0x5511,0x5494,0x5495,0x5514,0x5515,
    0x4a4a,0x4a49,0x494a,0x4949,0x4a44,0x4a45,0x4944,0x4945,
    0x444a,0x4449,0x454a,0x4549,0x4444,0x4445,0x4544,0x4545,
    0x4a52,0x4a51,0x4952,0x4951,0x4a54,0x4a55,0x4954,0x4955,
    0x4452,0x4451,0x4552,0x4551,0x4454,0x4455,0x4554,0x4555,
    0x524a,0x5249,0x514a,0x5149,0x5244,0x5245,0x5144,0x5145,
    0x544a,0x5449,0x554a,0x5549,0x5444,0x5445,0x5544,0x5545,
    0x5252,0x5251,0x5152,0x5151,0x5254,0x5255,0x5154,0x5155,
    0x5452,0x5451,0x5552,0x5551,0x5454,0x5455,0x5554,0x5555,
]

# ---------------------------------------------------------------------------
# decode_block_into_track
# ---------------------------------------------------------------------------

def decode_block_into_track(
    unsigned char[:] raw_track,
    const unsigned char[:] encoded_bytes,
    int block_number,
) -> bint:
    """Write 64 encoded bytes as 128 MFM bytes into raw_track.

    Returns True on success, False if block_number is out of range.
    """
    cdef int offset, index, word_offset
    cdef unsigned short previous_word, decoded_mask, word
    cdef unsigned char encoded_byte
    cdef unsigned char* track_ptr
    cdef int n_encoded = encoded_bytes.shape[0]

    if block_number < 0 or block_number >= BLOCKS_PER_TRACK:
        return False

    if n_encoded != 64:
        raise ValueError(f"expected 64 encoded bytes, got {n_encoded}")

    offset = block_number * 128  # BYTES_PER_BLOCK

    if raw_track.shape[0] < offset + 128:
        return False

    previous_word = 0xFFFF
    track_ptr = &raw_track[0]

    for index in range(64):
        encoded_byte = encoded_bytes[index]
        decoded_mask = _FLOPPYENCODE[encoded_byte]
        word = previous_word & decoded_mask
        word_offset = offset + index * 2
        # big-endian write
        track_ptr[word_offset] = <unsigned char>(word >> 8)
        track_ptr[word_offset + 1] = <unsigned char>(word & 0xFF)
        if encoded_byte & 0x01:
            previous_word = 0x7FFF
        else:
            previous_word = 0xFFFF

    return True


# ---------------------------------------------------------------------------
# decode_sector_payload_fast
# ---------------------------------------------------------------------------

def decode_sector_payload_fast(const unsigned char[:] raw_sector) -> tuple:
    """Decode one Amiga MFM sector (0x440 bytes).

    Returns (sector_nr, track_nr, payload_bytes, checksum_ok).
    """
    cdef unsigned int info_odd, info_even, info
    cdef int track_nr, sector_nr
    cdef unsigned int stored_odd, stored_even, stored_data_checksum
    cdef unsigned int odd_lw, even_lw, actual_data_checksum, val
    cdef int index, i4
    cdef bytearray payload = bytearray(512)
    cdef unsigned char[:] payload_view = payload
    cdef unsigned char* payload_ptr = &payload_view[0]
    cdef const unsigned char* src = &raw_sector[0]

    if raw_sector.shape[0] < 0x440:
        raise ValueError(f"expected at least 1088 bytes, got {raw_sector.shape[0]}")

    # info = decode_odd_even_long(raw_sector[4:8], raw_sector[8:12])
    info_odd = (
        (<unsigned int>src[4] << 24) | (<unsigned int>src[5] << 16) |
        (<unsigned int>src[6] << 8) | <unsigned int>src[7]
    )
    info_even = (
        (<unsigned int>src[8] << 24) | (<unsigned int>src[9] << 16) |
        (<unsigned int>src[10] << 8) | <unsigned int>src[11]
    )
    info = ((info_odd & 0x55555555) << 1) | (info_even & 0x55555555)
    track_nr = (info >> 16) & 0xFF
    sector_nr = (info >> 8) & 0xFF

    # stored_data_checksum = decode_odd_even_long(raw_sector[52:56], raw_sector[56:60])
    stored_odd = (
        (<unsigned int>src[52] << 24) | (<unsigned int>src[53] << 16) |
        (<unsigned int>src[54] << 8) | <unsigned int>src[55]
    )
    stored_even = (
        (<unsigned int>src[56] << 24) | (<unsigned int>src[57] << 16) |
        (<unsigned int>src[58] << 8) | <unsigned int>src[59]
    )
    stored_data_checksum = ((stored_odd & 0x55555555) << 1) | (stored_even & 0x55555555)

    # data_odd starts at offset 60, data_even at offset 572
    actual_data_checksum = 0
    for index in range(128):
        i4 = index * 4
        # odd longword from offset 60
        odd_lw = (
            (<unsigned int>src[60 + i4] << 24) | (<unsigned int>src[61 + i4] << 16) |
            (<unsigned int>src[62 + i4] << 8) | <unsigned int>src[63 + i4]
        )
        # even longword from offset 572
        even_lw = (
            (<unsigned int>src[572 + i4] << 24) | (<unsigned int>src[573 + i4] << 16) |
            (<unsigned int>src[574 + i4] << 8) | <unsigned int>src[575 + i4]
        )
        actual_data_checksum ^= odd_lw ^ even_lw
        val = ((odd_lw & 0x55555555) << 1) | (even_lw & 0x55555555)
        # big-endian write
        payload_ptr[i4] = <unsigned char>(val >> 24)
        payload_ptr[i4 + 1] = <unsigned char>((val >> 16) & 0xFF)
        payload_ptr[i4 + 2] = <unsigned char>((val >> 8) & 0xFF)
        payload_ptr[i4 + 3] = <unsigned char>(val & 0xFF)

    cdef bint checksum_ok = (actual_data_checksum & 0x55555555) == stored_data_checksum

    return (sector_nr, track_nr, bytes(payload), checksum_ok)
