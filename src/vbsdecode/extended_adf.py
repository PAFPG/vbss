from __future__ import annotations

from dataclasses import dataclass

from .constants import BLOCKS_PER_TRACK, SECTOR_SIZE, SECTORS_PER_TRACK
from .floppy_restore import inject_sector_sync_words

EXTENDED_ADF_MAGIC = b"UAE-1ADF"
EXTENDED_ADF_STANDARD_TRACK_TYPE = 0
EXTENDED_ADF_RAW_TRACK_TYPE = 1
DEFAULT_TRACK_COUNT = 166
ADF_SECTOR_SIZE = 512
ADF_TRACK_SIZE = SECTORS_PER_TRACK * ADF_SECTOR_SIZE
VBS_TRACK_GAP_SIZE = 0x500
VBS_TRACK_GAP_FILL_BYTE = 0xAA
VBS_TRACK_WRITE_DATA_SIZE = SECTOR_SIZE * SECTORS_PER_TRACK
VBS_TRACK_WRITE_SIZE = VBS_TRACK_GAP_SIZE + VBS_TRACK_WRITE_DATA_SIZE
VBS_TRACK_RAW_SIZE = BLOCKS_PER_TRACK * 128 + 4
AMIGA_DD_TRACK_BYTE_LENGTH = 12668


@dataclass(frozen=True)
class ExtendedAdfTrack:
    track_nr: int
    mfm_bytes: bytes
    track_type: int = EXTENDED_ADF_RAW_TRACK_TYPE
    bit_length: int | None = None
    revolutions: int = 1

    def resolved_bit_length(self) -> int:
        if self.bit_length is None:
            return len(self.mfm_bytes) * 8
        return self.bit_length

    def resolved_byte_length(self) -> int:
        bit_length = self.resolved_bit_length()
        return (bit_length + 7) // 8


def build_vbs_track_bytes(raw_track: bytes) -> bytes:
    if len(raw_track) != VBS_TRACK_RAW_SIZE:
        raise ValueError(f"expected {VBS_TRACK_RAW_SIZE} raw track bytes, got {len(raw_track)}")

    track_with_sync = inject_sector_sync_words(raw_track)
    write_stream = bytes([VBS_TRACK_GAP_FILL_BYTE]) * VBS_TRACK_GAP_SIZE + track_with_sync[:VBS_TRACK_WRITE_DATA_SIZE]
    overflow = len(write_stream) - AMIGA_DD_TRACK_BYTE_LENGTH
    if overflow < 0:
        raise ValueError(
            f"physical DD track length {AMIGA_DD_TRACK_BYTE_LENGTH} exceeds write stream size {len(write_stream)}"
        )
    if overflow == 0:
        return write_stream
    return write_stream[AMIGA_DD_TRACK_BYTE_LENGTH:] + write_stream[overflow:AMIGA_DD_TRACK_BYTE_LENGTH]


def _empty_track_entry_bytes() -> tuple[bytes, bytes]:
    return (b"\x00\x00\x00\x01" + (0).to_bytes(4, "big") + (0).to_bytes(4, "big"), b"")


def _track_entry_bytes(track: ExtendedAdfTrack | None) -> tuple[bytes, bytes]:
    if track is None:
        return _empty_track_entry_bytes()

    if track.revolutions < 1 or track.revolutions > 256:
        raise ValueError(f"invalid revolution count for track {track.track_nr}: {track.revolutions}")

    bit_length = track.resolved_bit_length()
    byte_length = track.resolved_byte_length()
    if byte_length > len(track.mfm_bytes):
        raise ValueError(f"track {track.track_nr} bit length requires {byte_length} bytes, got {len(track.mfm_bytes)}")
    if byte_length & 1:
        raise ValueError(f"track {track.track_nr} byte length must be even, got {byte_length}")
    if track.track_type == EXTENDED_ADF_STANDARD_TRACK_TYPE:
        if track.revolutions != 1:
            raise ValueError(f"standard track {track.track_nr} must use exactly 1 revolution")
        if byte_length != ADF_TRACK_SIZE:
            raise ValueError(f"standard track {track.track_nr} must be {ADF_TRACK_SIZE} bytes, got {byte_length}")
        if bit_length != ADF_TRACK_SIZE * 8:
            raise ValueError(f"standard track {track.track_nr} must be {ADF_TRACK_SIZE * 8} bits, got {bit_length}")
    elif track.track_type != EXTENDED_ADF_RAW_TRACK_TYPE:
        raise ValueError(f"unsupported Extended ADF track type for track {track.track_nr}: {track.track_type}")

    header = bytearray(12)
    header[2] = track.revolutions - 1
    header[3] = track.track_type
    header[4:8] = byte_length.to_bytes(4, "big")
    header[8:12] = bit_length.to_bytes(4, "big")
    return bytes(header), track.mfm_bytes[:byte_length]


def build_extended_adf_bytes(
    tracks: tuple[ExtendedAdfTrack, ...],
    *,
    track_count: int = DEFAULT_TRACK_COUNT,
) -> bytes:
    if track_count <= 0:
        raise ValueError(f"track_count must be positive, got {track_count}")

    tracks_by_number: dict[int, ExtendedAdfTrack] = {}
    for track in tracks:
        if track.track_nr < 0 or track.track_nr >= track_count:
            raise ValueError(f"track number out of range: {track.track_nr}")
        if track.track_nr in tracks_by_number:
            raise ValueError(f"duplicate track number: {track.track_nr}")
        tracks_by_number[track.track_nr] = track

    headers: list[bytes] = []
    data_chunks: list[bytes] = []
    for track_nr in range(track_count):
        header, data = _track_entry_bytes(tracks_by_number.get(track_nr))
        headers.append(header)
        data_chunks.append(data)

    root = bytearray(4)
    root[2:4] = track_count.to_bytes(2, "big")
    return EXTENDED_ADF_MAGIC + bytes(root) + b"".join(headers) + b"".join(data_chunks)
