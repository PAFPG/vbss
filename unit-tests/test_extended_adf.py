from __future__ import annotations

from vbsdecode.extended_adf import (
    ADF_TRACK_SIZE,
    AMIGA_DD_TRACK_BYTE_LENGTH,
    EXTENDED_ADF_MAGIC,
    EXTENDED_ADF_STANDARD_TRACK_TYPE,
    VBS_TRACK_GAP_SIZE,
    VBS_TRACK_WRITE_SIZE,
    ExtendedAdfTrack,
    build_extended_adf_bytes,
    build_vbs_track_bytes,
)
from vbsdecode.floppy_restore import inject_sector_sync_words


def _parse_extended_adf_bytes(image: bytes) -> tuple[int, tuple[ExtendedAdfTrack, ...]]:
    if len(image) < 12:
        raise ValueError(f"expected at least 12 bytes, got {len(image)}")
    if image[:8] != EXTENDED_ADF_MAGIC:
        raise ValueError("not a UAE-1ADF Extended ADF image")

    track_count = int.from_bytes(image[10:12], "big")
    header_size = 12 + track_count * 12
    if len(image) < header_size:
        raise ValueError(f"expected at least {header_size} bytes for Extended ADF header, got {len(image)}")

    tracks: list[ExtendedAdfTrack] = []
    data_offset = header_size
    for track_nr in range(track_count):
        entry_offset = 12 + track_nr * 12
        entry = image[entry_offset : entry_offset + 12]
        revolutions = entry[2] + 1
        track_type = entry[3]
        byte_length = int.from_bytes(entry[4:8], "big")
        bit_length = int.from_bytes(entry[8:12], "big")
        if data_offset + byte_length > len(image):
            raise ValueError(
                f"track {track_nr} extends past end of Extended ADF: "
                f"need {data_offset + byte_length} bytes, got {len(image)}"
            )
        payload = image[data_offset : data_offset + byte_length]
        data_offset += byte_length
        if byte_length == 0 and bit_length == 0:
            continue
        tracks.append(
            ExtendedAdfTrack(
                track_nr=track_nr,
                mfm_bytes=payload,
                track_type=track_type,
                bit_length=bit_length,
                revolutions=revolutions,
            )
        )

    if data_offset != len(image):
        raise ValueError(
            f"unexpected trailing data in Extended ADF: header and tracks end at "
            f"{data_offset}, file has {len(image)} bytes"
        )

    return track_count, tuple(tracks)


def test_build_extended_adf_bytes_writes_winuae_ext2_header_and_track_table():
    track = ExtendedAdfTrack(track_nr=1, mfm_bytes=b"\x44\x89\x44\x89")

    image = build_extended_adf_bytes((track,), track_count=2)

    assert image.startswith(EXTENDED_ADF_MAGIC)
    assert image[8:12] == b"\x00\x00\x00\x02"

    track0 = image[12:24]
    track1 = image[24:36]

    assert track0 == b"\x00\x00\x00\x01\x00\x00\x00\x00\x00\x00\x00\x00"
    assert track1[2] == 0
    assert track1[3] == 1
    assert track1[4:8] == (4).to_bytes(4, "big")
    assert track1[8:12] == (32).to_bytes(4, "big")
    assert image[36:] == b"\x44\x89\x44\x89"


def test_build_extended_adf_bytes_supports_standard_amigados_tracks():
    track_bytes = bytes([0x5A]) * ADF_TRACK_SIZE

    image = build_extended_adf_bytes(
        (ExtendedAdfTrack(track_nr=0, mfm_bytes=track_bytes, track_type=EXTENDED_ADF_STANDARD_TRACK_TYPE),),
        track_count=1,
    )

    assert image.startswith(EXTENDED_ADF_MAGIC)
    assert image[12:24] == b"\x00\x00\x00\x00" + ADF_TRACK_SIZE.to_bytes(4, "big") + (ADF_TRACK_SIZE * 8).to_bytes(
        4, "big"
    )
    assert image[24:] == track_bytes


def test_parse_extended_adf_bytes_reads_track_types_and_count():
    image = build_extended_adf_bytes(
        (
            ExtendedAdfTrack(
                track_nr=0, mfm_bytes=bytes([0x33]) * ADF_TRACK_SIZE, track_type=EXTENDED_ADF_STANDARD_TRACK_TYPE
            ),
            ExtendedAdfTrack(track_nr=1, mfm_bytes=b"\x44\x89\x44\x89"),
        ),
        track_count=3,
    )

    track_count, tracks = _parse_extended_adf_bytes(image)

    assert track_count == 3
    assert [track.track_nr for track in tracks] == [0, 1]
    assert [track.track_type for track in tracks] == [EXTENDED_ADF_STANDARD_TRACK_TYPE, 1]


def test_build_vbs_track_bytes_folds_restore_write_stream_to_physical_dd_track():
    raw_track = bytes([0xFF]) * (94 * 128 + 4)
    write_stream = (
        bytes([0xAA]) * VBS_TRACK_GAP_SIZE
        + inject_sector_sync_words(raw_track)[: VBS_TRACK_WRITE_SIZE - VBS_TRACK_GAP_SIZE]
    )
    overflow = len(write_stream) - AMIGA_DD_TRACK_BYTE_LENGTH

    track_bytes = build_vbs_track_bytes(raw_track)

    assert len(track_bytes) == AMIGA_DD_TRACK_BYTE_LENGTH
    assert track_bytes == write_stream[AMIGA_DD_TRACK_BYTE_LENGTH:] + write_stream[overflow:AMIGA_DD_TRACK_BYTE_LENGTH]
