from __future__ import annotations

from datetime import datetime

import numpy as np
import pytest
from PIL import ImageDraw

from vbsdecode.block_decode import decode_frame_blocks
from vbsdecode.constants import TRACKSYNC_LINE
from vbsdecode.encoder import cli_encode
from vbsdecode.encoder.cli_encode import (
    ADF_SIZE,
    INTERLACED_VIDEO_FPS,
    NO_ARGS_USAGE_HEADER,
    PROGRAM_VERSION,
    VIDEO_FPS,
    _build_arg_parser,
    _interlace_frame_pair,
    _total_output_frames,
)
from vbsdecode.encoder.frame_render import (
    VISUAL_HEADER_BOX_WIDTH,
    VISUAL_HEADER_SECONDS,
    VISUAL_HEADER_TEXT_LEFT,
    build_header_payload,
    build_visual_header_footer_lines,
    format_visual_header_date,
    render_header_frame_bitplane,
    render_track_frames_bitplane,
    render_visual_header_frame,
)
from vbsdecode.encoder.mfm_encode import ADF_TRACK_SIZE, encode_track
from vbsdecode.floppy_restore import assemble_track_from_blocks, decode_track_sectors
from vbsdecode.frame_classifier import probe_sync_full_frame
from vbsdecode.header_decode import HEADER_BLOCK_INDICES, parse_header_payload


def test_render_header_frame_exposes_parseable_metadata_blocks():
    bitplane = render_header_frame_bitplane("Workbench13")
    decoded_blocks = decode_frame_blocks(bitplane)
    expected_payload = build_header_payload("Workbench13")

    for block_index in HEADER_BLOCK_INDICES:
        decoded = decoded_blocks[block_index]
        assert decoded.normalized_block_number == 0
        assert decoded.normalized_data == expected_payload
        parsed = parse_header_payload(decoded.normalized_data)
        assert parsed is not None
        assert parsed.name == "Workbench13"


def test_render_header_frame_keeps_tracksync_and_empty_slot_fourteen():
    bitplane = render_header_frame_bitplane("Workbench13")

    assert np.array_equal(bitplane[12 * 17], np.frombuffer(TRACKSYNC_LINE, dtype=np.uint8))
    assert np.count_nonzero(bitplane[13 * 17 : (14 * 17)]) == 0
    assert np.count_nonzero(bitplane[14 * 17 : (15 * 17)]) == 0
    assert np.count_nonzero(bitplane[15 * 17 : (16 * 17)]) == 0


def test_unused_track_slots_are_filled_with_tracksync():
    track_nr = 7
    track_bytes = bytes((index * 23 + 9) & 0xFF for index in range(ADF_TRACK_SIZE))
    track_blocks = encode_track(track_bytes, track_nr)
    frames = render_track_frames_bitplane(track_blocks)
    last_frame = frames[5]
    tracksync_row = np.frombuffer(TRACKSYNC_LINE, dtype=np.uint8)

    assert np.array_equal(last_frame[4 * 17], tracksync_row)
    assert np.array_equal(last_frame[5 * 17], tracksync_row)


def test_render_track_frames_round_trip_back_to_sectors():
    track_nr = 7
    track_bytes = bytes((index * 23 + 9) & 0xFF for index in range(ADF_TRACK_SIZE))
    track_blocks = encode_track(track_bytes, track_nr)
    frames = render_track_frames_bitplane(track_blocks)

    decoded_blocks = []
    for frame in frames:
        decoded_blocks.extend(decode_frame_blocks(frame))

    assembled = assemble_track_from_blocks(tuple(decoded_blocks), repair=False)
    sectors = decode_track_sectors(assembled.raw_track)

    assert all(sector.checksum_ok for sector in sectors)
    assert b"".join(sector.payload for sector in sectors) == track_bytes


def test_render_visual_header_frame_is_not_detected_as_sync():
    frame = render_visual_header_frame("Workbench13", created_date=None)
    assert frame.shape == (544, 704)
    assert probe_sync_full_frame(frame > 0) is None


def test_render_visual_header_frame_comment_changes_frame_content():
    without_comment = render_visual_header_frame("Workbench13", created_date=None, comment=None)
    with_comment = render_visual_header_frame("Workbench13", created_date=None, comment="Preserved from original disk")

    assert not np.array_equal(without_comment, with_comment)


def test_visual_header_date_formats_datetime_with_time():
    assert format_visual_header_date(datetime(2025, 5, 18, 11, 34, 15)) == "2025-05-18 11:34:15"


def test_visual_header_footer_text_starts_with_encoder_name():
    footer_lines = build_visual_header_footer_lines()

    assert footer_lines == (
        ("Video Backup System Encoder v1.0", " | https://github.com/PAFPG/vbss"),
        ("Polish Amiga Floppy Preservation Group", " | https://www.pafpg.pl"),
    )


@pytest.mark.parametrize("name", ("Pulsar (1997)(AMI-COMM)(PL)(Disk 1 of 2)[cp code table]", "W" * 200))
def test_visual_header_long_title_fits_inside_box(monkeypatch, name):
    original_text = ImageDraw.ImageDraw.text
    title_bounds = []

    def capture_text(draw, position, text, *args, **kwargs):
        if text == name:
            title_bounds.append(draw.textbbox(position, text, font=kwargs["font"]))
        return original_text(draw, position, text, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", capture_text)
    frame = render_visual_header_frame(name, created_date=None)
    box_left = (frame.shape[1] - VISUAL_HEADER_BOX_WIDTH) // 2
    assert len(title_bounds) == 1
    assert title_bounds[0][0] >= box_left + VISUAL_HEADER_TEXT_LEFT
    assert title_bounds[0][2] <= box_left + VISUAL_HEADER_BOX_WIDTH - 1 - VISUAL_HEADER_TEXT_LEFT


def test_visual_header_duration_matches_four_seconds_at_fifty_fps():
    assert int(round(VIDEO_FPS * VISUAL_HEADER_SECONDS)) == 200


def test_interlace_frame_pair_uses_even_rows_from_first_and_odd_rows_from_second():
    first = np.zeros((8, 4), dtype=np.uint8)
    second = np.full((8, 4), 255, dtype=np.uint8)

    interlaced = _interlace_frame_pair(first, second)

    assert np.array_equal(interlaced[0::2], first[0::2])
    assert np.array_equal(interlaced[1::2], second[1::2])


def test_interlaced_mode_halves_written_frame_count_and_container_fps():
    assert _total_output_frames(interlace=False) == 3084
    assert _total_output_frames(interlace=True) == 1542
    assert INTERLACED_VIDEO_FPS == 25.0


def test_encoder_help_includes_vbss_style_banner_and_interlace_flag():
    help_text = _build_arg_parser().format_help()

    assert help_text.startswith(NO_ARGS_USAGE_HEADER)
    assert PROGRAM_VERSION in help_text
    assert "--interlace" in help_text
    assert "--comment" in help_text
    assert "--date" not in help_text


def test_encoder_banner_uses_decoder_colors_and_release_details(monkeypatch):
    from vbsdecode import _cli_presentation as presentation

    def fake_paint(text, role, *, stream=None):
        return f"<{role}>{text}</{role}>"

    monkeypatch.setattr(presentation, "_paint", fake_paint)
    help_text = _build_arg_parser().format_help()

    assert help_text.startswith("<light-blue> ___  _   ___ ___  ___")
    assert f"<light-yellow>{PROGRAM_VERSION}</light-yellow>{presentation._PROGRAM_VERSION_SUFFIX}" in help_text
    assert "MIT License" in help_text
    assert "Freeware" not in help_text


def test_encoder_slogan_uses_decoder_selected_color(monkeypatch):
    def fake_paint(text, role, *, stream=None):
        return f"<{role}>{text}</{role}>"

    monkeypatch.setattr(cli_encode, "_paint", fake_paint)
    help_text = _build_arg_parser().format_help()

    assert "<selected>Create Video Backup System floppy videos from ADF disk images.</selected>" in " ".join(
        help_text.split()
    )


@pytest.mark.parametrize("argv", ([], None))
def test_encoder_without_arguments_prints_banner_and_help(monkeypatch, capsys, argv):
    monkeypatch.setattr(cli_encode.sys, "argv", ["vbse.exe"])

    assert cli_encode.main(argv) == 0
    output = capsys.readouterr()
    assert output.out.startswith(NO_ARGS_USAGE_HEADER)
    assert PROGRAM_VERSION in output.out
    assert "Create Video Backup System floppy videos from ADF disk images." in output.out
    assert "usage: vbse.py" in output.out
    assert output.err == ""


def test_encoder_accepts_standard_880kb_adf_size():
    assert ADF_SIZE == 160 * ADF_TRACK_SIZE
    assert ADF_SIZE == 901120
