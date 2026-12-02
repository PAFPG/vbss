from __future__ import annotations

import os
import struct
from datetime import date, datetime, time
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .. import constants as _constants
from ..constants import BACKUPSYNC_LINE, BLOCK_HEIGHT, BYTES_PER_LINE, FRAME_HEIGHT, TRACKSYNC_LINE
from ..header_decode import AMIGA_EPOCH, HEADER_BLOCK_INDICES
from .carrier_encode import encode_block

BLACK_LINE = bytes(BYTES_PER_LINE)
_REPEAT_OFFSETS = (10, 5, 0)
VISUAL_HEADER_SECONDS = 4.0
VISUAL_HEADER_BOX_WIDTH = 640
VISUAL_HEADER_BOX_HEIGHT = 150
VISUAL_HEADER_BORDER_INSET = 2
VISUAL_HEADER_TEXT_LEFT = 40
VISUAL_HEADER_TOP = 60
VISUAL_HEADER_TITLE_SIZE = 61
VISUAL_HEADER_SUBTITLE_SIZE = 29
VISUAL_HEADER_FOOTER_SIZE = 12
VISUAL_HEADER_COMMENT_COLOR = 160
VISUAL_HEADER_FOOTER_SECONDARY_COLOR = 160
VISUAL_HEADER_FOOTER_MARGIN_LEFT = 12
VISUAL_HEADER_FOOTER_MARGIN_BOTTOM = 10
VISUAL_HEADER_FOOTER_LINE_SPACING = 4
TOOL_SIGNATURE_TEXT = "Video Backup System Encoder v1.0"


def _line_array(line: bytes) -> np.ndarray:
    return np.frombuffer(line, dtype=np.uint8).copy()


def _black_block() -> np.ndarray:
    return np.zeros((BLOCK_HEIGHT, BYTES_PER_LINE), dtype=np.uint8)


def _sync_block(pattern: bytes) -> np.ndarray:
    return np.tile(_line_array(pattern), (BLOCK_HEIGHT, 1))


def _stack_blocks(blocks: list[np.ndarray]) -> np.ndarray:
    if len(blocks) != _constants.BLOCKS_PER_FRAME:
        raise ValueError(f"expected {_constants.BLOCKS_PER_FRAME} blocks, got {len(blocks)}")
    return np.vstack(blocks)


def logical_frame_to_pixels(bitplane: np.ndarray) -> np.ndarray:
    if bitplane.shape != (FRAME_HEIGHT, BYTES_PER_LINE):
        raise ValueError(f"expected logical frame shape {(FRAME_HEIGHT, BYTES_PER_LINE)}, got {bitplane.shape}")
    return np.repeat(np.repeat(bitplane, 2, axis=0), 16, axis=1)


def render_sync_frame_bitplane(kind: str) -> np.ndarray:
    patterns = {
        "track": TRACKSYNC_LINE,
        "backup": BACKUPSYNC_LINE,
        "black": BLACK_LINE,
    }
    if kind not in patterns:
        raise ValueError(f"unsupported sync frame kind: {kind}")
    return np.tile(_line_array(patterns[kind]), (FRAME_HEIGHT, 1))


def render_sync_frame(kind: str) -> np.ndarray:
    return logical_frame_to_pixels(render_sync_frame_bitplane(kind))


@lru_cache(maxsize=8)
def _load_visual_font(size: int, *, bold: bool) -> ImageFont.ImageFont:
    candidates: list[str] = []
    windir = Path(os.environ.get("WINDIR", r"C:\Windows"))
    fonts_dir = windir / "Fonts"
    if bold:
        candidates.extend(
            [
                str(fonts_dir / "arialbd.ttf"),
                str(fonts_dir / "trebucbd.ttf"),
                str(fonts_dir / "verdanab.ttf"),
                "DejaVuSans-Bold.ttf",
            ]
        )
    else:
        candidates.extend(
            [
                str(fonts_dir / "arial.ttf"),
                str(fonts_dir / "trebuc.ttf"),
                str(fonts_dir / "verdana.ttf"),
                "DejaVuSans.ttf",
            ]
        )

    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def encode_amiga_date(value: datetime | date | None) -> tuple[int, int, int]:
    if value is None:
        return (0, 0, 0)
    if isinstance(value, date) and not isinstance(value, datetime):
        value = datetime.combine(value, time(0, 0, 0))
    delta = value - AMIGA_EPOCH
    if delta.days < 0:
        raise ValueError("date must not be before 1978-01-01")
    minutes = value.hour * 60 + value.minute
    ticks = value.second * 50 + (value.microsecond // 20_000)
    return (delta.days, minutes, ticks)


def format_visual_header_date(value: datetime | date | None) -> str:
    if value is None:
        return "unknown"
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d %H:%M:%S")
    return value.strftime("%Y-%m-%d")


def build_visual_header_footer_lines() -> tuple[tuple[str, str], tuple[str, str]]:
    return (
        (TOOL_SIGNATURE_TEXT, " | https://github.com/PAFPG/vbss"),
        ("Polish Amiga Floppy Preservation Group", " | https://www.pafpg.pl"),
    )


def build_header_payload(name: str, *, type_code: int = 2, encoded_date: tuple[int, int, int] = (0, 0, 0)) -> bytes:
    name_bytes = name.encode("latin-1", errors="replace")[:51].ljust(51, b"\x00")
    date_bytes = struct.pack(
        ">III", encoded_date[0] & 0xFFFFFFFF, encoded_date[1] & 0xFFFFFFFF, encoded_date[2] & 0xFFFFFFFF
    )
    payload = bytes([type_code & 0xFF]) + name_bytes + date_bytes
    if len(payload) != 64:
        raise ValueError(f"expected 64-byte header payload, got {len(payload)}")
    return payload


def build_tool_signature_payload() -> bytes:
    return build_header_payload(TOOL_SIGNATURE_TEXT, type_code=0, encoded_date=(0, 0, 0))


def render_visual_header_frame(
    name: str,
    *,
    created_date: datetime | date | None,
    comment: str | None = None,
) -> np.ndarray:
    canvas = Image.new("L", (_constants.CENTER_CROP_2X_WIDTH, _constants.CENTER_CROP_2X_HEIGHT), 0)
    draw = ImageDraw.Draw(canvas)

    left = (_constants.CENTER_CROP_2X_WIDTH - VISUAL_HEADER_BOX_WIDTH) // 2
    top = VISUAL_HEADER_TOP
    right = left + VISUAL_HEADER_BOX_WIDTH - 1
    bottom = top + VISUAL_HEADER_BOX_HEIGHT - 1
    draw.rectangle((left, top, right, bottom), outline=255, width=1)
    draw.rectangle(
        (
            left + VISUAL_HEADER_BORDER_INSET,
            top + VISUAL_HEADER_BORDER_INSET,
            right - 3,
            bottom - 3,
        ),
        outline=255,
        width=1,
    )

    subtitle_font = _load_visual_font(VISUAL_HEADER_SUBTITLE_SIZE, bold=False)
    footer_font = _load_visual_font(VISUAL_HEADER_FOOTER_SIZE, bold=False)

    text_x = left + VISUAL_HEADER_TEXT_LEFT
    title_y = top + 8
    title_right = right - VISUAL_HEADER_TEXT_LEFT
    for title_size in range(VISUAL_HEADER_TITLE_SIZE, 0, -1):
        title_font = _load_visual_font(title_size, bold=True)
        title_bbox = draw.textbbox((text_x, title_y), name, font=title_font)
        if title_bbox[2] <= title_right:
            break
    draw.text((text_x, title_y), name, fill=255, font=title_font)

    subtitle_y = title_bbox[3] + 16
    draw.text(
        (text_x, subtitle_y), f"Creation date: {format_visual_header_date(created_date)}", fill=255, font=subtitle_font
    )
    if comment:
        draw.text((text_x, subtitle_y + 40), comment, fill=VISUAL_HEADER_COMMENT_COLOR, font=footer_font)
    footer_lines = build_visual_header_footer_lines()
    line_heights = [draw.textbbox((0, 0), left + right, font=footer_font)[3] for left, right in footer_lines]
    total_footer_height = sum(line_heights) + VISUAL_HEADER_FOOTER_LINE_SPACING * (len(footer_lines) - 1)
    footer_y = _constants.CENTER_CROP_2X_HEIGHT - total_footer_height - VISUAL_HEADER_FOOTER_MARGIN_BOTTOM
    current_y = footer_y
    for (primary_text, secondary_text), line_height in zip(footer_lines, line_heights, strict=True):
        draw.text((VISUAL_HEADER_FOOTER_MARGIN_LEFT, current_y), primary_text, fill=255, font=footer_font)
        primary_bbox = draw.textbbox((VISUAL_HEADER_FOOTER_MARGIN_LEFT, current_y), primary_text, font=footer_font)
        draw.text(
            (primary_bbox[2], current_y), secondary_text, fill=VISUAL_HEADER_FOOTER_SECONDARY_COLOR, font=footer_font
        )
        current_y += line_height + VISUAL_HEADER_FOOTER_LINE_SPACING

    return np.array(canvas, dtype=np.uint8)


def render_header_frame_bitplane(
    name: str,
    *,
    type_code: int = 2,
    encoded_date: tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    payload = build_header_payload(name, type_code=type_code, encoded_date=encoded_date)
    metadata_block = encode_block(0, payload)
    blocks = [_black_block() for _ in range(_constants.BLOCKS_PER_FRAME)]
    blocks[1] = _sync_block(BACKUPSYNC_LINE)
    for block_index in HEADER_BLOCK_INDICES:
        blocks[block_index] = metadata_block
    blocks[_constants.BLOCKS_PER_FRAME - 4] = _sync_block(TRACKSYNC_LINE)
    return _stack_blocks(blocks)


def render_header_frame(
    name: str,
    *,
    type_code: int = 2,
    encoded_date: tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    return logical_frame_to_pixels(render_header_frame_bitplane(name, type_code=type_code, encoded_date=encoded_date))


def render_track_frames_bitplane(track_blocks: tuple[bytes, ...]) -> tuple[np.ndarray, ...]:
    if len(track_blocks) != _constants.BLOCKS_PER_TRACK:
        raise ValueError(f"expected {_constants.BLOCKS_PER_TRACK} track blocks, got {len(track_blocks)}")

    encoded_blocks = [encode_block(block_number, payload) for block_number, payload in enumerate(track_blocks)]
    tracksync_block = _sync_block(TRACKSYNC_LINE)
    frames: list[np.ndarray] = []

    for repeat_index, offset in enumerate(_REPEAT_OFFSETS):
        for frame_index in range(_constants.FRAMES_PER_TRACK):
            slots: list[np.ndarray] = []
            for slot_index in range(_constants.BLOCKS_PER_FRAME):
                if (
                    repeat_index == len(_REPEAT_OFFSETS) - 1
                    and frame_index == _constants.FRAMES_PER_TRACK - 1
                    and slot_index >= 14
                ):
                    slots.append(tracksync_block)
                    continue
                block_number = frame_index * _constants.BLOCKS_PER_FRAME + (
                    (slot_index + offset) % _constants.BLOCKS_PER_FRAME
                )
                if block_number >= _constants.BLOCKS_PER_TRACK:
                    slots.append(tracksync_block)
                    continue
                slots.append(encoded_blocks[block_number])
            frames.append(_stack_blocks(slots))

    return tuple(frames)


def render_track_frames(track_blocks: tuple[bytes, ...]) -> tuple[np.ndarray, ...]:
    return tuple(logical_frame_to_pixels(frame) for frame in render_track_frames_bitplane(track_blocks))


def physical_track_order(track_count: int = 160) -> tuple[int, ...]:
    order: list[int] = []
    for odd_track in range(1, track_count, 2):
        order.append(odd_track)
        order.append(odd_track - 1)
    return tuple(order[:track_count])
