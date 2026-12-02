"""Raw-frame display and block-extraction helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .constants import BLOCK_HEIGHT, BYTES_PER_LINE

if TYPE_CHECKING:
    from .png_input import FrameSource


# ── Raw-frame helper ──────────────────────────────────────────────────────────


def raw_display_gray(source: FrameSource, frame_nr: int) -> np.ndarray:
    """Return a grayscale (H, W) uint8 array for visual display (pre-Otsu)."""
    from .png_input import (
        InterlacedVideoFileSource,
        VideoFileSource,
    )

    if isinstance(source, InterlacedVideoFileSource) and source.scan_mode == "i":
        if getattr(source, "repeated_field_parity", None) in (0, 1):
            field_rows = source._get_field_rows(frame_nr)
        else:
            field = frame_nr % 2
            row_start = field if source._field_order == "tff" else 1 - field
            field_rows = source._read_raw_gray_frame(frame_nr // 2)[row_start::2, :]
        return np.repeat(field_rows, 2, axis=0)
    if isinstance(source, (InterlacedVideoFileSource, VideoFileSource)):
        return source._read_raw_gray_frame(frame_nr)
    return source.load_gray(frame_nr)


# ── Block extraction ──────────────────────────────────────────────────────────


def extract_raw_blocks(loaded_frame, block_count: int, row_offset: int) -> tuple[np.ndarray, ...]:
    if block_count <= 0:
        return ()

    bitplane = getattr(loaded_frame, "bitplane", None)
    if (
        row_offset == 0
        and isinstance(bitplane, np.ndarray)
        and bitplane.ndim == 2
        and bitplane.shape[1] == BYTES_PER_LINE
    ):
        usable_rows = bitplane.shape[0] - row_offset
        blocks_available = usable_rows // BLOCK_HEIGHT
        count = min(block_count, blocks_available)
        if count <= 0:
            return ()
        raw = bitplane[row_offset : row_offset + count * BLOCK_HEIGHT].reshape(count, BLOCK_HEIGHT, BYTES_PER_LINE)
        return tuple(raw[index].copy() for index in range(count))

    try:
        sampled = loaded_frame.sample_rows(0, block_count * BLOCK_HEIGHT, row_phase=row_offset)
    except ValueError:
        return ()
    raw = sampled.reshape(block_count, BLOCK_HEIGHT, BYTES_PER_LINE)
    return tuple(raw[index].copy() for index in range(block_count))
