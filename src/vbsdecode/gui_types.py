"""GUI data types, overlay colours, and sync label tables."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .block_decode import DecodedBlock
from .constants import (
    BACKUPSYNC,
    FIRSTBLOCKSYNC,
    HEADERSYNC0,
    HEADERSYNC1,
    TRACKSYNC,
)

if TYPE_CHECKING:
    from .floppy_restore import BlockSelectionInfo


# ── Overlay RGBA colours ──────────────────────────────────────────────────────
ANCHOR_RGBA = (200, 120, 255, 230)
BBOX_TOP_RGBA = (80, 220, 255, 230)
BBOX_BOTTOM_RGBA = (255, 170, 80, 230)
SLOT_OK_RGBA = (0, 210, 0, 80)
SLOT_OK_DARK_RGBA = (0, 145, 0, 95)
SLOT_REPAIRED_RGBA = (80, 150, 255, 92)
SLOT_REPAIRED_DARK_RGBA = (55, 105, 205, 108)
SLOT_BAD_RGBA = (255, 50, 0, 95)
SLOT_BAD_DARK_RGBA = (195, 25, 0, 110)
SLOT_GRID_RGBA = (255, 255, 255, 30)
SLOT_HOVER_RGBA = (255, 248, 180, 55)
SLOT_HOVER_LINE = (255, 248, 180, 180)
SLOT_SELECTED_RGBA = (255, 238, 80, 42)
SAMPLE_POINT_RGB = (255, 242, 120)
PREVIEW_BG_RGB = (12, 12, 12)
PREVIEW_PANEL_RGB = (18, 18, 18)
PREVIEW_PANEL_LINE = (52, 52, 52)
PREVIEW_OK_RGB = (110, 235, 150)
PREVIEW_BAD_RGB = (255, 148, 128)
PREVIEW_TEXT_RGB = (225, 225, 225)
PREVIEW_DIM_RGB = (145, 145, 145)
PREVIEW_LEFT_GUTTER = 8
PREVIEW_RIGHT_GUTTER = 240

SYNC_FILL_RGBA: dict[int, tuple[int, int, int, int]] = {
    HEADERSYNC0: (100, 180, 255, 72),
    HEADERSYNC1: (255, 130, 205, 72),
    FIRSTBLOCKSYNC: (185, 120, 255, 92),
    TRACKSYNC: (235, 120, 255, 92),
    BACKUPSYNC: (120, 180, 255, 92),
}

# ── Sync-type label table  {raw_byte: (full_name, RGB)} ──────────────────────
SYNC_LABELS: dict[int, tuple[str, tuple[int, int, int]]] = {
    HEADERSYNC0: ("HEADERSYNC0", (80, 255, 160)),
    HEADERSYNC1: ("HEADERSYNC1", (60, 200, 255)),
    FIRSTBLOCKSYNC: ("FIRSTBLOCKSYNC", (255, 160, 40)),
    TRACKSYNC: ("TRACKSYNC", (200, 120, 255)),
    BACKUPSYNC: ("BACKUPSYNC", (255, 230, 60)),
}
SYNC_LABEL_DEFAULT = ("Unknown", (180, 180, 180))

# Virtual sync-value tokens for SlotInfos without a decoded header sync. A decoded header sync is a
# 9-bit value (0x000..0x1FF), so the tokens start above that range to never collide with a real one.
EMPTY_SLOT = 0x1000
NON_DATA_SLOT = 0x1006
OUT_OF_RANGE_SLOT = 0x1007
OUT_OF_ORDER_SLOT = 0x1008
HEADER_DATA_SLOT = 0x1005

# Virtual sync-value tokens used for FAST RS section SlotInfos
RS_SYNC_TOP = 0x1001
RS_SYNC_MID = 0x1002
RS_SYNC_BOT = 0x1003
RS_SYNC_LABELS: dict[int, str] = {
    RS_SYNC_TOP: "RS TOP",
    RS_SYNC_MID: "RS MIDDLE",
    RS_SYNC_BOT: "RS BOTTOM",
}

SYNC_LABELS[EMPTY_SLOT] = ("EMPTY", (150, 150, 150))
# HEADER DATA (teal) and OUT OF ORDER (olive) must not reuse the OK green or the BAD red.
SYNC_LABELS[HEADER_DATA_SLOT] = ("HEADER DATA", (80, 205, 235))
SYNC_LABELS[NON_DATA_SLOT] = ("NON-DATA", (150, 190, 255))
SYNC_LABELS[OUT_OF_RANGE_SLOT] = ("OUT OF RANGE", (255, 188, 110))
SYNC_LABELS[OUT_OF_ORDER_SLOT] = ("OUT OF ORDER", (220, 220, 60))

SYNC_FILL_RGBA[HEADER_DATA_SLOT] = (0, 190, 190, 72)
SYNC_FILL_RGBA[NON_DATA_SLOT] = (110, 150, 255, 72)
SYNC_FILL_RGBA[OUT_OF_RANGE_SLOT] = (255, 160, 60, 88)
SYNC_FILL_RGBA[OUT_OF_ORDER_SLOT] = (175, 175, 50, 96)


def default_rs_section_rows() -> tuple[tuple[int, int], ...]:
    """TOP/MID/BOTTOM RS row ranges ``[start, end)`` of the active video system.

    FAST file dumps store their own ranges; this is the same layout the decoder writes, used only for
    dumps that lack them.
    """
    from ._file_backup_dump import fast_rs_section_rows

    return tuple((start, end) for start, end in fast_rs_section_rows())


VISUAL_HEADER_SECONDS = 4.0


# ── SlotInfo ──────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class SlotInfo:
    """Decode result for one 17-line visual slot."""

    status: str  # "ok" | "bad" | "none"
    block_nr: int | None  # decoded block number (may be out-of-range)
    sync_value: int  # raw normalized_header_sync byte (0 if unavailable)
    decoded_block: DecodedBlock | None = None
    raw_block: np.ndarray | None = None
    selection_info: BlockSelectionInfo | None = None


@dataclass(frozen=True)
class ViewState:
    effective: float
    crop_x0: int
    crop_y0: int
    display_width: int
    display_height: int
    canvas_x: int
    canvas_y: int


# ── Return types ─────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class FrameGeometry:
    """Sampling geometry resolved for the active frame."""

    bbox: tuple[int, int, int, int] | None
    anchor_xs: tuple[int, int, int, int] | None
    source: str
    overlay_anchor_xs: tuple[int, ...] | None = None
    row_offset: int | None = None


@dataclass(frozen=True)
class GotoGroup:
    disk_name: str
    root_frame: int | None
    items: tuple[tuple[str, int], ...]
    first_data_frame: int | None = None
    error_items: tuple[tuple[str, int], ...] = ()
    missing_items: tuple[tuple[str, int], ...] = ()
    bad_sector_items: tuple[tuple[str, int, int, list[int]], ...] = ()  # (label, frame_nr, track_nr, sector_nrs)
    repaired_block_items: tuple[
        tuple[str, int, int, list[int], int | None], ...
    ] = ()  # (label, frame_nr, track_nr, block_nrs, slot_index)
    sector_track_frames: tuple[tuple[int, int], ...] = ()  # (track_nr, representative_frame_nr)
    # Checksum-valid sectors that depend on a synthetic repair block (same shape as bad_sector_items).
    unconfirmed_sector_items: tuple[tuple[str, int, int, list[int]], ...] = ()
