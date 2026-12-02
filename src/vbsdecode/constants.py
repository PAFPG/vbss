from __future__ import annotations

import os
import sys


def _normalize_video_system(video_system: str) -> str:
    normalized = video_system.strip().lower()
    if normalized not in {"ntsc", "pal"}:
        raise ValueError(f"unsupported video system: {video_system!r}")
    return normalized


def _select_video_system(argv: list[str] | tuple[str, ...] | None = None) -> str:
    args = tuple(sys.argv[1:] if argv is None else argv)
    # Only plain pal/ntsc force the geometry here; ntsc-in-pal keeps the PAL source and switches later.
    standard = None
    for index, token in enumerate(args):
        if token == "--video-standard" and index + 1 < len(args):
            standard = args[index + 1]
        elif token.startswith("--video-standard="):
            standard = token.partition("=")[2]
    if standard in {"pal", "ntsc"}:
        return standard
    override = os.environ.get("VBS_VIDEO_SYSTEM", "").strip().lower()
    if override in {"ntsc", "pal"}:
        return override
    return "pal"


def _apply_video_system(video_system: str) -> str:
    global VIDEO_SYSTEM, FRAME_HEIGHT, BLOCKS_PER_FRAME, FRAMES_PER_TRACK, CENTER_CROP_2X_HEIGHT

    VIDEO_SYSTEM = _normalize_video_system(video_system)
    if VIDEO_SYSTEM == "ntsc":
        FRAME_HEIGHT = 221
        BLOCKS_PER_FRAME = 13
        FRAMES_PER_TRACK = 8
    else:
        FRAME_HEIGHT = 272
        BLOCKS_PER_FRAME = 16
        FRAMES_PER_TRACK = 6
    CENTER_CROP_2X_HEIGHT = FRAME_HEIGHT * 2
    return VIDEO_SYSTEM


def set_video_system(video_system: str) -> str:
    normalized = _normalize_video_system(video_system)
    os.environ["VBS_VIDEO_SYSTEM"] = normalized
    return _apply_video_system(normalized)


VIDEO_SYSTEM = "pal"

FRAME_WIDTH = 352
BLOCK_HEIGHT = 17
TRACK_REPEAT_COUNT = 3
BYTES_PER_LINE = FRAME_WIDTH // 8
SECTORS_PER_TRACK = 11
BLOCKS_PER_TRACK = 94
SECTOR_SIZE = 0x440
SYNC = 0x4489

CENTER_CROP_2X_WIDTH = FRAME_WIDTH * 2
CENTER_CROP_2X_HEIGHT = 0

_apply_video_system(_select_video_system())

FIRSTBLOCKSYNC = 0x44
TRACKSYNC = 0x55
BACKUPSYNC = 0x33
ERRORSYNC = 0x66
HEADERSYNC0 = 0x02
HEADERSYNC1 = 0xCC

FIRSTBLOCK_LINE = bytes(
    [
        0xFF,
        0xFF,
        0xFF,
        0x00,
        0xFF,
        0xFF,
        0xFF,
        0x00,
        0xFF,
        0xFF,
        0x00,
        0xFF,
        0xFF,
        0xFF,
        0x00,
        0xFF,
        0xFF,
        0xFF,
        0x00,
        0xFF,
        0xFF,
        0x00,
        0xFF,
        0xFF,
        0xFF,
        0x00,
        0xFF,
        0xFF,
        0xFF,
        0x00,
        0xFF,
        0xFF,
        0x00,
        0xFF,
        0xFF,
        0xFF,
        0x00,
        0xFF,
        0xFF,
        0xFF,
        0x00,
        0xFF,
        0xFF,
        0x00,
    ]
)

TRACKSYNC_LINE = bytes(
    [
        0xFF,
        0x00,
        0xFF,
        0x00,
        0xFF,
        0x00,
        0xFF,
        0x00,
        0xFF,
        0xFF,
        0x00,
        0xFF,
        0x00,
        0xFF,
        0x00,
        0xFF,
        0x00,
        0xFF,
        0x00,
        0xFF,
        0xFF,
        0x00,
        0xFF,
        0x00,
        0xFF,
        0x00,
        0xFF,
        0x00,
        0xFF,
        0x00,
        0xFF,
        0xFF,
        0x00,
        0xFF,
        0x00,
        0xFF,
        0x00,
        0xFF,
        0x00,
        0xFF,
        0x00,
        0xFF,
        0xFF,
        0x00,
    ]
)

BACKUPSYNC_LINE = bytes(
    [
        0xFF,
        0x00,
        0x00,
        0xFF,
        0xFF,
        0x00,
        0x00,
        0xFF,
        0xFF,
        0xFF,
        0x00,
        0xFF,
        0x00,
        0x00,
        0xFF,
        0xFF,
        0x00,
        0x00,
        0xFF,
        0xFF,
        0xFF,
        0x00,
        0xFF,
        0x00,
        0x00,
        0xFF,
        0xFF,
        0x00,
        0x00,
        0xFF,
        0xFF,
        0xFF,
        0x00,
        0xFF,
        0x00,
        0x00,
        0xFF,
        0xFF,
        0x00,
        0x00,
        0xFF,
        0xFF,
        0xFF,
        0x00,
    ]
)

ERRORSYNC_LINE = bytes.fromhex(
    "ffff0000ffff0000ffffffffff0000ffff0000ffff00ffff0000ffff0000ffffffffff0000ffff0000ffffff"
)

SYNC_PATTERNS = {
    "firstblock": FIRSTBLOCK_LINE,
    "track": TRACKSYNC_LINE,
    "backup": BACKUPSYNC_LINE,
    "error": ERRORSYNC_LINE,
}
