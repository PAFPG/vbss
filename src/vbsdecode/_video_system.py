from __future__ import annotations

import re

from . import constants as _constants

_VIDEO_INFO_DIMENSIONS_RE = re.compile(r"^\s*(\d+)x(\d+)\b")
_PAL_VIDEO_SYSTEM_RATIOS = (1.25, 2.5)
_NTSC_VIDEO_SYSTEM_RATIOS = (1.5, 3.0)


def _ratio_distance(ratio: float, candidates: tuple[float, ...]) -> float:
    return min(abs(ratio - candidate) for candidate in candidates)


def _detect_video_system_from_dimensions(width: int, height: int) -> str | None:
    if width <= 0 or height <= 0:
        return None
    ratio = float(width) / float(height)
    pal_distance = _ratio_distance(ratio, _PAL_VIDEO_SYSTEM_RATIOS)
    ntsc_distance = _ratio_distance(ratio, _NTSC_VIDEO_SYSTEM_RATIOS)
    return "pal" if pal_distance <= ntsc_distance else "ntsc"


def _detect_video_system_from_video_info(video_info: str) -> tuple[str | None, int | None, int | None, float | None]:
    match = _VIDEO_INFO_DIMENSIONS_RE.match(video_info)
    if match is None:
        return None, None, None, None
    width = int(match.group(1))
    height = int(match.group(2))
    detected = _detect_video_system_from_dimensions(width, height)
    if detected is None:
        return None, width, height, None
    return detected, width, height, float(width) / float(height)


def _format_opened_video_info(
    video_info: str,
    *,
    detected_video_system: str | None,
    video_width: int | None,
    video_height: int | None,
    video_ratio: float | None,
) -> str:
    if detected_video_system is None or video_width is None or video_height is None or video_ratio is None:
        return video_info
    dimensions = f"{video_width}x{video_height}"
    if not video_info.startswith(dimensions):
        return video_info
    return (
        f"{dimensions} (ratio {video_ratio:.2f}, assuming {detected_video_system.upper()})"
        f"{video_info[len(dimensions) :]}"
    )


def _configure_video_system(video_system: str) -> str:
    return _constants.set_video_system(video_system)
