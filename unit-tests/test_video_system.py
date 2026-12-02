from __future__ import annotations

from vbsdecode import _video_system as video_system


def test_detect_video_system_from_dimensions_uses_closest_supported_ratio():
    assert video_system._detect_video_system_from_dimensions(768, 574) == "pal"
    assert video_system._detect_video_system_from_dimensions(768, 484) == "ntsc"
    assert video_system._detect_video_system_from_dimensions(640, 256) == "pal"
    assert video_system._detect_video_system_from_dimensions(640, 213) == "ntsc"
