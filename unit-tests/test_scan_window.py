from __future__ import annotations

import argparse

import pytest

from vbsdecode import _scan_window


def test_parse_scan_timecode_accepts_hms_and_fractional_seconds():
    assert _scan_window._parse_scan_timecode("00:10:00") == 600.0
    assert _scan_window._parse_scan_timecode("1:02:03.500") == 3723.5
    assert _scan_window._parse_scan_timecode("90") == 90.0


@pytest.mark.parametrize("value", ("nan", "inf", "-inf", "00:00:nan", "00:00:inf"))
def test_parse_scan_timecode_rejects_non_finite_values(value: str):
    with pytest.raises(argparse.ArgumentTypeError, match="time value must be finite"):
        _scan_window._parse_scan_timecode(value)


def test_parse_non_negative_frame_accepts_zero_and_positive_values():
    assert _scan_window._parse_non_negative_frame("0") == 0
    assert _scan_window._parse_non_negative_frame("123") == 123
