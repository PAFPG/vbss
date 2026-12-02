from __future__ import annotations

from vbsdecode import console_colors


class _FakeTty:
    def isatty(self) -> bool:
        return True


def test_paint_disables_color_when_no_color_is_set(monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")

    assert console_colors._paint("hello", "ok", stream=_FakeTty()) == "hello"


def test_supports_color_enables_windows_virtual_terminal(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setattr(console_colors.os, "name", "nt")
    monkeypatch.setattr(console_colors, "_enable_windows_virtual_terminal", lambda stream: True)

    assert console_colors._supports_color(_FakeTty()) is True


def test_supports_color_disables_when_windows_virtual_terminal_fails(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setattr(console_colors.os, "name", "nt")
    monkeypatch.setattr(console_colors, "_enable_windows_virtual_terminal", lambda stream: False)

    assert console_colors._supports_color(_FakeTty()) is False


def test_fmt_elapsed_shows_hours_after_sixty_minutes():
    assert console_colors._fmt_elapsed(6740.4) == "01:52:20.400s"


def test_fmt_elapsed_omits_leading_hours_for_subhour_values():
    assert console_colors._fmt_elapsed(37.72) == "00:37.720s"
    assert console_colors._fmt_elapsed(1932.0) == "32:12.000s"
