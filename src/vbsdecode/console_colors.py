from __future__ import annotations

import os
import sys

_ANSI_RESET = "\x1b[0m"
_ANSI_COLORS = {
    "frame": "\x1b[34m",
    "light-blue": "\x1b[94m",
    "light-yellow": "\x1b[93m",
    "light-red": "\x1b[91m",
    "track": "\x1b[33m",
    "selected": "\x1b[92m",
    "ok": "\x1b[32m",
    "bad": "\x1b[31m",
    "duplicate": "\x1b[90m",
    "timestamp": "\x1b[90m",
    "progress": "\x1b[97m",
}

_WINDOWS_VT_ENABLED: set[int] = set()


def _enable_windows_virtual_terminal(stream) -> bool:
    if os.name != "nt":
        return True
    try:
        fileno = stream.fileno()
    except (AttributeError, OSError, ValueError):
        return False
    if fileno in _WINDOWS_VT_ENABLED:
        return True

    try:
        import ctypes
        import msvcrt

        kernel32 = ctypes.windll.kernel32
        handle = msvcrt.get_osfhandle(fileno)
        mode = ctypes.c_uint()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)) == 0:
            return False
        enabled_mode = mode.value | 0x0004
        if kernel32.SetConsoleMode(handle, enabled_mode) == 0:
            return False
    except (AttributeError, ImportError, OSError):
        return False

    _WINDOWS_VT_ENABLED.add(fileno)
    return True


def _supports_color(stream=None) -> bool:
    stream = sys.stdout if stream is None else stream
    if os.environ.get("NO_COLOR"):
        return False
    if not bool(getattr(stream, "isatty", lambda: False)()):
        return False
    if os.name == "nt":
        return _enable_windows_virtual_terminal(stream)
    return True


def _paint(text: str, role: str, *, stream=None) -> str:
    if not text or not _supports_color(stream):
        return text
    return f"{_ANSI_COLORS[role]}{text}{_ANSI_RESET}"


def _stream_supports_text(stream, text: str) -> bool:
    stream = sys.stdout if stream is None else stream
    encoding = getattr(stream, "encoding", None)
    if not encoding:
        return True
    try:
        text.encode(encoding)
    except (LookupError, UnicodeEncodeError):
        return False
    return True


def _fmt_elapsed(elapsed: float) -> str:
    total_ms = max(0, int(round(elapsed * 1000)))
    hours, rem_ms = divmod(total_ms, 3_600_000)
    minutes, rem_ms = divmod(rem_ms, 60_000)
    seconds, milliseconds = divmod(rem_ms, 1_000)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{milliseconds:03d}s"
    return f"{minutes:02d}:{seconds:02d}.{milliseconds:03d}s"


def _fmt_time_taken(elapsed: float) -> str:
    total_ms = max(0, int(round(elapsed * 1000)))
    minutes, rem_ms = divmod(total_ms, 60_000)
    seconds, milliseconds = divmod(rem_ms, 1_000)
    return f"{minutes:02d}m {seconds:02d}s {milliseconds:03d}ms"


def _progress_bar(completed: int, total: int, *, width: int = 20, stream=None) -> str:
    """Return a ``█████░░░░░ 40%`` style progress string."""
    total = max(1, total)
    completed = max(0, min(completed, total))
    pct = completed * 100 // total
    filled = min(width, completed * width // total)
    if _stream_supports_text(stream, "█░"):
        filled_char = "█"
        empty_char = "░"
    else:
        filled_char = "#"
        empty_char = "-"
    return filled_char * filled + empty_char * (width - filled) + f" {pct}%"


def _progress_message(label: str, completed: int, total: int, *, width: int = 20, stream=None) -> str:
    return f"{label}: {_progress_bar(completed, total, width=width, stream=stream)}"
