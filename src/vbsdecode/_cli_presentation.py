from __future__ import annotations

import platform

from ._package_version import _display_package_version
from .console_colors import _paint

_PROGRAM_NAME = "Video Backup System Salvager"
_RELEASE_DATE = "06.10.2026"
_PROGRAM_VERSION_TITLE = f"{_PROGRAM_NAME} v{_display_package_version()}"
_PROGRAM_VERSION_SUFFIX = (
    f", ({_RELEASE_DATE}), Python application [CPython; {platform.architecture()[0]}], MIT License"
)
_PROGRAM_VERSION = f"{_PROGRAM_VERSION_TITLE}{_PROGRAM_VERSION_SUFFIX}"


def _no_args_usage_header(*, program_title: str | None = None) -> str:
    logo = _paint(
        " ___  _   ___ ___  ___\n"
        "| _ \\/_\\ | __| _ \\/ __|\n"
        "|  _/ _ \\| _||  _/ (_ |\n"
        "|_|/_/ \\_\\_| |_|  \\___|.pl proudly presents",
        "light-blue",
    )
    title = _paint(_PROGRAM_VERSION_TITLE if program_title is None else program_title, "light-yellow")
    return (
        f"{logo}\n\n"
        f"{title}{_PROGRAM_VERSION_SUFFIX}\n"
        "Vibe-coded by ZeeWolf (zeewolf16@gmail.com) of Polish Amiga Floppy Preservation Group\n"
    )
