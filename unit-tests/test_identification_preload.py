from __future__ import annotations

from io import StringIO
from pathlib import Path

from vbsdecode import _identification_preload as identification_preload
from vbsdecode.console_colors import _progress_message
from vbsdecode.disk_identification import TosecBuildProgress


class _InteractiveStream(StringIO):
    def isatty(self) -> bool:
        return True


def test_tosec_index_build_progress_reporter_finish_clears_interactive_progress_line() -> None:
    stream = _InteractiveStream()
    reporter = identification_preload._TosecIndexBuildProgressReporter(stream=stream, enabled=True)

    reporter(
        TosecBuildProgress(
            current_file=3,
            total_files=3,
            source_path=Path("sample.dat"),
            entry_count=42,
        )
    )
    reporter.finish()

    expected = _progress_message("Creating TOSEC cache...", 3, 3)
    assert stream.getvalue().endswith("\r" + " " * len(expected) + "\r")
    assert "TOSEC cache ready" not in stream.getvalue()
