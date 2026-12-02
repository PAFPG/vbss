from __future__ import annotations

import sys

from .adfw_identification import AdfwBuildProgress, AdfwIndex, AdfwQueryTimings, load_or_build_adfw_index
from .console_colors import _paint, _progress_message
from .disk_identification import TosecBuildProgress, TosecIndex, TosecQueryTimings, load_or_build_tosec_index


class _TosecIndexBuildProgressReporter:
    def __init__(self, *, stream, enabled: bool) -> None:
        self._stream = stream
        self._enabled = enabled
        self._interactive = enabled and bool(getattr(stream, "isatty", lambda: False)())
        self._line_length = 0
        self._last_progress: TosecBuildProgress | None = None
        self._started = False

    def __call__(self, progress: TosecBuildProgress) -> None:
        if not self._enabled:
            return
        self._last_progress = progress
        completed = progress.completed_steps if progress.total_steps > 0 else progress.current_file
        total = progress.total_steps if progress.total_steps > 0 else progress.total_files
        label = "Creating TOSEC cache..."
        message = _progress_message(label, completed, total, stream=self._stream)
        if self._interactive:
            padded = message.ljust(self._line_length)
            self._stream.write(f"\r{_paint(padded, 'progress', stream=self._stream)}")
            self._stream.flush()
            self._line_length = max(self._line_length, len(message))
            return
        if not self._started:
            self._stream.write("Creating TOSEC cache...\n")
            self._started = True
        self._stream.write(f"  {message} ({progress.source_path.name})\n")
        self._stream.flush()

    def finish(self) -> None:
        if not self._enabled or self._last_progress is None:
            return
        progress = self._last_progress
        if self._interactive and self._line_length:
            self._stream.write("\r" + " " * self._line_length + "\r")
            self._stream.flush()
            self._line_length = 0
            return
        self._stream.write(
            f"  TOSEC cache ready: {_paint(str(progress.entry_count), 'ok', stream=self._stream)} entries from "
            f"{_paint(str(progress.total_files), 'track', stream=self._stream)} files\n"
        )
        self._stream.flush()
        self._line_length = 0


class _AdfwIndexBuildProgressReporter:
    def __init__(self, *, stream, enabled: bool) -> None:
        self._stream = stream
        self._enabled = enabled
        self._interactive = enabled and bool(getattr(stream, "isatty", lambda: False)())
        self._line_length = 0
        self._last_progress: AdfwBuildProgress | None = None
        self._notified_loading = False
        self._started = False

    def notify_loading(self) -> None:
        if not self._enabled:
            return
        self._notified_loading = True
        message = "Loading ADF-W cache..."
        if self._interactive:
            padded = message.ljust(self._line_length)
            self._stream.write(f"\r{_paint(padded, 'progress', stream=self._stream)}")
            self._stream.flush()
            self._line_length = max(self._line_length, len(message))
            return
        self._stream.write(message + "\n")
        self._stream.flush()

    def __call__(self, progress: AdfwBuildProgress) -> None:
        if not self._enabled:
            return
        self._last_progress = progress
        completed = progress.completed_steps if progress.total_steps > 0 else progress.current_file
        total = progress.total_steps if progress.total_steps > 0 else progress.total_files
        label = "Creating ADF-W cache..."
        message = _progress_message(label, completed, total, stream=self._stream)
        if self._interactive:
            padded = message.ljust(self._line_length)
            self._stream.write(f"\r{_paint(padded, 'progress', stream=self._stream)}")
            self._stream.flush()
            self._line_length = max(self._line_length, len(message))
            return
        if not self._started:
            self._stream.write("Creating ADF-W cache...\n")
            self._started = True
        self._stream.write(f"  {message} ({progress.source_path.name})\n")
        self._stream.flush()

    def finish(self) -> None:
        if not self._enabled:
            return
        if self._last_progress is not None:
            progress = self._last_progress
            if self._interactive and self._line_length:
                self._stream.write("\r" + " " * self._line_length + "\r")
                self._stream.flush()
                self._line_length = 0
                return
            self._stream.write(
                f"  ADF-W cache ready: {_paint(str(progress.entry_count), 'ok', stream=self._stream)} entries from "
                f"{_paint(str(progress.total_files), 'track', stream=self._stream)} files\n"
            )
            self._stream.flush()
            self._line_length = 0
            return
        if self._interactive and self._notified_loading and self._line_length:
            self._stream.write("\r" + " " * self._line_length + "\r")
            self._stream.flush()
            self._line_length = 0


def _preload_identification_indexes(
    *,
    identify_disk: bool,
    brief: bool,
    preload_adfw: bool = True,
    stream=None,
    tosec_timings: TosecQueryTimings | None = None,
    adfw_timings: AdfwQueryTimings | None = None,
    load_tosec_index=load_or_build_tosec_index,
    load_adfw_index=load_or_build_adfw_index,
) -> tuple[TosecIndex | None, AdfwIndex | None]:
    if not identify_disk:
        return None, None

    stream = sys.stdout if stream is None else stream
    preloaded_tosec_index: TosecIndex | None = None
    preloaded_adfw_index: AdfwIndex | None = None

    tosec_preload_reporter = _TosecIndexBuildProgressReporter(stream=stream, enabled=not brief)
    try:
        preloaded_tosec_index = load_tosec_index(progress=tosec_preload_reporter, timings=tosec_timings)
    except Exception:
        tosec_preload_reporter.finish()
    else:
        tosec_preload_reporter.finish()

    if not preload_adfw:
        return preloaded_tosec_index, None

    adfw_preload_reporter = _AdfwIndexBuildProgressReporter(stream=stream, enabled=not brief)
    try:
        preloaded_adfw_index = load_adfw_index(
            progress=adfw_preload_reporter,
            on_cache_load=adfw_preload_reporter.notify_loading,
            timings=adfw_timings,
        )
    except Exception:
        adfw_preload_reporter.finish()
    else:
        adfw_preload_reporter.finish()

    return preloaded_tosec_index, preloaded_adfw_index
