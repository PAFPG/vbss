from __future__ import annotations

import sys
import time

from .amigados_verify import normalize_disk_label
from .console_colors import _fmt_elapsed, _paint, _progress_message
from .png_input import FrameSource


class ConsoleSequenceReporter:
    def __init__(
        self,
        source: FrameSource,
        verbose: bool = False,
        show_timestamps: bool = True,
        show_wall_time: bool = False,
        stream=None,
        start_time: float | None = None,
        progress_interval: int = 1,
        show_messages: bool = True,
        show_progress: bool = True,
        scan_window: tuple[int | None, int | None] | None = None,
    ) -> None:
        self._stream = sys.stdout if stream is None else stream
        self._source = source
        self._verbose = verbose
        self._show_timestamps = show_timestamps
        self._show_wall_time = show_wall_time
        self._start = time.perf_counter() if start_time is None else start_time
        self._interactive = bool(getattr(self._stream, "isatty", lambda: False)())
        self._progress_length = 0
        self._progress_interval = max(1, progress_interval)
        self._show_messages = show_messages
        self._show_progress = show_progress
        self._progress_label = "Analyzing frames"
        self._progress_frame_nr: int | None = None
        self._progress_current_index = 0
        self._progress_total_frames = 0
        scan_start, scan_stop = scan_window if scan_window is not None else (None, None)
        # Precompute global scan-window frame index for accurate multi-backup progress.
        try:
            all_frames = source.frame_numbers() if hasattr(source, "frame_numbers") else []
        except NotImplementedError:
            all_frames = []
        scan_frames = [
            f for f in all_frames if (scan_start is None or f >= scan_start) and (scan_stop is None or f <= scan_stop)
        ]
        if scan_frames:
            self._scan_frame_index: dict[int, int] = {f: i + 1 for i, f in enumerate(scan_frames)}
            self._scan_total_frames: int = len(scan_frames)
        else:
            self._scan_frame_index = {}
            self._scan_total_frames = 0

    def _frame_prefix(self, frame_nr: int) -> str:
        frame_id = (
            self._source.display_frame_id(frame_nr) if hasattr(self._source, "display_frame_id") else str(frame_nr)
        )
        wall_text = f", +{_fmt_elapsed(time.perf_counter() - self._start)} wall" if self._show_wall_time else ""
        if self._show_timestamps:
            vt = self._source.video_time_seconds(frame_nr) if hasattr(self._source, "video_time_seconds") else None
            if vt is not None:
                return f"[{frame_id}, {_fmt_elapsed(vt)}{wall_text}]"
            return ""
        if self._show_wall_time:
            return f"[{frame_id}, +{_fmt_elapsed(time.perf_counter() - self._start)} wall]"
        return f"[{frame_id}]"

    def _prefixed_message(self, frame_nr: int, message: str) -> str:
        prefix = self._frame_prefix(frame_nr)
        return f"{prefix} {message}" if prefix else message

    def _paint_prefixed_message(self, frame_nr: int, message: str, *, message_role: str = "track") -> str:
        prefix = self._frame_prefix(frame_nr)
        prefix_text = f"{_paint(prefix, 'timestamp', stream=self._stream)} " if prefix else ""
        return f"{prefix_text}{_paint(message, message_role, stream=self._stream)}"

    def _fmt(self, frame_nr: int) -> str:
        return self._frame_prefix(frame_nr)

    def _set_progress_label(self, message: str) -> None:
        if message.endswith("..."):
            self._progress_label = message[:-3]
        else:
            self._progress_label = "Analyzing frames"

    def _render_progress(self) -> None:
        if not self._interactive or not self._show_progress:
            return
        if self._progress_frame_nr is None:
            return
        prefix = self._frame_prefix(self._progress_frame_nr)
        message = _progress_message(
            self._progress_label,
            self._progress_current_index,
            self._progress_total_frames,
            stream=self._stream,
        )
        if prefix:
            message = f"{prefix} {message}"
        padded = message
        if len(message) < self._progress_length:
            padded += " " * (self._progress_length - len(message))
        self._stream.write(f"\r{padded}")
        self._stream.flush()
        self._progress_length = len(message)

    def progress(self, frame_nr: int, current_index: int, total_frames: int, frame_name: str | None = None) -> None:
        if not self._interactive or not self._show_progress:
            return
        # Use global scan-window position when available so multi-backup progress
        # doesn't reset to 0% at the start of each backup.
        if self._scan_frame_index:
            global_index = self._scan_frame_index.get(frame_nr, current_index)
            global_total = self._scan_total_frames
        else:
            global_index = current_index
            global_total = total_frames
        if global_index != 1 and global_index != global_total and global_index % self._progress_interval != 0:
            return
        self._progress_frame_nr = frame_nr
        self._progress_current_index = global_index
        self._progress_total_frames = global_total
        self._render_progress()
        if global_index == global_total:
            self.close()
            self._progress_frame_nr = None
            self._progress_current_index = 0
            self._progress_total_frames = 0

    def event(self, frame_nr: int, message: str) -> None:
        """Verbose-only event."""
        if not self._show_messages:
            return
        self._set_progress_label(message)
        if not self._verbose:
            self._render_progress()
            return
        self.close()
        self._stream.write(f"{self._paint_prefixed_message(frame_nr, message)}\n")
        self._stream.flush()

    def info(self, frame_nr: int, message: str) -> None:
        """Always-visible event."""
        if not self._show_messages:
            return
        self._progress_label = "Analyzing frames"
        self.close()
        self._stream.write(f"{self._paint_prefixed_message(frame_nr, message)}\n")
        self._stream.flush()

    def header_found(self, frame_nr: int, detection) -> None:
        """Always-visible backup header event."""
        if not self._show_messages:
            return
        self._progress_label = "Analyzing frames"
        self.close()
        p = detection.parsed
        prefix = self._fmt(frame_nr)
        prefix_text = f"{_paint(prefix, 'timestamp', stream=self._stream)} " if prefix else ""
        header_line = (
            f"{prefix_text}"
            f"{_paint(f'Backup header found ({p.type_name}):', 'track', stream=self._stream)} "
            f"{_paint(normalize_disk_label(getattr(p, 'name', None)), 'ok', stream=self._stream)}"
        )
        date_line = f"\n\tBackup date: {p.date_text}" if p.type_code not in (2, 3) and p.date_text else ""
        self._stream.write(f"{header_line}{date_line}\n")
        self._stream.flush()

    def close(self) -> None:
        if self._interactive and self._progress_length:
            self._stream.write("\r" + (" " * self._progress_length) + "\r")
            self._stream.flush()
        self._progress_length = 0


class _FastChunkProgressDisplay:
    """Inline tty progress bar for a single FAST RS chunk decode.

    Two sequential phases:
      Phase 1 – frame scanning / block collection  (collecting)
      Phase 2 – Reed-Solomon error correction       (correcting)

    Each phase overwrites the same terminal line with ``\\r``.
    Call ``attempt_failed()`` when a bbox attempt fails; it replaces the
    progress line with a notice and increments the attempt counter.
    Call ``close()`` to erase the line after the chunk is done.
    """

    def __init__(self, *, stream=None, width: int = 12, total_attempts: int = 1) -> None:
        self._stream = sys.stdout if stream is None else stream
        self._interactive = bool(getattr(self._stream, "isatty", lambda: False)())
        self._width = max(1, width)
        self._line_length = 0
        self._attempt = 1
        self._total_attempts = max(1, total_attempts)

    def _write(self, message: str) -> None:
        if not self._interactive:
            return
        padded = message.ljust(self._line_length)
        self._stream.write(f"\r{padded}")
        self._stream.flush()
        self._line_length = max(self._line_length, len(message))

    def _attempt_label(self) -> str:
        if self._attempt <= 1 or self._total_attempts <= 1:
            return ""
        return f" (attempt #{self._attempt}/{self._total_attempts})"

    def collecting(self, collected: int, total: int) -> None:
        if not self._interactive:
            return
        message = _progress_message("Collecting blocks", collected, total, width=self._width, stream=self._stream)
        self._write(f"{message} ({collected}/{max(1, total)}){self._attempt_label()}")

    def correcting(self, done: int, total: int) -> None:
        if not self._interactive:
            return
        self._write(
            f"{_progress_message('Correcting Reed-Solomon', done, total, width=self._width, stream=self._stream)}"
            f"{self._attempt_label()}"
        )

    def attempt_failed(self) -> None:
        """Print a one-line failure notice (overwrites the progress line, if any) then
        advance the attempt counter ready for the next attempt."""
        if self._interactive:
            retry_text = ", retrying..." if self._attempt < self._total_attempts else "."
            notice = f"  Chunk decoding attempt #{self._attempt} was not successful{retry_text}"
            self._stream.write(f"\r{notice.ljust(self._line_length)}\n")
            self._stream.flush()
        self._line_length = 0
        self._attempt += 1

    def close(self) -> None:
        if self._interactive and self._line_length:
            self._stream.write("\r" + " " * self._line_length + "\r")
            self._stream.flush()
        self._line_length = 0


class _BriefRecoveryProgressReporter:
    def __init__(self, *, stream=None) -> None:
        self._stream = sys.stdout if stream is None else stream
        self._interactive = bool(getattr(self._stream, "isatty", lambda: False)())
        self._message_length = 0

    def update(self, completed: int, total: int) -> None:
        if not self._interactive or total <= 0:
            return
        message = _progress_message("Recovering tracks", completed, total, stream=self._stream)
        padded = message
        if len(message) < self._message_length:
            padded += " " * (self._message_length - len(message))
        self._stream.write(f"\r{padded}")
        self._stream.flush()
        self._message_length = len(message)

    def close(self) -> None:
        if self._interactive and self._message_length:
            self._stream.write("\r" + (" " * self._message_length) + "\r")
            self._stream.flush()
        self._message_length = 0
