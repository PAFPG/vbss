from __future__ import annotations

import json
import re
import sys
from collections.abc import Sequence
from io import StringIO
from pathlib import Path

from ._cli_presentation import _PROGRAM_VERSION
from .console_colors import _paint

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*m")
# Progress bars may carry a counter suffix, e.g. "Collecting blocks: ###- 25% (12/48) (attempt #1/9)".
_PROGRESS_LINE_RE = re.compile(r"\r(?P<label>[^\r\n]+?): [#\-\u2588\u2591]+ \d+%[^\r\n]*")
# Frame prefix of scan progress ("[123A, 00:04.920s] Analyzing frames"); it changes on every update.
_FRAME_PREFIX_RE = re.compile(r"^\[[^\]\r\n]*\] ")


def _log_invocation_header(log_file) -> None:
    log_file.write(f"{_PROGRAM_VERSION}\n")
    log_file.write(f"Command: {' '.join(sys.argv)}\n")
    log_file.write("\n")
    log_file.flush()


def _build_index_invocation(args, *, effective_options: dict[str, object] | None = None) -> dict[str, object]:
    return json.loads(
        json.dumps(
            {
                "argv": list(sys.argv),
                "working_directory": str(Path.cwd()),
                "options": vars(args),
                "effective_options": effective_options,
            },
            default=str,
        )
    )


class _TeeWriter:
    def __init__(self, stream, log_file):
        self._stream = stream
        self._log = log_file
        self._progress_label: str | None = None

    def write(self, data: str) -> int:
        log_data = _ANSI_ESCAPE_RE.sub("", data)
        progress = _PROGRESS_LINE_RE.fullmatch(log_data)
        if progress is not None:
            label = progress.group("label")
            label_key = _FRAME_PREFIX_RE.sub("", label)
            if label_key != self._progress_label:
                self._log.write(f"{label}...\n")
            self._progress_label = label_key
        elif log_data.startswith("\r") and not log_data.strip():
            self._progress_label = None
        else:
            self._log.write(log_data.lstrip("\r"))
            if log_data.strip():
                self._progress_label = None
        return self._stream.write(data)

    def flush(self) -> None:
        self._stream.flush()
        self._log.flush()

    def __getattr__(self, name):
        return getattr(self._stream, name)


def _unique_output_path_with_companion_suffixes(
    output_path: Path,
    companion_suffixes: Sequence[str] = (),
    *,
    output_stem,
    output_suffix,
) -> Path:
    candidate_index = 0
    while True:
        if candidate_index == 0:
            candidate = output_path
        else:
            candidate = output_path.with_name(
                f"{output_stem(output_path)} ({candidate_index}){output_suffix(output_path)}"
            )
        companion_conflict = any(candidate.with_suffix(suffix).exists() for suffix in companion_suffixes)
        if not candidate.exists() and not companion_conflict:
            return candidate
        candidate_index += 1


class _SplitBackupOutputCapture:
    """Tee stdout/stderr into a buffer for the per-backup log; yields ``None`` when disabled.

    A class instead of ``@contextmanager``: contextlib re-assigns ``__traceback__`` on exceptions passing through,
    which fails for frozen-dataclass exceptions such as ``FileBackupResumeSignal``.
    """

    def __init__(self, enabled: bool) -> None:
        self._enabled = enabled
        self._original_streams = None

    def __enter__(self) -> StringIO | None:
        if not self._enabled:
            return None
        capture_buffer = StringIO()
        self._original_streams = (sys.stdout, sys.stderr)
        sys.stdout = _TeeWriter(sys.stdout, capture_buffer)
        sys.stderr = _TeeWriter(sys.stderr, capture_buffer)
        return capture_buffer

    def __exit__(self, *_exc_info) -> bool:
        if self._original_streams is not None:
            sys.stdout, sys.stderr = self._original_streams
            self._original_streams = None
        return False


def _capture_split_backup_output(enabled: bool) -> _SplitBackupOutputCapture:
    return _SplitBackupOutputCapture(enabled)


def _write_split_backup_log(log_path: Path, log_text: str, *, log_invocation_header) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        log_invocation_header(log_file)
        log_file.write(log_text)
        log_file.flush()


def _file_backup_restore_handler(
    type_code: int,
    *,
    restore_standard_filesystem_backup,
    restore_fast_filesystem_backup,
    restore_fast_compressed_filesystem_backup,
):
    return {
        1: restore_standard_filesystem_backup,
        5: restore_fast_filesystem_backup,
        6: restore_fast_compressed_filesystem_backup,
    }.get(type_code)


def _display_backup_label(label: str | None, *, interrupted: bool = False, normalize_disk_label) -> str:
    display_label = normalize_disk_label(label)
    if interrupted:
        return f"{display_label} [interrupted]"
    return display_label


def _print_legacy_vbss_warning(input_path: Path, dump) -> None:
    source_version = dump.source_version
    if source_version is None:
        return
    source_path = dump.source_path or "the source video"
    print(
        _paint(
            f"Warning: {input_path} was created by a previous VBSS version ({source_version}) and may not contain "
            f"all information. Reprocess the source video ({source_path}) when possible.",
            "track",
            stream=sys.stderr,
        ),
        file=sys.stderr,
    )
