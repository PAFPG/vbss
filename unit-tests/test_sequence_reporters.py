from __future__ import annotations

from io import StringIO
from types import SimpleNamespace

from vbsdecode import _sequence_reporters as sequence_reporters
from vbsdecode.console_colors import _progress_message


class _InteractiveStream(StringIO):
    def isatty(self) -> bool:
        return True


def test_console_sequence_reporter_progress_shows_frame_total_and_percent():
    stream = _InteractiveStream()
    reporter = sequence_reporters.ConsoleSequenceReporter(
        source=SimpleNamespace(), stream=stream, progress_interval=1, show_timestamps=False
    )

    reporter.progress(frame_nr=1243, current_index=1575, total_frames=3500)

    assert stream.getvalue() == f"\r[1243] {_progress_message('Analyzing frames', 1575, 3500)}"


def test_console_sequence_reporter_progress_is_throttled_to_interval_and_final_frame():
    stream = _InteractiveStream()
    reporter = sequence_reporters.ConsoleSequenceReporter(
        source=SimpleNamespace(), stream=stream, show_timestamps=False
    )

    reporter.progress(frame_nr=1000, current_index=1, total_frames=3500)
    first = stream.getvalue()
    assert first == f"\r[1000] {_progress_message('Analyzing frames', 1, 3500)}"

    reporter.progress(frame_nr=1057, current_index=58, total_frames=3500)
    second = stream.getvalue()
    assert second.endswith(f"\r[1057] {_progress_message('Analyzing frames', 58, 3500)}")

    reporter.progress(frame_nr=1099, current_index=100, total_frames=3500)
    third = stream.getvalue()
    assert third.endswith(f"\r[1099] {_progress_message('Analyzing frames', 100, 3500)}")

    reporter.progress(frame_nr=4499, current_index=3500, total_frames=3500)
    final = stream.getvalue()
    assert f"\r[4499] {_progress_message('Analyzing frames', 3500, 3500)}" in final
    assert final.endswith("\r")
    assert not final.endswith("100%")


def test_console_sequence_reporter_respects_scan_window_progress_indices():
    source = SimpleNamespace(frame_numbers=lambda: [100, 200, 300, 400, 500])
    stream = _InteractiveStream()
    reporter = sequence_reporters.ConsoleSequenceReporter(
        source=source,
        stream=stream,
        progress_interval=1,
        show_timestamps=False,
        scan_window=(200, 400),
    )

    reporter.progress(frame_nr=300, current_index=1, total_frames=999)

    assert stream.getvalue() == f"\r[300] {_progress_message('Analyzing frames', 2, 3)}"


def test_console_sequence_reporter_hides_messages_when_disabled():
    stream = _InteractiveStream()
    detection = SimpleNamespace(
        parsed=SimpleNamespace(type_name="AmigaDOS Floppy", name="Disk", type_code=2, date_text=None)
    )
    reporter = sequence_reporters.ConsoleSequenceReporter(
        source=SimpleNamespace(),
        stream=stream,
        progress_interval=1,
        show_timestamps=False,
        show_messages=False,
    )

    reporter.progress(frame_nr=1243, current_index=1, total_frames=3500)
    reporter.info(1243, "hidden")
    reporter.event(1243, "hidden")
    reporter.header_found(1243, detection)

    assert stream.getvalue() == f"\r[1243] {_progress_message('Analyzing frames', 1, 3500)}"


def test_console_sequence_reporter_progress_shows_timestamp_when_enabled():
    source = SimpleNamespace(video_time_seconds=lambda frame_nr: 37.72)
    stream = _InteractiveStream()
    reporter = sequence_reporters.ConsoleSequenceReporter(
        source=source, stream=stream, progress_interval=1, show_timestamps=True
    )

    reporter.progress(frame_nr=1886, current_index=1887, total_frames=113396)

    assert stream.getvalue() == f"\r[1886, 00:37.720s] {_progress_message('Analyzing frames', 1887, 113396)}"


def test_console_sequence_reporter_progress_shows_timestamp_and_wall_when_enabled(monkeypatch):
    source = SimpleNamespace(video_time_seconds=lambda frame_nr: 37.72)
    stream = _InteractiveStream()
    reporter = sequence_reporters.ConsoleSequenceReporter(
        source=source,
        stream=stream,
        progress_interval=1,
        show_timestamps=True,
        show_wall_time=True,
        start_time=10.0,
    )
    monkeypatch.setattr(sequence_reporters.time, "perf_counter", lambda: 12.5)

    reporter.progress(frame_nr=1886, current_index=1887, total_frames=113396)

    assert (
        stream.getvalue()
        == f"\r[1886, 00:37.720s, +00:02.500s wall] {_progress_message('Analyzing frames', 1887, 113396)}"
    )


def test_console_sequence_reporter_info_uses_absolute_video_time_when_available():
    stream = StringIO()
    reporter = sequence_reporters.ConsoleSequenceReporter(
        source=SimpleNamespace(video_time_seconds=lambda frame_nr: frame_nr / 25.0),
        stream=stream,
        show_timestamps=True,
    )

    reporter.info(48300, "Detected ERRORSYNC interruption marker")

    assert stream.getvalue() == "[48300, 32:12.000s] Detected ERRORSYNC interruption marker\n"


def test_console_sequence_reporter_info_includes_wall_when_requested(monkeypatch):
    stream = StringIO()
    reporter = sequence_reporters.ConsoleSequenceReporter(
        source=SimpleNamespace(video_time_seconds=lambda frame_nr: frame_nr / 25.0),
        stream=stream,
        show_timestamps=True,
        show_wall_time=True,
        start_time=5.0,
    )
    monkeypatch.setattr(sequence_reporters.time, "perf_counter", lambda: 9.25)

    reporter.info(48300, "Detected ERRORSYNC interruption marker")

    assert stream.getvalue() == "[48300, 32:12.000s, +00:04.250s wall] Detected ERRORSYNC interruption marker\n"


def test_console_sequence_reporter_info_omits_prefix_when_video_time_is_unknown():
    stream = StringIO()
    reporter = sequence_reporters.ConsoleSequenceReporter(
        source=SimpleNamespace(video_time_seconds=lambda frame_nr: None),
        stream=stream,
        show_timestamps=True,
    )

    reporter.info(48300, "Detected ERRORSYNC interruption marker")

    assert stream.getvalue() == "Detected ERRORSYNC interruption marker\n"


def test_console_sequence_reporter_progress_omits_wall_clock_when_video_time_is_unknown():
    stream = _InteractiveStream()
    reporter = sequence_reporters.ConsoleSequenceReporter(
        source=SimpleNamespace(video_time_seconds=lambda frame_nr: None),
        stream=stream,
        progress_interval=1,
        show_timestamps=True,
    )

    reporter.progress(frame_nr=1886, current_index=1887, total_frames=113396)

    assert stream.getvalue() == f"\r{_progress_message('Analyzing frames', 1887, 113396)}"


def test_console_sequence_reporter_progress_switches_to_active_status_message():
    source = SimpleNamespace(
        video_time_seconds=lambda frame_nr: 6740.4, display_frame_id=lambda frame_nr: f"{frame_nr}A"
    )
    stream = _InteractiveStream()
    reporter = sequence_reporters.ConsoleSequenceReporter(
        source=source, stream=stream, progress_interval=1, show_timestamps=True
    )

    reporter.progress(frame_nr=228510, current_index=31, total_frames=100)
    reporter.event(228510, "Searching for backup header...")

    assert stream.getvalue().endswith(
        f"\r[228510A, 01:52:20.400s] {_progress_message('Searching for backup header', 31, 100)}"
    )


def test_console_sequence_reporter_event_updates_progress_label_for_followup_progress():
    stream = _InteractiveStream()
    reporter = sequence_reporters.ConsoleSequenceReporter(
        source=SimpleNamespace(), stream=stream, show_timestamps=False
    )

    reporter.progress(frame_nr=1000, current_index=1, total_frames=3500)
    reporter.event(1000, "Tuning data-only start...")
    reporter.progress(frame_nr=1057, current_index=58, total_frames=3500)

    assert stream.getvalue().endswith(f"\r[1057] {_progress_message('Tuning data-only start', 58, 3500)}")


def test_console_sequence_reporter_progress_is_suppressed_when_disabled():
    stream = _InteractiveStream()
    reporter = sequence_reporters.ConsoleSequenceReporter(
        source=SimpleNamespace(video_time_seconds=lambda frame_nr: 1.0),
        stream=stream,
        show_timestamps=True,
        show_progress=False,
    )

    reporter.progress(frame_nr=12, current_index=1, total_frames=10)

    assert stream.getvalue() == ""


def test_brief_recovery_progress_reporter_renders_compact_progress_bar():
    stream = _InteractiveStream()
    reporter = sequence_reporters._BriefRecoveryProgressReporter(stream=stream)

    reporter.update(4, 10)

    assert stream.getvalue() == f"\r{_progress_message('Recovering tracks', 4, 10)}"


def test_console_sequence_reporter_header_found_floppy_is_single_line_without_date():
    stream = StringIO()
    reporter = sequence_reporters.ConsoleSequenceReporter(
        source=SimpleNamespace(), stream=stream, show_timestamps=False
    )
    detection = SimpleNamespace(
        parsed=SimpleNamespace(type_code=2, type_name="AmigaDOS Floppy", name="NDOS", date_text=None)
    )

    reporter.header_found(12, detection)

    assert stream.getvalue() == "[12] Backup header found (AmigaDOS Floppy): NDOS\n"


def test_console_sequence_reporter_header_found_uses_unknown_for_blank_name():
    stream = StringIO()
    reporter = sequence_reporters.ConsoleSequenceReporter(
        source=SimpleNamespace(), stream=stream, show_timestamps=False
    )
    detection = SimpleNamespace(
        parsed=SimpleNamespace(type_code=2, type_name="AmigaDOS Floppy", name="   ", date_text=None)
    )

    reporter.header_found(12, detection)

    assert stream.getvalue() == "[12] Backup header found (AmigaDOS Floppy): Unknown\n"


def test_console_sequence_reporter_header_found_file_backup_keeps_date_when_present():
    stream = StringIO()
    reporter = sequence_reporters.ConsoleSequenceReporter(
        source=SimpleNamespace(), stream=stream, show_timestamps=False
    )
    detection = SimpleNamespace(
        parsed=SimpleNamespace(
            type_code=1, type_name="FileSystem Standard", name="Workbench", date_text="1993-01-01 12:00:00"
        )
    )

    reporter.header_found(7, detection)

    assert (
        stream.getvalue()
        == "[7] Backup header found (FileSystem Standard): Workbench\n\tBackup date: 1993-01-01 12:00:00\n"
    )


def test_fast_chunk_progress_reports_attempts_that_fail_before_any_progress():
    stream = _InteractiveStream()
    display = sequence_reporters._FastChunkProgressDisplay(stream=stream, total_attempts=2)

    display.attempt_failed()
    display.correcting(1, 2)
    display.attempt_failed()

    lines = stream.getvalue().split("\n")
    assert lines[0] == "\r  Chunk decoding attempt #1 was not successful, retrying..."
    assert "(attempt #2/2)" in lines[1]
    assert lines[1].split("\r")[-1].rstrip() == "  Chunk decoding attempt #2 was not successful."
