from __future__ import annotations

import argparse
import math

from .png_input import FrameSource


def _parse_scan_timecode(value: str) -> float:
    parts = value.split(":")
    if not 1 <= len(parts) <= 3:
        raise argparse.ArgumentTypeError(f"invalid time value: {value}")

    try:
        padded_parts = ["0"] * (3 - len(parts)) + parts
        hours, minutes = (int(part) for part in padded_parts[:2])
        seconds = float(padded_parts[2])
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid time value: {value}") from exc

    if not math.isfinite(seconds):
        raise argparse.ArgumentTypeError("time value must be finite")
    if hours < 0 or minutes < 0 or seconds < 0:
        raise argparse.ArgumentTypeError("time value must be non-negative")
    if len(parts) >= 2 and minutes >= 60:
        raise argparse.ArgumentTypeError("minutes must be smaller than 60")
    if len(parts) >= 2 and seconds >= 60:
        raise argparse.ArgumentTypeError("seconds must be smaller than 60")

    return hours * 3600 + minutes * 60 + seconds


def _parse_non_negative_frame(value: str) -> int:
    try:
        frame = int(value, 10)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid frame number: {value}") from exc

    if frame < 0:
        raise argparse.ArgumentTypeError("frame number must be non-negative")

    return frame


class _ScanPositionAction(argparse.Action):
    """``--scan-from``/``--scan-to``: an integer is a 0-based physical frame, a value with ':' a video time.

    The time lands in ``dest`` (seconds) and the frame in ``frame_dest``; the other one is cleared.
    """

    def __init__(self, option_strings, dest, *, frame_dest: str, **kwargs) -> None:
        super().__init__(option_strings, dest, **kwargs)
        self.frame_dest = frame_dest

    def __call__(self, parser, namespace, values, option_string=None) -> None:
        text = str(values).strip()
        try:
            if ":" in text:
                seconds, frame = _parse_scan_timecode(text), None
            else:
                seconds, frame = None, _parse_non_negative_frame(text)
        except argparse.ArgumentTypeError as exc:
            raise argparse.ArgumentError(self, f"{exc} (use a frame number N or a time [HH:]MM:SS[.sss])") from exc
        setattr(namespace, self.dest, seconds)
        setattr(namespace, self.frame_dest, frame)


def _parse_non_negative_int(value: str) -> int:
    try:
        parsed = int(value, 10)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer value: {value}") from exc

    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")

    return parsed


def _parse_positive_int(value: str) -> int:
    parsed = _parse_non_negative_int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _format_scan_timecode(seconds: float) -> str:
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    remainder = seconds - hours * 3600 - minutes * 60
    if remainder.is_integer():
        return f"{hours:02d}:{minutes:02d}:{int(remainder):02d}"
    return f"{hours:02d}:{minutes:02d}:{remainder:06.3f}"


def _resolve_scan_window(
    source: FrameSource,
    parser: argparse.ArgumentParser,
    scan_from_seconds: float | None,
    scan_to_seconds: float | None,
    scan_from_frame: int | None,
    scan_to_frame: int | None,
    *,
    format_scan_timecode=_format_scan_timecode,
) -> tuple[int | None, int | None]:
    if scan_from_seconds is None and scan_to_seconds is None and scan_from_frame is None and scan_to_frame is None:
        return None, None

    if scan_from_seconds is not None and scan_from_frame is not None:
        parser.error("--scan-from takes either a frame number or a time, not both")

    if scan_to_seconds is not None and scan_to_frame is not None:
        parser.error("--scan-to takes either a frame number or a time, not both")

    if scan_from_seconds is not None and scan_to_seconds is not None and scan_from_seconds > scan_to_seconds:
        parser.error("--scan-from must be earlier than or equal to --scan-to")

    if (scan_from_seconds is not None or scan_to_seconds is not None) and not source.supports_time_range:
        parser.error("time values in --scan-from and --scan-to require video input with FPS metadata")

    frame_count = source.frame_count
    if frame_count <= 0:
        parser.error("video contains no frames")

    duration_seconds = source.duration_seconds
    start_frame: int | None = None
    stop_frame: int | None = None

    is_interlaced_scan = bool(
        getattr(source, "scan_mode", None) == "i"
        and getattr(source, "repeated_field_parity", None) is None
        and hasattr(source, "to_interlaced_frame_pair_base")
    )
    last_user_frame = (
        source.to_progressive_frame_number(frame_count - 1)
        if is_interlaced_scan and hasattr(source, "to_progressive_frame_number")
        else frame_count - 1
    )

    if scan_from_seconds is not None:
        start_frame = source.frame_index_from_seconds(scan_from_seconds)
        if start_frame >= frame_count:
            end_text = format_scan_timecode(duration_seconds) if duration_seconds is not None else "end of video"
            parser.error(
                f"--scan-from {format_scan_timecode(scan_from_seconds)} is at or beyond "
                f"the end of the video ({end_text})"
            )
    elif scan_from_frame is not None:
        start_frame = source.to_interlaced_frame_pair_base(scan_from_frame) if is_interlaced_scan else scan_from_frame
        if start_frame >= frame_count:
            parser.error(
                f"--scan-from frame {scan_from_frame} is at or beyond the end of the "
                f"video (last frame: {last_user_frame})"
            )

    if scan_to_seconds is not None:
        stop_frame = min(frame_count - 1, source.frame_index_from_seconds(scan_to_seconds))
    elif scan_to_frame is not None:
        if is_interlaced_scan:
            pair_base = source.to_interlaced_frame_pair_base(scan_to_frame)
            stop_frame = min(frame_count - 1, pair_base + 1)
        else:
            stop_frame = min(frame_count - 1, scan_to_frame)

    if start_frame is not None and stop_frame is not None and start_frame > stop_frame:
        parser.error("the requested scan window does not include any frames")

    return start_frame, stop_frame
