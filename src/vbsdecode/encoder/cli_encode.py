from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

from .._cli_presentation import _no_args_usage_header
from .._package_version import _display_package_version
from ..console_colors import _fmt_elapsed, _paint, _progress_message
from ..constants import set_video_system
from .frame_render import (
    TOOL_SIGNATURE_TEXT,
    VISUAL_HEADER_SECONDS,
    encode_amiga_date,
    physical_track_order,
    render_header_frame,
    render_sync_frame,
    render_track_frames,
    render_visual_header_frame,
)
from .mfm_encode import ADF_TRACK_SIZE, encode_track
from .video_write import write_video

ADF_TRACK_COUNT = 160
ADF_SIZE = ADF_TRACK_COUNT * ADF_TRACK_SIZE
DEFAULT_TRACKSYNC_SYNC_FRAMES = 1
DEFAULT_POST_HEADER_TRACKSYNC_FRAMES = 1
VIDEO_FPS = 50.0
INTERLACED_VIDEO_FPS = VIDEO_FPS / 2
PROGRAM_VERSION = f"Video Backup System Encoder v{_display_package_version()}"
NO_ARGS_USAGE_HEADER = _no_args_usage_header(program_title=PROGRAM_VERSION)


class _DescriptionFirstArgumentParser(argparse.ArgumentParser):
    def format_help(self) -> str:
        formatter = self._get_formatter()

        formatter.add_text(self.description)
        formatter.add_usage(self.usage, self._actions, self._mutually_exclusive_groups)

        for action_group in self._action_groups:
            formatter.start_section(action_group.title)
            formatter.add_text(action_group.description)
            formatter.add_arguments(action_group._group_actions)
            formatter.end_section()

        formatter.add_text(self.epilog)

        return f"{_no_args_usage_header(program_title=PROGRAM_VERSION)}\n{formatter.format_help()}"


class _EncodingProgressDisplay:
    def __init__(self, *, stream) -> None:
        self._stream = stream
        self._active = bool(getattr(stream, "isatty", lambda: False)())
        self._last_message: str | None = None
        self._started_at = time.perf_counter()

    def update(self, completed_frames: int, total_frames: int) -> None:
        total = max(1, total_frames)
        elapsed = _fmt_elapsed(time.perf_counter() - self._started_at)
        base = _progress_message("Encoding video", completed_frames, total, stream=self._stream)
        message = _paint(f"{base} ({completed_frames}/{total}, elapsed {elapsed})", "progress", stream=self._stream)
        if message == self._last_message:
            return
        if self._active:
            print(f"\r{message}", end="", file=self._stream, flush=True)
        else:
            print(message, file=self._stream, flush=True)
        self._last_message = message

    def close(self) -> None:
        if self._active and self._last_message is not None:
            print(file=self._stream, flush=True)


def _default_output_path(input_path: Path) -> Path:
    return input_path.with_suffix(".mkv")


def _total_logical_frames(track_count: int = ADF_TRACK_COUNT) -> int:
    return (
        int(round(VIDEO_FPS * VISUAL_HEADER_SECONDS))
        + DEFAULT_TRACKSYNC_SYNC_FRAMES
        + 1
        + DEFAULT_POST_HEADER_TRACKSYNC_FRAMES
        + track_count * 18
        + 1
    )


def _interlace_frame_pair(first_frame, second_frame):
    interlaced = first_frame.copy()
    interlaced[1::2, :] = second_frame[1::2, :]
    return interlaced


def _iter_interlaced_video_frames(logical_frames):
    pending = None
    for frame in logical_frames:
        if pending is None:
            pending = frame
            continue
        yield _interlace_frame_pair(pending, frame)
        pending = None
    if pending is not None:
        yield _interlace_frame_pair(pending, pending)


def _total_output_frames(*, interlace: bool, track_count: int = ADF_TRACK_COUNT) -> int:
    total = _total_logical_frames(track_count)
    if not interlace:
        return total
    return (total + 1) // 2


def _iter_video_frames(
    adf_bytes: bytes,
    *,
    name: str,
    created_date: datetime,
    encoded_date: tuple[int, int, int],
    comment: str | None,
):
    visual_header = render_visual_header_frame(name, created_date=created_date, comment=comment)
    for _ in range(int(round(VIDEO_FPS * VISUAL_HEADER_SECONDS))):
        yield visual_header
    for _ in range(DEFAULT_TRACKSYNC_SYNC_FRAMES):
        yield render_sync_frame("track")
    yield render_header_frame(name, type_code=2, encoded_date=encoded_date)
    for _ in range(DEFAULT_POST_HEADER_TRACKSYNC_FRAMES):
        yield render_sync_frame("track")

    track_size = ADF_TRACK_SIZE
    for track_nr in physical_track_order(ADF_TRACK_COUNT):
        track_start = track_nr * track_size
        track_bytes = adf_bytes[track_start : track_start + track_size]
        encoded_track = encode_track(track_bytes, track_nr)
        yield from render_track_frames(encoded_track)

    yield render_sync_frame("black")


def _build_frame_stream(
    adf_bytes: bytes,
    *,
    name: str,
    created_date: datetime,
    encoded_date: tuple[int, int, int],
    interlace: bool,
    comment: str | None,
):
    logical_frames = _iter_video_frames(
        adf_bytes,
        name=name,
        created_date=created_date,
        encoded_date=encoded_date,
        comment=comment,
    )
    if not interlace:
        return logical_frames
    return _iter_interlaced_video_frames(logical_frames)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = _DescriptionFirstArgumentParser(
        prog="vbse.py",
        description=_paint("Create Video Backup System floppy videos from ADF disk images.", "selected"),
        add_help=False,
    )
    common_group = parser.add_argument_group(
        "Common options",
        "Encoding controls for Video Backup System compatible floppy videos.",
    )
    common_group.add_argument("-h", "--help", action="help", help="Show this help message and exit")
    common_group.add_argument("input_adf", type=Path, help="Input ADF file (880 KB / 160 tracks)")
    common_group.add_argument("-o", "--output", type=Path, help="Output MKV path")
    common_group.add_argument("--name", help="Backup name stored in the header blocks")
    common_group.add_argument("--comment", help="Optional gray comment shown on the visual header card")
    common_group.add_argument(
        "--interlace",
        action="store_true",
        help="Write PAL interlaced output as 25 container fps / 50 fields per second",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    effective_argv = sys.argv[1:] if argv is None else argv
    if not effective_argv:
        parser.print_help()
        return 0
    args = parser.parse_args(effective_argv)

    set_video_system("pal")

    input_path: Path = args.input_adf
    if not input_path.is_file():
        parser.error(f"input file does not exist: {input_path}")

    adf_bytes = input_path.read_bytes()
    if len(adf_bytes) != ADF_SIZE:
        parser.error(f"expected ADF size {ADF_SIZE} bytes, got {len(adf_bytes)}")

    output_path = args.output if args.output is not None else _default_output_path(input_path)
    backup_name = args.name or input_path.stem
    created_date = datetime.now()
    encoded_date = encode_amiga_date(created_date)
    total_frames = _total_output_frames(interlace=args.interlace)
    progress = _EncodingProgressDisplay(stream=sys.stdout)
    fps = INTERLACED_VIDEO_FPS if args.interlace else VIDEO_FPS

    print(_no_args_usage_header(program_title=PROGRAM_VERSION), end="")
    print()
    print(parser.description)
    print()
    mode_text = "interlaced PAL (25 fps container / 50 fields/s)" if args.interlace else "progressive PAL (50 fps)"
    print(
        f"Encoding {_paint(str(input_path), 'track')} -> {_paint(str(output_path), 'track')} "
        f"as {_paint(mode_text, 'selected')}"
    )
    print(f"Visual header signature: {_paint(TOOL_SIGNATURE_TEXT, 'selected')}")

    try:
        write_video(
            output_path,
            _build_frame_stream(
                adf_bytes,
                name=backup_name,
                created_date=created_date,
                encoded_date=encoded_date,
                interlace=args.interlace,
                comment=args.comment,
            ),
            fps=fps,
            total_frames=total_frames,
            progress_callback=progress.update,
        )
    finally:
        progress.close()
    print(f"Wrote {_paint(str(output_path), 'track')}")
    return 0
