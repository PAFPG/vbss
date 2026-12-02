from __future__ import annotations

import argparse
import atexit
import glob
import re
import sys
import time
from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path

from . import constants as _constants
from ._backup_index import (
    _build_vbss_backup_index_payload_bound,
    _resolve_incomplete_restore_backup_windows,
    _resolve_restore_backup_vbss_paths,
    _resolve_restore_backup_window,
    _write_vbss_backup_index_bound,
)
from ._cancellation import cancellation_scope
from ._cli_argparse_helpers import (
    PARAMS_GUI_OPTION,
    VIDEO_STANDARD_CHOICES,
    _AllRepairBlocks,
    _build_repair_budget,
    _DescriptionFirstArgumentParser,
    _parse_repair_blocks,
    _parse_sample_effort,
    _RestoreIndexAction,
    _VideoStandardAction,
)
from ._cli_decode_pipeline import (
    _detect_auto_scan_mode_from_sampled_data_frames,
    _merge_vbs_to_adf,
    _print_total_disk_summary,
    _run_decode_pipeline,
    _strip_scan_type_from_opened_video_info,
)
from ._cli_merge_dir import _resolve_merge_dir_requests
from ._cli_output_helpers import (
    _log_invocation_header,
    _print_legacy_vbss_warning,
    _TeeWriter,
)
from ._cli_presentation import _PROGRAM_VERSION, _no_args_usage_header
from ._cli_video_mode import (
    _prepare_video_decode_context,
    _PrepareVideoDecodeDeps,
    _run_gui_decode_inspector,
)
from ._identification_preload import _preload_identification_indexes
from ._merge_disk_identification import _ADFW_LABEL_OVERRIDE_SIMILARITY_THRESHOLD
from ._output_paths import (
    _OUTPUT_FORMAT_ADF,
    _OUTPUT_FORMAT_EADF_EXT,
    _OUTPUT_FORMAT_EADF_STD,
    _VIDEO_SUFFIXES,
    _append_output_dir_tags,
    _resolve_auto_inspect_vbss_path,
    _split_output_dir,
    _unique_output_dir,
    _video_output_root_candidates,
)
from ._scan_window import (
    _format_scan_timecode,
    _parse_non_negative_int,
    _parse_positive_int,
    _resolve_scan_window,
    _ScanPositionAction,
)
from ._vbs_file_dump import VbsFileDump, is_vbs_file_dump, load_any_vbs_dump
from ._vbss_runner import (
    _run_vbss_batch_inputs as _run_vbss_batch_inputs_impl,
)
from ._vbss_runner import (
    _run_vbss_merge_dir_requests as _run_vbss_merge_dir_requests_impl,
)
from ._vbss_runner import (
    _run_vbss_merge_inputs as _run_vbss_merge_inputs_impl,
)
from ._vbss_runner import _VbssRunnerDeps
from ._video_runner import _run_video_decode_input as _run_video_decode_input_impl
from ._video_runner import _VideoDecodeRunnerDeps
from ._video_system import (
    _configure_video_system,
    _detect_video_system_from_video_info,
    _format_opened_video_info,
)
from .console_colors import _paint
from .floppy_restore import REPAIR_BLOCK_ADFW, REPAIR_BLOCK_MIX_CHOICES, RepairBudget, using_native_mfm_decoder
from .png_input import PROBING_BINARY, PROBING_CHOICES, InterlacedVideoFileSource, VideoFileSource
from .sequence_classifier import scan_sequence_start
from .vbs_dump import VbsDiskDump

_DescriptionFirstArgumentParser.no_args_usage_header = _no_args_usage_header
_GLOB_PATTERN_CHARS = "*?["
# `--inspect` given without dump.vbss: resolve the dump from the video's output directory.
_AUTO_INSPECT_VBSS = ""
_VIDEO_DECODE_ONLY_OPTIONS = (
    "--scan-from",
    "--scan-to",
    "--video-standard",
    "--use-python-mfm",
    "--scan-track-neighbors",
    "--skip-redundant-repeats",
    "--slot-phase-jitter",
    "--y0-jitter",
    "--col-jitter",
    "--tbc",
    "--sample-effort",
    "--probing",
    "--max-backups",
    "--split-video",
    "--scan",
    "--field-order",
)


def _parse_restore_backup_selection(value: str) -> tuple[int, ...]:
    selections: list[int] = []
    seen: set[int] = set()
    for raw_chunk in value.split(","):
        chunk = raw_chunk.strip()
        if not chunk:
            raise argparse.ArgumentTypeError("backup selection cannot contain empty items")
        if "-" in chunk:
            if chunk.count("-") != 1:
                raise argparse.ArgumentTypeError("backup range must contain exactly one '-' separator")
            start_text, end_text = chunk.split("-", 1)
            if not start_text or not end_text:
                raise argparse.ArgumentTypeError("backup range must use N-M format")
            start_number = _parse_positive_int(start_text)
            end_number = _parse_positive_int(end_text)
            if start_number > end_number:
                raise argparse.ArgumentTypeError("backup range start must not exceed range end")
            backup_numbers = range(start_number, end_number + 1)
        else:
            backup_numbers = (_parse_positive_int(chunk),)
        for backup_number in backup_numbers:
            if backup_number in seen:
                continue
            seen.add(backup_number)
            selections.append(backup_number)
    return tuple(selections)


_RESTORE_INCOMPLETE_BACKUPS = "incomplete"
_RESTORE_BAD_BACKUPS = "bad"


def _parse_restore_backup_value(value: str) -> tuple[int, ...] | str:
    if value.strip().lower() in (_RESTORE_INCOMPLETE_BACKUPS, _RESTORE_BAD_BACKUPS):
        return value.strip().lower()
    return _parse_restore_backup_selection(value)


class _RestoreBackupAction(argparse.Action):
    """Select backup numbers or an index-based restore filter."""

    def __call__(self, parser, namespace, values, option_string=None) -> None:
        incomplete = values == _RESTORE_INCOMPLETE_BACKUPS
        bad = values == _RESTORE_BAD_BACKUPS
        setattr(namespace, self.dest, None if incomplete or bad else values)
        namespace.restore_incomplete_backups = incomplete
        namespace.restore_bad_backups = bad


def _parse_output_dir_path(value: str) -> Path:
    return Path(value).resolve()


def _parse_id_threshold(value: str) -> float:
    try:
        percent = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid percent value: {value!r}") from exc
    if not (0.0 <= percent <= 100.0):
        raise argparse.ArgumentTypeError("must be a percent between 0 and 100")
    return percent / 100.0


def _validate_restore_backup_args(args, parser) -> None:
    restoring = args.restore_backup is not None or args.restore_incomplete_backups or args.restore_bad_backups
    if not restoring and (args.restore_backup_dir is not None or args.restore_backup_index is not None):
        parser.error("--restore-index requires --restore-backup")
    if restoring and any(
        value is not None for value in (args.scan_from, args.scan_to, args.scan_from_frame, args.scan_to_frame)
    ):
        parser.error("--restore-backup cannot be combined with --scan-from or --scan-to")
    if args.use_vbss and not restoring:
        parser.error("--use-vbss requires --restore-backup")


def _validate_option_dependencies(args, parser, supplied_cli_options: Sequence[str]) -> None:
    if isinstance(args.repair_blocks, _AllRepairBlocks) and not args.id:
        args.repair_blocks = tuple(block for block in args.repair_blocks if block != REPAIR_BLOCK_ADFW)
    args.desperate_repair = bool(set(args.repair_blocks).intersection(REPAIR_BLOCK_MIX_CHOICES))
    if "--dos-crc-repair-max-passes" in supplied_cli_options and not args.verify_amiga_dos:
        parser.error("--dos-crc-repair-max-passes requires --verify-amiga-dos")
    if "--id-threshold" in supplied_cli_options and not args.id:
        parser.error("--id-threshold requires --id")
    if REPAIR_BLOCK_ADFW in args.repair_blocks and not args.id:
        parser.error(f"--repair-blocks category {REPAIR_BLOCK_ADFW} requires --id")


analyze_sequence = scan_sequence_start


@contextmanager
def _optional_log_file(path: Path | None):
    if path is None:
        yield None
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as log_file:
        yield log_file


def _next_available_log_path(
    log_dir: Path,
    log_stem: str,
    *,
    subdir_name: str = "logs",
    include_numeric_prefix: bool = True,
) -> Path:
    logs_dir = log_dir / subdir_name
    log_name = f"000 - {log_stem}" if include_numeric_prefix else log_stem
    log_path = logs_dir / f"{log_name}.log"
    if not log_path.exists():
        return log_path
    counter = 1
    while True:
        log_path = logs_dir / f"{log_name} ({counter}).log"
        if not log_path.exists():
            return log_path
        counter += 1


def _default_vbss_output_root(input_paths: tuple[Path, ...]) -> Path:
    if not input_paths:
        return Path.cwd() / "adf"
    return input_paths[0].parent / "adf"


def _default_vbss_log_root(input_paths: tuple[Path, ...]) -> Path:
    if not input_paths:
        return Path.cwd()
    return input_paths[0].parent


def _merge_dir_output_root(raw_directory_paths: Sequence[str | Path]) -> Path:
    directory_paths = tuple(Path(path).resolve() for path in raw_directory_paths)
    if not directory_paths:
        return Path.cwd() / "merged"

    common_parent = directory_paths[0].parent
    stem_candidates: list[str] = []
    for path in directory_paths:
        normalized = re.sub(r"[\s_-]*\d+$", "", path.name).rstrip(" _-")
        stem_candidates.append(normalized or path.name)

    merged_stem = stem_candidates[0]
    if not all(candidate.lower() == merged_stem.lower() for candidate in stem_candidates[1:]):
        merged_stem = directory_paths[0].name
    return common_parent / f"{merged_stem}-merged"


def _video_decode_default_output_root(args, input_path: Path) -> Path:
    return _split_output_dir(input_path)


def _find_existing_video_output_root(args, input_path: Path) -> Path:
    default_root = _video_decode_default_output_root(args, input_path)
    if default_root.exists():
        return default_root

    matches = _video_output_root_candidates(input_path)
    if not matches:
        return default_root

    def _sort_key(path: Path) -> tuple[int, int, str]:
        try:
            modified_ns = int(path.stat().st_mtime_ns)
        except OSError:
            modified_ns = -1
        # Prefer tagged roots over " (N)" duplicates created by _unique_output_dir.
        preferred_match = not path.name[len(default_root.name) :].startswith(" (")
        return int(preferred_match), modified_ns, path.name.lower()

    return max(matches, key=_sort_key)


def _rename_output_root_path(source_path: Path, target_path: Path) -> None:
    source_path.rename(target_path)


def _build_retagged_output_root(output_root: Path, summary_tag_parts: Sequence[str]) -> Path:
    tagged_output_root = _append_output_dir_tags(output_root, summary_tag_parts)
    if tagged_output_root.exists() and tagged_output_root != output_root:
        return _unique_output_dir(tagged_output_root)
    return tagged_output_root


def _print_output_root_retagged(tagged_output_root: Path) -> None:
    print(f"  Tagged output directory: {_paint(str(tagged_output_root), 'track')}")


def _print_output_root_retag_warning(output_root: Path, exc: OSError) -> None:
    print(
        _paint(f"Warning: could not tag output directory {output_root}: {exc}", "light-red", stream=sys.stderr),
        file=sys.stderr,
    )


def _write_output_root_retag_marker(output_root: Path, tagged_output_root: Path) -> None:
    marker_path = output_root / f"{tagged_output_root.name}.dir"
    try:
        marker_path.touch()
    except OSError as exc:
        _print_output_root_retag_warning(output_root, exc)
        return
    print(f"  Rename target marker: {_paint(str(marker_path), 'track')}")


def _remove_output_root_retag_marker(output_root: Path, tagged_output_root: Path) -> None:
    marker_path = output_root / f"{tagged_output_root.name}.dir"
    try:
        marker_path.unlink(missing_ok=True)
    except OSError as exc:
        _print_output_root_retag_warning(output_root, exc)


def _retry_retag_video_output_root(output_root: Path, summary_tag_parts: Sequence[str]) -> None:
    if not output_root.exists():
        return
    tagged_output_root = _build_retagged_output_root(output_root, summary_tag_parts)
    if tagged_output_root == output_root:
        return
    try:
        _rename_output_root_path(output_root, tagged_output_root)
    except OSError as exc:
        _write_output_root_retag_marker(output_root, tagged_output_root)
        _print_output_root_retag_warning(output_root, exc)
        return
    _remove_output_root_retag_marker(tagged_output_root, tagged_output_root)
    _print_output_root_retagged(tagged_output_root)


def _retag_video_output_root(args, output_root: Path, summary_tag_parts: Sequence[str]) -> Path:
    if not args.tag_dir or args.output_dir is not None or args.dry_run or not output_root.exists():
        return output_root

    if not summary_tag_parts:
        return output_root

    tagged_output_root = _build_retagged_output_root(output_root, summary_tag_parts)
    if tagged_output_root == output_root:
        return output_root
    try:
        _rename_output_root_path(output_root, tagged_output_root)
    except PermissionError:
        _write_output_root_retag_marker(output_root, tagged_output_root)
        atexit.register(_retry_retag_video_output_root, output_root, summary_tag_parts)
        print(
            _paint(
                f"Note: output directory busy, will retry final tag rename at process exit: {output_root}",
                "track",
            )
        )
        return output_root
    except OSError as exc:
        _write_output_root_retag_marker(output_root, tagged_output_root)
        _print_output_root_retag_warning(output_root, exc)
        return output_root
    _remove_output_root_retag_marker(tagged_output_root, tagged_output_root)
    _print_output_root_retagged(tagged_output_root)
    return tagged_output_root


def _resolve_gui_vbss_arg_path(args, parser) -> Path | None:
    if args.gui != _AUTO_INSPECT_VBSS:
        if Path(args.gui).suffix.lower() == ".vbss":
            return Path(args.gui).resolve()
        if args.video_path:
            parser.error("--inspect must point to a .vbss file")
        # `--inspect video.avi`: argparse consumed the video path as the optional dump value.
        args.video_path = [args.gui]
    if len(args.video_path) != 1 or Path(args.video_path[0]).suffix.lower() == ".vbss":
        parser.error("--inspect without dump.vbss requires exactly one video file")
    try:
        gui_vbss_path = _resolve_auto_inspect_vbss_path(Path(args.video_path[0]).resolve())
    except ValueError as exc:
        print(_paint(f"Error: {exc}", "light-red", stream=sys.stderr), file=sys.stderr)
        return None
    print(f"{_paint('Using VBS dump:', 'track')} {gui_vbss_path}")
    return gui_vbss_path


def _load_gui_vbss_arg(args, parser) -> tuple[Path | None, VbsDiskDump | None]:
    if args.gui is None:
        return None, None

    gui_vbss_path = _resolve_gui_vbss_arg_path(args, parser)
    if gui_vbss_path is None:
        return None, None
    if not gui_vbss_path.exists():
        print(
            _paint(
                f"Error: GUI .vbss file does not exist: {gui_vbss_path}",
                "light-red",
                stream=sys.stderr,
            ),
            file=sys.stderr,
        )
        return None, None
    try:
        dump = load_any_vbs_dump(gui_vbss_path)
        _print_legacy_vbss_warning(gui_vbss_path, dump)
        return gui_vbss_path, dump
    except Exception as exc:
        print(
            _paint(
                f"Error: could not read GUI .vbss file {gui_vbss_path}: {exc}",
                "light-red",
                stream=sys.stderr,
            ),
            file=sys.stderr,
        )
        return None, None


def _parse_gui_track(value: str) -> int:
    text = value.strip()
    if "." in text:
        cylinder_text, side_text = text.split(".", 1)
        if not cylinder_text.isdigit() or side_text not in {"0", "1"}:
            raise argparse.ArgumentTypeError("track must use N or C.S format, e.g. 130 or 31.1")
        return int(cylinder_text) * 2 + int(side_text)
    if not text.isdigit():
        raise argparse.ArgumentTypeError("track must be a number or C.S value")
    return int(text)


def _parse_gui_frame(value: str) -> int:
    text = value.strip().upper()
    match = re.fullmatch(r"(\d+)([AB])?", text)
    if match is None:
        raise argparse.ArgumentTypeError("frame must be N, NA, or NB")
    frame_nr = int(match.group(1))
    field = match.group(2)
    if field is None:
        return frame_nr
    return frame_nr * 2 + (0 if field == "A" else 1)


def _parse_gui_sector(value: str) -> int:
    try:
        sector = int(value, 10)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid sector number: {value}") from exc
    max_sector = 160 * _constants.SECTORS_PER_TRACK - 1
    if not 0 <= sector <= max_sector:
        raise argparse.ArgumentTypeError(f"sector must be 0..{max_sector}")
    return sector


def _parse_gui_slot(value: str) -> tuple[int, int]:
    frame_text, separator, slot_text = value.strip().partition(".")
    if not separator:
        raise argparse.ArgumentTypeError("slot must use FRAME.SLOT format, e.g. 876A.03")
    if not slot_text.isdigit():
        raise argparse.ArgumentTypeError("slot index must be numeric")
    return _parse_gui_frame(frame_text), int(slot_text)


def _resolve_gui_initial_target(args, parser) -> dict[str, object] | None:
    selected = [name for name in ("track", "sector", "frame", "slot") if getattr(args, f"gui_{name}") is not None]
    if len(selected) > 1:
        parser.error("--track, --sector, --frame and --slot are mutually exclusive")
    if args.gui_track is not None:
        return {"kind": "track", "track": args.gui_track}
    if args.gui_sector is not None:
        return {"kind": "sector", "sector": args.gui_sector, "edit": bool(args.edit)}
    if args.gui_frame is not None:
        return {"kind": "frame", "frame": args.gui_frame}
    if args.gui_slot is not None:
        frame_nr, slot_index = args.gui_slot
        if not 0 <= slot_index < _constants.BLOCKS_PER_FRAME:
            parser.error(f"--slot index must be 0..{_constants.BLOCKS_PER_FRAME - 1}")
        return {"kind": "slot", "frame": frame_nr, "slot": slot_index}
    return None


def _resolve_cli_positional_paths(
    args,
    parser,
    gui_vbss_dump: VbsDiskDump | None,
) -> list[Path]:
    if not args.video_path:
        if gui_vbss_dump is None:
            parser.error("video-file is required")
        inferred_video_path = Path(gui_vbss_dump.source_path).resolve()
        args.video_path = [str(inferred_video_path)]
    return [Path(path).resolve() for path in args.video_path]


def _has_glob_pattern(path_text: str) -> bool:
    return "*" in path_text or "?" in path_text


def _supplied_long_options(argv: Sequence[str]) -> tuple[str, ...]:
    supplied_options: list[str] = []
    for arg in argv:
        option = arg.partition("=")[0]
        if option.startswith("--") and option not in supplied_options:
            supplied_options.append(option)
    return tuple(supplied_options)


def _validate_vbss_input_options(parser, argv: Sequence[str]) -> None:
    option_names = set(_VIDEO_DECODE_ONLY_OPTIONS)
    supplied_options = [option for option in _supplied_long_options(argv) if option in option_names]
    if not supplied_options:
        return

    verb = "requires" if len(supplied_options) == 1 else "require"
    parser.error(f"{', '.join(supplied_options)} {verb} video decoding and cannot be used with .vbss input")


def _expand_vbss_input_patterns(raw_paths: Sequence[str]) -> tuple[tuple[Path, ...], tuple[str, ...]]:
    expanded_paths: list[Path] = []
    unmatched_patterns: list[str] = []
    for raw_path in raw_paths:
        if _has_glob_pattern(raw_path):
            matches = [Path(path).resolve() for path in sorted(glob.glob(raw_path))]
            if not matches:
                unmatched_patterns.append(raw_path)
                continue
            expanded_paths.extend(matches)
            continue
        expanded_paths.append(Path(raw_path).resolve())
    return tuple(expanded_paths), tuple(unmatched_patterns)


def _resolve_vbss_merge_inputs(
    args,
    parser,
    positional_paths: Sequence[Path],
    gui_vbss_path: Path | None,
) -> tuple[Path, ...] | None:
    input_paths = _resolve_vbss_input_paths(args, parser, positional_paths, gui_vbss_path)
    if not input_paths:
        return input_paths
    floppy_paths = tuple(path for path in input_paths if not is_vbs_file_dump(path))
    for path in input_paths:
        if path not in floppy_paths:
            print(
                _paint(
                    f"Skipping FileSystem backup dump (open it with --inspect): {path}",
                    "track",
                    stream=sys.stderr,
                ),
                file=sys.stderr,
            )
    if not floppy_paths:
        print(
            _paint("Error: no Floppy Backup .vbss dumps to assemble", "light-red", stream=sys.stderr),
            file=sys.stderr,
        )
    return floppy_paths


def _resolve_vbss_input_paths(
    args,
    parser,
    positional_paths: Sequence[Path],
    gui_vbss_path: Path | None,
) -> tuple[Path, ...] | None:
    from ._backup_index import _existing_restore_backup_index_paths
    from ._restore_report import load_restore_baseline

    if positional_paths[0].suffix.lower() != ".vbss":
        if not args.use_vbss:
            return None
        if len(positional_paths) != 1:
            parser.error("--use-vbss requires exactly one video input path")
        if gui_vbss_path is not None:
            parser.error("--use-vbss cannot be combined with --inspect")
        restore_backup_dir = args.restore_backup_dir
        if restore_backup_dir is None and args.restore_backup_index is None:
            restore_backup_dir = _find_existing_video_output_root(args, positional_paths[0])
        try:
            input_paths = _resolve_restore_backup_vbss_paths(
                positional_paths[0],
                restore_backup=args.restore_backup,
                restore_incomplete_backups=bool(args.restore_incomplete_backups),
                restore_bad_backups=bool(args.restore_bad_backups),
                restore_backup_dir=restore_backup_dir,
                restore_backup_index=args.restore_backup_index,
            )
            index_paths = _existing_restore_backup_index_paths(
                positional_paths[0],
                restore_backup_dir=restore_backup_dir,
                restore_backup_index=args.restore_backup_index,
            )
            args.restore_baseline = (
                load_restore_baseline(index_paths[0], [int(path.name.partition(" - ")[0]) for path in input_paths])
                if index_paths
                else None
            )
        except ValueError as exc:
            print(
                _paint(f"Error: {exc}", "light-red", stream=sys.stderr),
                file=sys.stderr,
            )
            return ()
        label = "Using cached VBS dump:" if len(input_paths) == 1 else "Using cached VBS dumps:"
        print(f"{_paint(label, 'track')} {', '.join(str(path) for path in input_paths)}")
        return input_paths
    if (
        args.restore_backup is not None
        or args.restore_incomplete_backups
        or args.restore_bad_backups
        or args.restore_backup_dir is not None
        or args.restore_backup_index is not None
    ):
        parser.error("--restore-backup requires a video input file")
    if gui_vbss_path is not None:
        parser.error("--inspect requires a video file plus dump.vbss")
    raw_input_paths = tuple(args.video_path or ())
    if any(_has_glob_pattern(path) for path in raw_input_paths):
        input_paths, unmatched_patterns = _expand_vbss_input_patterns(raw_input_paths)
        if unmatched_patterns:
            print(
                _paint(
                    "Error: .vbss wildcard(s) matched no files: " + ", ".join(unmatched_patterns),
                    "light-red",
                    stream=sys.stderr,
                ),
                file=sys.stderr,
            )
            return ()
    else:
        input_paths = tuple(positional_paths)
    invalid = [path for path in input_paths if path.suffix.lower() != ".vbss"]
    if invalid:
        parser.error(f"cannot mix .vbss and video files: {', '.join(str(p) for p in invalid)}")
    missing = [path for path in input_paths if not path.exists()]
    if missing:
        print(
            _paint(
                f"Error: .vbss file(s) do not exist: {', '.join(str(p) for p in missing)}",
                "light-red",
                stream=sys.stderr,
            ),
            file=sys.stderr,
        )
        return ()
    return input_paths


def _validate_video_input_path(parser, positional_paths: Sequence[Path]) -> Path:
    if len(positional_paths) > 1:
        parser.error(
            "only one video file is supported "
            "(use multiple .vbss files without --merge for batch mode, "
            "or with --merge to combine them)"
        )

    input_path = positional_paths[0]
    if input_path.is_dir():
        parser.error("video-file must point to a video file, not a directory")
    if input_path.suffix.lower() not in _VIDEO_SUFFIXES:
        parser.error("video-file must use a supported video extension")
    if not input_path.exists():
        print(
            _paint(
                f"Error: input video file does not exist: {input_path}",
                "light-red",
                stream=sys.stderr,
            ),
            file=sys.stderr,
        )
        raise FileNotFoundError(input_path)
    return input_path


def _effective_vbs_mode(args) -> str:
    if args.vbs == 1:
        return "crc8"
    if args.vbs in (2, 3):
        return "sum"
    return "auto"


def _vbss_runner_deps() -> _VbssRunnerDeps:
    return _VbssRunnerDeps(
        effective_vbs_mode=_effective_vbs_mode,
        default_output_root=_default_vbss_output_root,
        default_log_root=_default_vbss_log_root,
        next_available_log_path=_next_available_log_path,
        optional_log_file=_optional_log_file,
        tee_writer=_TeeWriter,
        log_invocation_header=_log_invocation_header,
        merge_vbs_to_adf=_merge_vbs_to_adf,
        build_repair_budget=_build_repair_budget,
        perf_counter=time.perf_counter,
        preload_identification_indexes=_preload_identification_indexes,
        write_vbss_backup_index=_write_vbss_backup_index_bound,
        build_vbss_backup_index_payload=_build_vbss_backup_index_payload_bound,
        print_total_disk_summary=_print_total_disk_summary,
        paint=_paint,
        program_version=_PROGRAM_VERSION,
    )


def _run_vbss_batch_inputs(args, input_paths: tuple[Path, ...]) -> int:
    return _run_vbss_batch_inputs_impl(
        args,
        input_paths,
        deps=_vbss_runner_deps(),
    )


def _print_merge_dir_resolution_notes(resolution) -> None:
    if resolution.ignored_paths:
        print(
            _paint(
                "Note: ignoring --merge-dir .vbss without numeric prefix or with a FileSystem backup: "
                + ", ".join(str(path) for path in resolution.ignored_paths),
                "track",
            )
        )
    if resolution.unmatched_requests:
        print(
            _paint(
                "Note: skipping --merge-dir groups with only one source: "
                + ", ".join(
                    f"{request.disk_index:03d} ({request.input_paths[0]})" for request in resolution.unmatched_requests
                ),
                "track",
            )
        )


def _run_vbss_merge_dir_requests(args, merge_requests, *, output_root: Path) -> int:
    return _run_vbss_merge_dir_requests_impl(
        args,
        merge_requests,
        output_root=output_root,
        deps=_vbss_runner_deps(),
    )


def _handle_merge_dir_request(args, parser) -> int | None:
    if not args.merge_dir:
        return None
    if args.video_path:
        parser.error("video-file positional input cannot be combined with --merge-dir")
    if args.gui is not None:
        parser.error("--inspect cannot be combined with --merge-dir")
    if args.merge:
        parser.error("--merge cannot be combined with --merge-dir")
    if (
        args.restore_backup is not None
        or args.restore_incomplete_backups
        or args.restore_bad_backups
        or args.restore_backup_dir is not None
        or args.restore_backup_index is not None
    ):
        parser.error("--restore-backup requires a video input file")
    _validate_vbss_input_options(parser, sys.argv[1:])
    try:
        merge_dir_resolution = _resolve_merge_dir_requests(args.merge_dir)
    except ValueError as exc:
        print(_paint(f"Error: {exc}", "light-red", stream=sys.stderr), file=sys.stderr)
        return 1
    _print_merge_dir_resolution_notes(merge_dir_resolution)
    if not merge_dir_resolution.requests:
        print(
            _paint(
                "Error: --merge-dir found no matching disk indexes across input directories",
                "light-red",
                stream=sys.stderr,
            ),
            file=sys.stderr,
        )
        return 1
    return _run_vbss_merge_dir_requests(
        args,
        merge_dir_resolution.requests,
        output_root=args.output_dir if args.output_dir is not None else _merge_dir_output_root(args.merge_dir),
    )


def _run_vbss_merge_inputs(args, input_paths: tuple[Path, ...]) -> int:
    return _run_vbss_merge_inputs_impl(
        args,
        input_paths,
        deps=_vbss_runner_deps(),
    )


def _video_decode_runner_deps(args, parser) -> _VideoDecodeRunnerDeps:
    forced_scan_mode = args.scan
    verbose = args.verbose or args.very_verbose
    return _VideoDecodeRunnerDeps(
        video_decode_default_output_root=_video_decode_default_output_root,
        unique_output_dir=_unique_output_dir,
        next_available_log_path=_next_available_log_path,
        optional_log_file=_optional_log_file,
        tee_writer=_TeeWriter,
        log_invocation_header=_log_invocation_header,
        prepare_video_decode_context=_prepare_video_decode_context,
        prepare_video=_PrepareVideoDecodeDeps(
            parser=parser,
            forced_scan_mode=forced_scan_mode,
            forced_progressive=forced_scan_mode == "p",
            verbose=verbose,
            paint=_paint,
            interlaced_video_source_type=InterlacedVideoFileSource,
            progressive_video_source_type=VideoFileSource,
            detect_auto_scan_mode_from_sampled_data_frames=_detect_auto_scan_mode_from_sampled_data_frames,
            resolve_restore_backup_window=_resolve_restore_backup_window,
            resolve_incomplete_restore_backup_windows=_resolve_incomplete_restore_backup_windows,
            strip_scan_type_from_opened_video_info=_strip_scan_type_from_opened_video_info,
            detect_video_system_from_video_info=_detect_video_system_from_video_info,
            configure_video_system=_configure_video_system,
            format_opened_video_info=_format_opened_video_info,
            resolve_scan_window=_resolve_scan_window,
            format_scan_timecode=_format_scan_timecode,
        ),
        run_gui_decode_inspector=_run_gui_decode_inspector,
        cancellation_scope=cancellation_scope,
        run_decode_pipeline=_run_decode_pipeline,
        supplied_long_options=_supplied_long_options,
        retag_video_output_root=_retag_video_output_root,
        paint=_paint,
    )


def _run_video_decode_input(
    args,
    parser,
    *,
    input_path: Path,
    gui_vbss_path: Path | None,
    gui_initial_target: dict[str, object] | None = None,
    gui_vbss_dump: VbsDiskDump | VbsFileDump | None = None,
) -> int:
    return _run_video_decode_input_impl(
        args,
        input_path=input_path,
        gui_vbss_path=gui_vbss_path,
        gui_initial_target=gui_initial_target,
        gui_vbss_dump=gui_vbss_dump,
        deps=_video_decode_runner_deps(args, parser),
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = _DescriptionFirstArgumentParser(
        prog="vbss.py",
        description=_paint("Restore your Video Backup System backups from VHS video recordings!", "selected"),
        add_help=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.epilog = (
        "Info: Using compiled version of decoder"
        if using_native_mfm_decoder()
        else "Info: Using not speed-optimal Python version of decoder"
    )
    parser.examples = (
        ("Restore backups from a video capture.", "capture.avi"),
        ("Open the Restore Browser for a previous recovery.", "--restore-browser <output-dir>"),
        ("Open the wizard to choose an input and configure recovery options.", "--wizard"),
        (
            "For difficult captures: identify disks, try all block repairs, verify AmigaDOS checksums,\n"
            "scan neighboring tracks, and show more detail.",
            "capture.avi --id --repair-blocks all --verify-amiga-dos --scan-track-neighbors --verbose",
        ),
    )

    general_group = parser.add_argument_group(
        "General options",
        "Shared top-level flags and reporting controls.",
    )
    video_group = parser.add_argument_group(
        "Video options",
        "Video-input scanning, geometry, and source-analysis controls.",
    )
    gui_group = parser.add_argument_group(
        "Inspector options",
        "Interactive decode inspector and sector viewer for a .vbss dump.",
    )
    restore_group = parser.add_argument_group(
        "Restore options",
        "Reuse cached frame windows, dumps, and merge inputs from earlier runs.",
    )
    floppy_group = parser.add_argument_group(
        "Floppy decode options",
        "Track/MFM decode controls; sampling jitter, --tbc and --vbs also apply to FileSystem Standard.",
    )
    repair_group = parser.add_argument_group(
        "Repair options",
        "Floppy Backup sector recovery and FileSystem Standard block repair controls.",
    )
    verify_group = parser.add_argument_group(
        "Verify & identify options",
        "AmigaDOS checksum verification and identification of restored disk images.",
    )
    output_group = parser.add_argument_group(
        "Output options",
        "Output layout, format, and export behavior.",
    )
    general_group.add_argument(
        "-h",
        "--help",
        action="help",
        help="Show this help message and exit",
    )
    general_group.add_argument(
        "video_path",
        metavar="video-file|dump.vbss",
        nargs="*",
        help=(
            "Path to video file(s) to decode, or .vbss file(s) to assemble into ADF "
            "(multiple .vbss inputs are processed separately unless --merge is used)"
        ),
    )
    video_group.add_argument(
        "--scan-from",
        dest="scan_from",
        action=_ScanPositionAction,
        frame_dest="scan_from_frame",
        metavar="FRAME|TIME",
        help=(
            "Start scanning at a 0-based physical video frame (integer, e.g. 1200) or a video time "
            "with a colon ([HH:]MM:SS[.sss], e.g. 1:30 or 00:01:30.5); video input only"
        ),
    )
    video_group.add_argument(
        "--scan-to",
        dest="scan_to",
        action=_ScanPositionAction,
        frame_dest="scan_to_frame",
        metavar="FRAME|TIME",
        help="Stop scanning at a 0-based physical video frame or a video time; same format as --scan-from",
    )
    video_group.add_argument(
        "--max-backups",
        dest="restore_count",
        type=_parse_positive_int,
        metavar="N",
        help="Stop after restoring the first N backups found in the input video",
    )
    restore_group.add_argument(
        "--restore-backup",
        dest="restore_backup",
        action=_RestoreBackupAction,
        type=_parse_restore_backup_value,
        metavar="N[,N]|N-M|incomplete|bad",
        help=(
            "Read an existing backup index and reuse saved frame windows for the selected backup number(s), "
            "or for every incomplete backup with 'incomplete'; 'bad' selects only backups with bad/missing "
            "sectors (including unused ones) or incomplete file recovery, regardless of identification similarity"
        ),
    )
    restore_group.add_argument(
        "--restore-index",
        dest="restore_index",
        action=_RestoreIndexAction,
        metavar="DIR|FILE",
        help=(
            "Backup index for --restore-backup: an output directory holding it, or the index file itself "
            "(default: the unique index in matching video output directories, including tagged directories)"
        ),
    )
    restore_group.add_argument(
        "--restore-browser",
        type=Path,
        metavar="DIR",
        help="Open the restore catalog GUI for a directory containing index.json",
    )
    restore_group.add_argument(
        "--use-vbss",
        action="store_true",
        help="Use cached per-backup .vbss dump(s) from the sibling vbss directory instead of decoding the video",
    )
    general_group.add_argument(
        "--brief",
        action="store_true",
        help="Reduce floppy-restore console output to header, recovery progress, and compact final summary",
    )
    general_group.add_argument(
        "--verbose",
        action="store_true",
        help="Show detailed analysis events and phase timing summary",
    )
    general_group.add_argument(
        "--wall",
        action="store_true",
        help="Add wall-clock elapsed time to frame-prefixed log messages",
    )
    general_group.add_argument(
        "--dry-run",
        action="store_true",
        help="Run analysis and decode without creating any files on disk",
    )
    general_group.add_argument(
        PARAMS_GUI_OPTION,
        dest="params_gui",
        action="store_true",
        help=(
            "Open the run-options wizard prefilled with the other supplied arguments, "
            "then run with the options selected there"
        ),
    )
    gui_group.add_argument(
        "--inspect",
        dest="gui",
        nargs="?",
        const=_AUTO_INSPECT_VBSS,
        metavar="dump.vbss",
        help=(
            "Open an interactive tkinter decode inspector for a video using the "
            "specified .vbss dump for cached geometry and error annotations; "
            "without dump.vbss, uses the only dump of the video's only output directory"
        ),
    )
    gui_group.add_argument(
        "--track",
        dest="gui_track",
        type=_parse_gui_track,
        metavar="N|C.S",
        help="Open --inspect at the first frame for raw track N or cylinder.side C.S, e.g. 130 or 31.1",
    )
    gui_group.add_argument(
        "--sector",
        dest="gui_sector",
        type=_parse_gui_sector,
        metavar="N",
        help="Open --inspect at the track containing absolute ADF sector N",
    )
    gui_group.add_argument(
        "--frame",
        dest="gui_frame",
        type=_parse_gui_frame,
        metavar="N|NA|NB",
        help="Open --inspect at frame N, or interlaced display frame NA/NB",
    )
    gui_group.add_argument(
        "--slot",
        dest="gui_slot",
        type=_parse_gui_slot,
        metavar="FRAME.SLOT",
        help="Open --inspect at FRAME.SLOT and highlight that slot, e.g. 876A.03",
    )
    gui_group.add_argument(
        "--edit",
        action="store_true",
        help="With --inspect --sector, open the sector viewer for manual candidate simulation",
    )
    video_group.add_argument(
        "--video-standard",
        dest="video_standard",
        action=_VideoStandardAction,
        choices=VIDEO_STANDARD_CHOICES,
        help=(
            "Force the floppy geometry instead of autodetecting it: pal=272 rows, 16 blocks/frame, 6 frames/track; "
            "ntsc=221 rows, 13 blocks/frame, 8 frames/track; ntsc-in-pal=NTSC VBS layout in a PAL capture "
            "(NTSC VBS recordings digitized through a PAL Amiga/VHS path)"
        ),
    )

    restore_group.add_argument(
        "--merge",
        action="store_true",
        help=(
            "Floppy Backup only: for multiple .vbss inputs, merge them as one "
            "backup instead of processing each input as a separate backup"
        ),
    )
    restore_group.add_argument(
        "--merge-dir",
        metavar="dir",
        nargs="+",
        help=(
            "Floppy Backup only: merge matching .vbss dumps found in each input "
            "directory or its vbss subdirectory, paired by leading numeric index; "
            "writes merged ADFs under a sibling <stem>-merged directory"
        ),
    )
    general_group.add_argument(
        "--very-verbose",
        action="store_true",
        help=("Floppy Backup only: show per-frame decoded data blocks during track decoding (implies --verbose)"),
    )
    floppy_group.add_argument(
        "--use-python-mfm",
        action="store_true",
        default=False,
        help=argparse.SUPPRESS,
    )
    verify_group.add_argument(
        "--verify-amiga-dos",
        action="store_true",
        help=(
            "Floppy Backup only: verify AmigaDOS block checksums (bootblock + DOS "
            "logical blocks) after MFM decode; skipped for non-DOS disks"
        ),
    )
    verify_group.add_argument(
        "--id",
        action="store_true",
        help=(
            "Floppy Backup only: identify restored ADF images against the TOSEC MD5 database and cache the lookup index"
        ),
    )
    verify_group.add_argument(
        "--id-threshold",
        type=_parse_id_threshold,
        default=_ADFW_LABEL_OVERRIDE_SIMILARITY_THRESHOLD,
        metavar="PCT",
        help=(
            "Floppy Backup only: minimum ADF-W similarity percent (0-100) required to adopt the "
            f"identified name over the backup label; requires --id "
            f"(default {_ADFW_LABEL_OVERRIDE_SIMILARITY_THRESHOLD * 100:.0f})"
        ),
    )
    floppy_group.add_argument(
        "--block-selection",
        choices=("vbss", "vbs"),
        default="vbss",
        metavar="{vbss,vbs}",
        help=(
            "Floppy Backup only: choose VBS block-selection behavior: vbss=best "
            "score (default), vbs=first checksum-valid block like original VBS"
        ),
    )
    repair_group.add_argument(
        "--no-repair",
        dest="no_repair",
        action="store_true",
        help=(
            "Floppy Backup and FileSystem Standard: disable payload repair passes, including "
            "bit-vote, mix and AmigaDOS CRC repair. Explicitly selected sync and number header "
            "repairs remain enabled. Sampling jitter is unaffected. FAST/FASTCOMPR Reed-Solomon decoding is unchanged"
        ),
    )
    repair_group.add_argument(
        "--repair-blocks",
        type=_parse_repair_blocks,
        default=(),
        metavar="LIST",
        help=(
            "Floppy Backup and FileSystem Standard: allow VBS block repairs for a "
            "comma-separated subset of sync, number, ghost, missing-sector, mix, "
            "column-mix, line-mix, sparse-line-mix, sparse-row-mix, known, bit-vote, adf-w, "
            "or all (adf-w only with --id); default disabled. "
            "FileSystem Standard accepts sync, number, bit-vote, column-mix, line-mix, "
            "sparse-line-mix and sparse-row-mix. ghost, missing-sector, known and adf-w are floppy-only. "
            "FAST/FASTCOMPR ignore this option. "
            "mix enables all four synthetic mixing methods; each method can also be enabled separately. "
            "For floppy, bit-vote replaces the blocks of a bad sector by a bit-by-bit majority of at least three "
            "independent reads when the voted blocks pass their VBS checksum and fix that sector. "
            "adf-w (requires --id) resolves bad tracks of a disk whose every clean track matches one ADF-W "
            "entry: observed block reads, and then bits of blocks without a checksum-valid read, are "
            "accepted only when exactly one track content passes all checksums and the entry's track CRC16. "
            "ghost/missing-sector enable the Phase 2 pass that swaps candidates to "
            "recover ghost/missing sectors. --no-repair disables payload repair passes but leaves "
            "explicitly selected sync and number enabled, "
            "and known repairs checksum-bad sectors containing recognized fill patterns; it can also"
            " resolve a retained checksum-valid sparse zero collision when both immediate logical"
            " neighbors are checksum-valid zero sectors and the alternative is safe"
        ),
    )
    floppy_group.add_argument(
        "--scan-track-neighbors",
        dest="window_scan",
        action="store_true",
        help=(
            "Floppy Backup only: scan neighboring track windows for additional block "
            "candidates and missing tracks (slower Phase 1)"
        ),
    )
    floppy_group.add_argument(
        "--skip-redundant-repeats",
        action="store_true",
        help=(
            "Floppy Backup only: stop decoding further repeat windows for a track "
            "once all 94 VBS block numbers have been seen"
        ),
    )
    floppy_group.add_argument(
        "--slot-phase-jitter",
        dest="row_jitter",
        type=_parse_non_negative_int,
        default=0,
        metavar="N",
        help=(
            "Floppy Backup and FileSystem Standard: per-frame slot-phase jitter tolerance; try "
            "row_offset +/- N when decoding each frame (default: 0)"
        ),
    )
    floppy_group.add_argument(
        "--y0-jitter",
        dest="y0_jitter",
        type=_parse_non_negative_int,
        default=0,
        metavar="N",
        help=(
            "Floppy Backup and FileSystem Standard: per-frame vertical bbox jitter tolerance; for "
            "frames with damaged slots, also try bbox top +/- N pixels for those "
            "slots (default: 0; use 1-2 for VHS sources with image jump)"
        ),
    )
    floppy_group.add_argument(
        "--col-jitter",
        dest="col_jitter",
        type=_parse_non_negative_int,
        default=0,
        metavar="N",
        help=(
            "Floppy Backup and FileSystem Standard: per-frame horizontal jitter tolerance; for "
            "frames with damaged slots, also try bbox left +/- N pixels for those "
            "slots (default: 0; use 2-4 for VHS sources with horizontal sync jitter)"
        ),
    )
    floppy_group.add_argument(
        "--tbc",
        action="store_true",
        help=(
            "Floppy Backup and FileSystem Standard: apply per-row horizontal time-base correction "
            "while sampling data frames with detected x anchors"
        ),
    )
    # Advanced repair search budgets: hidden from --help; editable in --wizard.
    repair_group.add_argument(
        "--repair-max-candidates-per-block",
        type=_parse_positive_int,
        default=RepairBudget().max_candidates_per_block,
        metavar="N",
        help=argparse.SUPPRESS,
    )
    repair_group.add_argument(
        "--repair-max-combinations",
        type=_parse_positive_int,
        default=RepairBudget().max_combinations,
        metavar="N",
        help=argparse.SUPPRESS,
    )
    repair_group.add_argument(
        "--repair-max-passes",
        type=_parse_non_negative_int,
        default=RepairBudget().max_passes,
        metavar="N",
        help=argparse.SUPPRESS,
    )
    repair_group.add_argument(
        "--dos-crc-repair-max-passes",
        type=_parse_non_negative_int,
        default=RepairBudget().dos_crc_max_passes,
        metavar="N",
        help=argparse.SUPPRESS,
    )
    output_group.add_argument(
        "--output-dir",
        type=_parse_output_dir_path,
        metavar="DIR",
        help=("Write generated files under the given target directory instead of the default auto-created location"),
    )
    output_group.add_argument(
        "--output-format",
        choices=(
            _OUTPUT_FORMAT_ADF,
            _OUTPUT_FORMAT_EADF_STD,
            _OUTPUT_FORMAT_EADF_EXT,
        ),
        default=_OUTPUT_FORMAT_ADF,
        metavar="{adf,eadf:std,eadf:ext}",
        help=(
            "Floppy Backup only: output image format: adf=plain sector image, "
            "eadf:std=WinUAE Extended ADF with only standard AmigaDOS tracks, "
            "eadf:ext=WinUAE Extended ADF with only raw MFM tracks"
        ),
    )
    video_group.add_argument(
        "--sample-effort",
        type=_parse_sample_effort,
        default=1,
        metavar="N",
        help="Odd number of source-space probes per logical pixel (default: 1)",
    )
    video_group.add_argument(
        "--probing",
        choices=PROBING_CHOICES,
        default=PROBING_BINARY,
        help=(
            "How carrier cells are probed: binary=from the Otsu-binarized frame (default); "
            "raw=bits decided at the same Otsu threshold, with each cell's distance from it kept as "
            "a soft level, so bits with an unclear cell are recorded in the .vbss dump as uncertain "
            "and --repair-blocks adf-w flips only those"
        ),
    )
    output_group.add_argument(
        "--split-video",
        dest="split",
        action="store_true",
        help="For video input, split into per-backup clips using ffmpeg stream copy (-c copy -an)",
    )
    general_group.add_argument(
        "--log-errors",
        action="store_true",
        help="Log extra decode details only for failing floppy tracks or file-backup chunks",
    )
    video_group.add_argument(
        "--scan",
        choices=("p", "i"),
        metavar="{p,i}",
        help="For video input, force the scan mode immediately and disable autodetect: p=progressive, i=interlaced",
    )
    video_group.add_argument(
        "--field-order",
        dest="field_order",
        choices=("tff", "bff"),
        default="tff",
        metavar="{tff,bff}",
        help="Field order for interlaced decoding: tff=Top Field First (default), bff=Bottom Field First",
    )
    floppy_group.add_argument(
        "--vbs",
        type=int,
        choices=(1, 2, 3),
        metavar="{1,2,3}",
        help=(
            "Force VBS checksum mode and detection options: 1=crc8 (VBS 1.x), "
            "2=sum (VBS 2.x+), 3=sum + VBS3 white-marker detection; checksum "
            "option ignored by FAST/FASTCOMPR"
        ),
    )

    parser.set_defaults(
        split_log=True,
        tag_dir=True,
        desperate_repair=False,
        # Internal fields filled by --video-standard, --scan-from/--scan-to, --restore-backup and --restore-index.
        pal=False,
        ntsc=False,
        ntsc_in_pal=False,
        scan_from_frame=None,
        scan_to_frame=None,
        restore_incomplete_backups=False,
        restore_bad_backups=False,
        restore_backup_dir=None,
        restore_backup_index=None,
    )
    return parser


def _parse_args_with_params_gui(parser: argparse.ArgumentParser) -> argparse.Namespace | None:
    args = parser.parse_args()
    if not args.params_gui:
        return args
    if len(args.video_path) > 1:
        parser.error(f"{PARAMS_GUI_OPTION} accepts at most one input file")
    from .runtime_options_gui import select_runtime_options

    selected_argv = select_runtime_options(parser, sys.argv[1:])
    if selected_argv is None:
        return None
    sys.argv = [sys.argv[0], *selected_argv]
    return parser.parse_args()


def _open_restore_browser(args, parser) -> int:
    if args.video_path or args.gui is not None or args.params_gui:
        parser.error("--restore-browser cannot be combined with input files, --inspect or --wizard")
    from .restore_browser_gui import run_restore_browser

    try:
        return run_restore_browser(args.restore_browser, parser)
    except (OSError, ValueError) as exc:
        print(_paint(f"Error: {exc}", "light-red", stream=sys.stderr), file=sys.stderr)
        return 1


def main() -> int:
    parser = _build_arg_parser()
    if len(sys.argv) == 1:
        parser.print_help()
        return 0

    args = _parse_args_with_params_gui(parser)
    if args is None:
        return 0
    if args.restore_browser is not None:
        return _open_restore_browser(args, parser)
    supplied_cli_options = _supplied_long_options(sys.argv[1:])

    _validate_restore_backup_args(args, parser)
    _validate_option_dependencies(args, parser, supplied_cli_options)
    gui_initial_target = _resolve_gui_initial_target(args, parser)
    if gui_initial_target is not None and args.gui is None:
        parser.error("--track, --sector, --frame and --slot require --inspect")
    if args.edit and (args.gui is None or args.gui_sector is None):
        parser.error("--edit requires --inspect and --sector")

    merge_dir_result = _handle_merge_dir_request(args, parser)
    if merge_dir_result is not None:
        return merge_dir_result
    gui_load_result = _load_gui_vbss_arg(args, parser)
    if gui_load_result is None:
        gui_vbss_path, gui_vbss_dump = None, None
    else:
        gui_vbss_path, gui_vbss_dump = gui_load_result
    if args.gui is not None and gui_vbss_dump is None:
        return 1

    positional_paths = _resolve_cli_positional_paths(args, parser, gui_vbss_dump)
    vbss_input_paths = _resolve_vbss_merge_inputs(args, parser, positional_paths, gui_vbss_path)
    if vbss_input_paths is not None:
        _validate_vbss_input_options(parser, sys.argv[1:])
        if not vbss_input_paths:
            return 1
        if args.merge or len(vbss_input_paths) == 1:
            return _run_vbss_merge_inputs(args, vbss_input_paths)
        return _run_vbss_batch_inputs(args, vbss_input_paths)

    if args.merge:
        parser.error("--merge requires .vbss input file(s)")

    try:
        input_path = _validate_video_input_path(parser, positional_paths)
    except FileNotFoundError:
        return 1
    return _run_video_decode_input(
        args,
        parser,
        input_path=input_path,
        gui_vbss_path=gui_vbss_path,
        gui_initial_target=gui_initial_target,
        gui_vbss_dump=gui_vbss_dump,
    )


if __name__ == "__main__":
    raise SystemExit(main())
