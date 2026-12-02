from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from . import constants as _constants_module
from ._auto_scan_mode import _AutoScanModePrecheckResult, repeated_fields_message
from ._backup_index import _RestoreBackupWindow
from ._restore_report import load_restore_baseline
from ._track_reporting import _frame_prefix
from ._vbs_file_dump import VbsFileDump, load_any_vbs_dump
from .png_input import PROBING_BINARY, FrameSource
from .vbs_dump import VbsDiskDump


@dataclass(frozen=True)
class _PreparedVideoDecodeContext:
    source: FrameSource
    scan_start: int | None
    scan_stop: int | None
    vbs_mode: str
    detect_vbs3_marker: bool
    invocation_options: dict[str, object]
    # Source-frame windows of the backups selected by --restore-backup (numbers or 'incomplete').
    scan_windows: tuple[tuple[int, int], ...] | None = None
    # (start, stop, backup number from the index) per selected backup, in source frames, sorted by start.
    restore_backup_numbers: tuple[tuple[int, int, int], ...] | None = None
    restore_baseline: dict[int, dict | None] | None = None


@dataclass(frozen=True)
class _PrepareVideoDecodeDeps:
    parser: object
    forced_scan_mode: str | None
    forced_progressive: bool
    verbose: bool
    paint: object
    interlaced_video_source_type: object
    progressive_video_source_type: object
    detect_auto_scan_mode_from_sampled_data_frames: object
    resolve_restore_backup_window: object
    resolve_incomplete_restore_backup_windows: object
    strip_scan_type_from_opened_video_info: object
    detect_video_system_from_video_info: object
    configure_video_system: object
    format_opened_video_info: object
    resolve_scan_window: object
    format_scan_timecode: object


def _prepare_video_decode_context(
    args,
    input_path: Path,
    *,
    deps: _PrepareVideoDecodeDeps,
):
    source, precheck_result, locked_prechecked_scan_mode = _open_video_source(args, input_path, deps)
    restore_window, resolved_scan_from_frame, resolved_scan_to_frame = _resolve_restore_window(args, input_path, deps)
    resolved_video_system = _print_opened_video_summary(
        args,
        source,
        precheck_result=precheck_result,
        restore_window=restore_window,
        deps=deps,
    )
    scan_start, scan_stop = _resolve_scan_window_bounds(
        args,
        source,
        resolved_scan_from_frame=resolved_scan_from_frame,
        resolved_scan_to_frame=resolved_scan_to_frame,
        deps=deps,
    )
    restore_backup_numbers = _resolve_restore_backup_frames(source, restore_window, deps=deps)
    scan_windows = _merge_restore_scan_windows(restore_backup_numbers)
    vbs_mode, detect_vbs3_marker = _resolve_vbs_mode(args.vbs)
    invocation_options = _build_video_invocation_options(
        args,
        resolved_video_system=resolved_video_system,
        vbs_mode=vbs_mode,
        locked_prechecked_scan_mode=locked_prechecked_scan_mode,
        deps=deps,
    )
    if getattr(source, "repeated_field_parity", None) is not None:
        invocation_options["repeated_field_parity"] = source.repeated_field_parity

    return _PreparedVideoDecodeContext(
        source=source,
        scan_start=scan_start,
        scan_stop=scan_stop,
        vbs_mode=vbs_mode,
        detect_vbs3_marker=detect_vbs3_marker,
        invocation_options=invocation_options,
        scan_windows=scan_windows,
        restore_backup_numbers=restore_backup_numbers,
        restore_baseline=(
            load_restore_baseline(restore_window[0].index_path, [window.backup_number for window in restore_window])
            if restore_window
            else None
        ),
    )


def _resolve_restore_backup_frames(
    source: FrameSource,
    restore_windows: Sequence[_RestoreBackupWindow] | None,
    *,
    deps: _PrepareVideoDecodeDeps,
) -> tuple[tuple[int, int, int], ...] | None:
    """``(start, stop, backup number)`` of each selected backup in source frames, sorted by start."""
    if not restore_windows:
        return None
    resolved: list[tuple[int, int, int]] = []
    for window in restore_windows:
        start, stop = deps.resolve_scan_window(source, deps.parser, None, None, window.start_frame, window.end_frame)
        if start is not None and stop is not None:
            resolved.append((start, stop, window.backup_number))
    return tuple(sorted(resolved)) or None


def _merge_restore_scan_windows(
    restore_backup_frames: tuple[tuple[int, int, int], ...] | None,
) -> tuple[tuple[int, int], ...] | None:
    """Scan windows of the selected backups with overlapping or touching windows merged.

    The decoder scans only inside these windows, so a non-contiguous selection such as ``5,6,12,14`` does not
    also decode the backups between them.
    """
    if not restore_backup_frames:
        return None
    merged: list[tuple[int, int]] = []
    for start, stop, _number in restore_backup_frames:
        if merged and start <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], stop))
        else:
            merged.append((start, stop))
    return tuple(merged)


def _open_video_source(
    args,
    input_path: Path,
    deps: _PrepareVideoDecodeDeps,
) -> tuple[FrameSource, _AutoScanModePrecheckResult | None, str | None]:
    locked_prechecked_scan_mode: str | None = None
    precheck_result: _AutoScanModePrecheckResult | None = None

    def _enable_tbc_if_requested(source: FrameSource) -> None:
        if not bool(args.tbc):
            return
        setter = getattr(source, "set_tbc_enabled", None)
        if callable(setter):
            setter(True)

    source_kwargs: dict[str, object] = {"sample_effort": args.sample_effort}
    if args.probing != PROBING_BINARY:
        source_kwargs["probing"] = args.probing
    if deps.forced_scan_mode == "i":
        source = deps.interlaced_video_source_type(
            input_path,
            field_order=args.field_order,
            **source_kwargs,
        )
        _enable_tbc_if_requested(source)
    elif deps.forced_progressive:
        source = deps.progressive_video_source_type(input_path, **source_kwargs)
        _enable_tbc_if_requested(source)
    else:
        source = deps.interlaced_video_source_type(
            input_path,
            field_order=args.field_order,
            **source_kwargs,
        )
        _enable_tbc_if_requested(source)
        source.set_scan_mode("p")
        precheck_result = deps.detect_auto_scan_mode_from_sampled_data_frames(source)
        locked_prechecked_scan_mode = precheck_result.scan_mode if precheck_result is not None else None
        rewind_source = getattr(source, "rewind", None)
        if callable(rewind_source):
            rewind_source()
        else:
            source.close()
            source = deps.interlaced_video_source_type(
                input_path,
                field_order=args.field_order,
                **source_kwargs,
            )
            _enable_tbc_if_requested(source)
        source.set_scan_mode(locked_prechecked_scan_mode or "i")
        if precheck_result is not None and precheck_result.repeated_field_parity is not None:
            source.repeated_field_parity = precheck_result.repeated_field_parity
            source.repeated_field_detection_frame = precheck_result.frame_nr
    source.ntsc_in_pal = bool(args.ntsc_in_pal)
    return source, precheck_result, locked_prechecked_scan_mode


def _resolve_restore_window(
    args,
    input_path: Path,
    deps: _PrepareVideoDecodeDeps,
) -> tuple[tuple[_RestoreBackupWindow, ...] | None, int | None, int | None]:
    restore_windows: tuple[_RestoreBackupWindow, ...] | None = None
    resolved_scan_from_frame = args.scan_from_frame
    resolved_scan_to_frame = args.scan_to_frame
    if args.restore_backup is not None:
        try:
            restore_windows = tuple(
                deps.resolve_restore_backup_window(
                    input_path,
                    backup_number,
                    restore_backup_dir=args.restore_backup_dir,
                    restore_backup_index=args.restore_backup_index,
                )
                for backup_number in args.restore_backup
            )
        except ValueError as exc:
            deps.parser.error(str(exc))
        resolved_scan_from_frame = min(window.start_frame for window in restore_windows)
        resolved_scan_to_frame = max(window.end_frame for window in restore_windows)
    elif args.restore_incomplete_backups or getattr(args, "restore_bad_backups", False):
        try:
            restore_windows = deps.resolve_incomplete_restore_backup_windows(
                input_path,
                restore_backup_dir=args.restore_backup_dir,
                restore_backup_index=args.restore_backup_index,
                **({"bad_only": True} if getattr(args, "restore_bad_backups", False) else {}),
            )
        except ValueError as exc:
            deps.parser.error(str(exc))
        resolved_scan_from_frame = min(window.start_frame for window in restore_windows)
        resolved_scan_to_frame = max(window.end_frame for window in restore_windows)
    return restore_windows, resolved_scan_from_frame, resolved_scan_to_frame


def _print_opened_video_summary(
    args,
    source: FrameSource,
    *,
    precheck_result: _AutoScanModePrecheckResult | None,
    restore_window: Sequence[_RestoreBackupWindow] | None,
    deps: _PrepareVideoDecodeDeps,
) -> str:
    opened_video_info = deps.strip_scan_type_from_opened_video_info(source.video_info)
    forced_video_system = "ntsc" if (args.ntsc or args.ntsc_in_pal) else "pal" if args.pal else None
    forced_video_system_label = "NTSC in PAL capture" if args.ntsc_in_pal else None
    detected_video_system, video_width, video_height, video_ratio = deps.detect_video_system_from_video_info(
        opened_video_info
    )
    resolved_video_system = forced_video_system or detected_video_system or "pal"
    if resolved_video_system != _constants_module.VIDEO_SYSTEM:
        deps.configure_video_system(resolved_video_system)
    opened_video_line = opened_video_info
    if forced_video_system is None:
        opened_video_line = deps.format_opened_video_info(
            opened_video_info,
            detected_video_system=detected_video_system,
            video_width=video_width,
            video_height=video_height,
            video_ratio=video_ratio,
        )
    print(f"{deps.paint('Opened video:', 'track')} {opened_video_line}")
    if precheck_result is not None:
        label = "progressive" if precheck_result.scan_mode == "p" else "interlaced"
        frames_text = ", ".join(precheck_result.sampled_data_frame_ids)
        print(f"{deps.paint('Video scan type detected:', 'track')} {label} (analyzed frame(s): {frames_text})")
        if precheck_result.repeated_field_parity is not None:
            prefix = _frame_prefix(source, precheck_result.frame_nr, show_timestamps=True, wall_elapsed=0.0)
            print(f"{prefix} {deps.paint(repeated_fields_message, 'track')}".lstrip())
    if forced_video_system is not None:
        label = forced_video_system_label or forced_video_system.upper()
        print(f"{deps.paint('Video system:', 'track')} {label} (forced)")
    if restore_window is not None:
        if getattr(args, "restore_bad_backups", False):
            print(f"{deps.paint('Restore bad backups:', 'track')} {_format_restore_windows(restore_window)}")
        elif args.restore_incomplete_backups:
            print(f"{deps.paint('Restore incomplete backups:', 'track')} {_format_restore_windows(restore_window)}")
        elif len(restore_window) == 1:
            window = restore_window[0]
            print(
                f"{deps.paint('Restore backup:', 'track')} {window.backup_number:03d} - {window.label} "
                f"{deps.paint(f'(frames {window.start_frame}-{window.end_frame})', 'light-blue')}"
            )
        else:
            print(f"{deps.paint('Restore backups:', 'track')} {_format_restore_windows(restore_window)}")
    return resolved_video_system


def _format_restore_windows(restore_windows: Sequence[_RestoreBackupWindow]) -> str:
    """Each selected backup with its own frame window; only these windows are scanned."""
    return ", ".join(
        f"{window.backup_number:03d} (frames {window.start_frame}-{window.end_frame})" for window in restore_windows
    )


def _resolve_scan_window_bounds(
    args,
    source: FrameSource,
    *,
    resolved_scan_from_frame: int | None,
    resolved_scan_to_frame: int | None,
    deps: _PrepareVideoDecodeDeps,
) -> tuple[int | None, int | None]:
    scan_start, scan_stop = deps.resolve_scan_window(
        source,
        deps.parser,
        args.scan_from,
        args.scan_to,
        resolved_scan_from_frame,
        resolved_scan_to_frame,
    )
    if scan_start is not None or scan_stop is not None:
        start_text = (
            deps.format_scan_timecode(args.scan_from)
            if args.scan_from is not None
            else f"frame {resolved_scan_from_frame}"
            if resolved_scan_from_frame is not None
            else "start"
        )
        stop_text = (
            deps.format_scan_timecode(args.scan_to)
            if args.scan_to is not None
            else f"frame {resolved_scan_to_frame}"
            if resolved_scan_to_frame is not None
            else "end"
        )
        frame_start = scan_start if scan_start is not None else 0
        frame_stop = scan_stop if scan_stop is not None else source.frame_count - 1
        if getattr(source, "scan_mode", None) == "i" and hasattr(source, "to_progressive_frame_number"):
            frame_start = source.to_progressive_frame_number(frame_start)
            frame_stop = source.to_progressive_frame_number(frame_stop)
        print(
            f"{deps.paint('Scan window:', 'track')} {start_text}..{stop_text} "
            f"{deps.paint(f'(frames {frame_start}-{frame_stop})', 'light-blue')}"
        )
    return scan_start, scan_stop


def _resolve_vbs_mode(vbs_value: int) -> tuple[str, bool]:
    vbs_mode = "auto"
    if vbs_value == 1:
        vbs_mode = "crc8"
    elif vbs_value in (2, 3):
        vbs_mode = "sum"
    return vbs_mode, vbs_value == 3


def _build_video_invocation_options(
    args,
    *,
    resolved_video_system: str,
    vbs_mode: str,
    locked_prechecked_scan_mode: str | None,
    deps: _PrepareVideoDecodeDeps,
) -> dict[str, object]:
    invocation_options = {
        "video": True,
        "scan": deps.forced_scan_mode or locked_prechecked_scan_mode or "i",
        "field_order": args.field_order,
        "ntsc_in_pal": bool(args.ntsc_in_pal),
        "sample_effort": args.sample_effort,
        "probing": args.probing,
        "tbc": bool(args.tbc),
        "scan_from": args.scan_from,
        "scan_to": args.scan_to,
        "restore_backup": args.restore_backup,
        "restore_incomplete_backups": bool(args.restore_incomplete_backups),
        "restore_bad_backups": bool(getattr(args, "restore_bad_backups", False)),
        "restore_backup_dir": None if args.restore_backup_dir is None else str(args.restore_backup_dir),
        "restore_backup_index": None if args.restore_backup_index is None else str(args.restore_backup_index),
        "brief": bool(args.brief),
        "verbose": bool(deps.verbose),
        "very_verbose": bool(args.very_verbose),
        "vbs": args.vbs,
        "verify_amiga_dos": bool(args.verify_amiga_dos),
        "block_selection": args.block_selection,
        "no_repair": bool(args.no_repair),
        "desperate_repair": bool(args.desperate_repair),
        "repair_blocks": list(args.repair_blocks),
        "repair_max_candidates_per_block": args.repair_max_candidates_per_block,
        "repair_max_combinations": args.repair_max_combinations,
        "repair_max_passes": args.repair_max_passes,
        "dos_crc_repair_max_passes": args.dos_crc_repair_max_passes,
        "skip_redundant_repeats": bool(args.skip_redundant_repeats),
        "row_jitter": args.row_jitter,
        "y0_jitter": args.y0_jitter,
        "col_jitter": args.col_jitter,
        "restore_count": args.restore_count,
        "split": bool(args.split),
        "split_log": bool(args.split_log),
        "output_format": args.output_format,
        "id": bool(args.id),
        "id_threshold": args.id_threshold,
        "log_errors": bool(args.log_errors),
        "dry_run": bool(args.dry_run),
        "wall": bool(args.wall),
        "vbs_mode": vbs_mode,
        "video_system": resolved_video_system,
    }
    return invocation_options


def _run_gui_decode_inspector(
    source: FrameSource,
    *,
    gui_vbss_path: Path,
    scan_start: int | None,
    sample_effort: int,
    initial_target: dict[str, object] | None,
    paint,
    loaded_dump: VbsDiskDump | VbsFileDump | None = None,
) -> int:
    if loaded_dump is None:
        loaded_dump = load_any_vbs_dump(gui_vbss_path)
    _restore_gui_invocation_options(source, loaded_dump)
    from .gui import run_vbs_inspector
    from .png_input import centered_bbox as _centered_bbox

    frames = source.frame_numbers()
    first_nr = frames[0] if frames else 0
    initial_frame = scan_start if scan_start is not None else first_nr
    try:
        first_gray = source.load_gray(first_nr)
        height, width = first_gray.shape
        initial_bbox = _centered_bbox((width, height))
    except Exception:
        initial_bbox = (43, 15, 747, 559)
    print(
        f"{paint('Opening decode inspector — close the window to exit.', 'track')} "
        f"{paint(str(gui_vbss_path), 'light-blue')}"
    )
    try:
        run_kwargs = {
            "initial_bbox": initial_bbox,
            "initial_frame": initial_frame,
            "initial_sample_effort": sample_effort,
            "vbss_path": gui_vbss_path,
            "loaded_dump": loaded_dump,
        }
        if initial_target is not None:
            run_kwargs["initial_target"] = initial_target
        run_vbs_inspector(source, **run_kwargs)
    finally:
        if hasattr(source, "close"):
            source.close()
    print(f"{paint('Decode inspector closed.', 'ok')}")
    return 0


def _restore_gui_invocation_options(source: FrameSource, dump: VbsDiskDump | VbsFileDump) -> None:
    invocation = dump.invocation
    if not isinstance(invocation, dict):
        return

    video_system = invocation.get("video_system")
    if video_system in {"ntsc", "pal"}:
        _constants_module.set_video_system(video_system)

    ntsc_in_pal = invocation.get("ntsc_in_pal")
    if isinstance(ntsc_in_pal, bool):
        source.ntsc_in_pal = ntsc_in_pal
