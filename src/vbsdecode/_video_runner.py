from __future__ import annotations

import sys
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ._cli_argparse_helpers import _build_repair_budget
from ._cli_decode_pipeline import _RunDecodePipelineOptions
from ._cli_output_helpers import _build_index_invocation
from ._cli_video_mode import _PrepareVideoDecodeDeps
from ._vbs_file_dump import VbsFileDump
from .vbs_dump import VbsDiskDump


@dataclass(frozen=True)
class _VideoDecodeRunnerDeps:
    video_decode_default_output_root: Callable[..., Path]
    unique_output_dir: Callable[[Path], Path]
    next_available_log_path: Callable[..., Path]
    optional_log_file: Callable[..., AbstractContextManager[Any]]
    tee_writer: Callable[..., Any]
    log_invocation_header: Callable[..., None]
    prepare_video_decode_context: Callable[..., object]
    prepare_video: _PrepareVideoDecodeDeps
    run_gui_decode_inspector: Callable[..., int]
    cancellation_scope: Callable[[], AbstractContextManager[Any]]
    run_decode_pipeline: Callable[..., int]
    supplied_long_options: Callable[[list[str]], tuple[str, ...]]
    retag_video_output_root: Callable[..., None]
    paint: Callable[..., str]


def _run_video_decode_input(
    args,
    *,
    input_path: Path,
    gui_vbss_path: Path | None,
    gui_initial_target: dict[str, object] | None = None,
    gui_vbss_dump: VbsDiskDump | VbsFileDump | None = None,
    deps: _VideoDecodeRunnerDeps,
) -> int:
    verbose = args.verbose or args.very_verbose
    default_output_root = deps.video_decode_default_output_root(args, input_path)
    if args.output_dir is not None:
        output_root = args.output_dir
    else:
        output_root = (
            default_output_root
            if (args.dry_run or gui_vbss_path is not None)
            else deps.unique_output_dir(default_output_root)
        )

    original_stdout = sys.stdout
    original_stderr = sys.stderr
    log_path: Path | None = None
    rc = 1
    summary_tag_parts: tuple[str, ...] = ()

    def record_summary_tags(tag_parts: tuple[str, ...]) -> None:
        nonlocal summary_tag_parts
        summary_tag_parts = tag_parts

    try:
        if not args.dry_run and gui_vbss_path is None:
            output_root.mkdir(parents=True, exist_ok=True)
            log_path = deps.next_available_log_path(output_root, input_path.stem)
        with deps.optional_log_file(log_path) as log_file:
            if log_file is not None:
                sys.stdout = deps.tee_writer(sys.stdout, log_file)
                sys.stderr = deps.tee_writer(sys.stderr, log_file)
                deps.log_invocation_header(log_file)

            try:
                prepared_video = deps.prepare_video_decode_context(
                    args,
                    input_path,
                    deps=deps.prepare_video,
                )
            except ValueError as exc:
                print(deps.paint(f"Error: {exc}", "light-red", stream=sys.stderr), file=sys.stderr)
                rc = 1
            else:
                source = prepared_video.source
                try:
                    if gui_vbss_path is not None:
                        rc = deps.run_gui_decode_inspector(
                            source,
                            gui_vbss_path=gui_vbss_path,
                            loaded_dump=gui_vbss_dump,
                            scan_start=prepared_video.scan_start,
                            sample_effort=args.sample_effort,
                            initial_target=gui_initial_target,
                            paint=deps.paint,
                        )
                    else:
                        with deps.cancellation_scope():
                            rc = deps.run_decode_pipeline(
                                source,
                                input_path,
                                options=_RunDecodePipelineOptions(
                                    verbose=verbose,
                                    very_verbose=args.very_verbose,
                                    verify_amiga_dos=args.verify_amiga_dos,
                                    vbs_mode=prepared_video.vbs_mode,
                                    block_selection=args.block_selection,
                                    scan_start=prepared_video.scan_start,
                                    scan_stop=prepared_video.scan_stop,
                                    scan_windows=prepared_video.scan_windows,
                                    restore_backup_numbers=prepared_video.restore_backup_numbers,
                                    restore_baseline=prepared_video.restore_baseline,
                                    repair=not args.no_repair,
                                    desperate_repair=args.desperate_repair,
                                    repair_blocks=args.repair_blocks,
                                    row_jitter=args.row_jitter,
                                    y0_jitter=args.y0_jitter,
                                    col_jitter=args.col_jitter,
                                    restore_count=args.restore_count,
                                    split=args.split,
                                    split_log=args.split_log,
                                    log_errors=args.log_errors,
                                    dry_run=args.dry_run,
                                    brief=args.brief,
                                    invocation_options=prepared_video.invocation_options,
                                    index_invocation=_build_index_invocation(
                                        args,
                                        effective_options={
                                            **prepared_video.invocation_options,
                                            "scan_start": prepared_video.scan_start,
                                            "scan_stop": prepared_video.scan_stop,
                                        },
                                    ),
                                    output_format=args.output_format,
                                    detect_vbs3_marker=prepared_video.detect_vbs3_marker,
                                    show_wall_time=bool(args.wall),
                                    window_scan=bool(args.window_scan),
                                    skip_redundant_repeats=bool(args.skip_redundant_repeats),
                                    repair_budget=_build_repair_budget(
                                        max_candidates_per_block=args.repair_max_candidates_per_block,
                                        max_combinations=args.repair_max_combinations,
                                        max_passes=args.repair_max_passes,
                                        dos_crc_max_passes=args.dos_crc_repair_max_passes,
                                    ),
                                    identify_disk=bool(args.id),
                                    id_threshold=args.id_threshold,
                                    use_python_mfm=bool(args.use_python_mfm),
                                    output_root=output_root,
                                    supplied_cli_options=deps.supplied_long_options(sys.argv[1:]),
                                    on_summary_tags=record_summary_tags,
                                ),
                            )
                finally:
                    if hasattr(source, "close"):
                        source.close()
    finally:
        sys.stdout = original_stdout
        sys.stderr = original_stderr
    if gui_vbss_path is None:
        deps.retag_video_output_root(args, output_root, summary_tag_parts)
    return rc
