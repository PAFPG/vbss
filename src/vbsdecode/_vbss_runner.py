from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ._cli_output_helpers import _build_index_invocation
from ._decode_types import _DiskDecodeSummary, _DiskPhaseTimings
from ._phase2_pipeline import _MergeToAdfOptions
from ._restore_report import print_restore_comparison


@dataclass(frozen=True)
class _VbssRunnerDeps:
    effective_vbs_mode: Callable[[object], str]
    default_output_root: Callable[[tuple[Path, ...]], Path]
    default_log_root: Callable[[tuple[Path, ...]], Path]
    next_available_log_path: Callable[..., Path]
    optional_log_file: Callable[..., AbstractContextManager[Any]]
    tee_writer: Callable[..., Any]
    log_invocation_header: Callable[..., None]
    merge_vbs_to_adf: Callable[..., object]
    build_repair_budget: Callable[..., object]
    perf_counter: Callable[[], float]
    preload_identification_indexes: Callable[..., tuple[object | None, object | None]]
    write_vbss_backup_index: Callable[..., Path | None]
    build_vbss_backup_index_payload: Callable[..., dict[str, object]]
    print_total_disk_summary: Callable[..., None]
    paint: Callable[..., str]
    program_version: str


def _run_vbss_merge_request(
    args,
    input_paths: tuple[Path, ...],
    *,
    deps: _VbssRunnerDeps,
    auto_output_root: Path | None = None,
    auto_log_root: Path | None = None,
    preloaded_tosec_index=None,
    preloaded_adfw_index=None,
):
    vbs_mode = deps.effective_vbs_mode(args)
    output_root = (
        args.output_dir if args.output_dir is not None else (auto_output_root or deps.default_output_root(input_paths))
    )
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    log_path: Path | None = None
    try:
        stdout_is_tty = bool(getattr(original_stdout, "isatty", lambda: False)())
        stderr_is_tty = bool(getattr(original_stderr, "isatty", lambda: False)())
        if not args.dry_run and stdout_is_tty and stderr_is_tty:
            log_path = deps.next_available_log_path(
                auto_log_root or deps.default_log_root(input_paths),
                input_paths[0].stem,
                subdir_name="log",
                include_numeric_prefix=False,
            )
        with deps.optional_log_file(log_path) as log_file:
            if log_file is not None:
                sys.stdout = deps.tee_writer(sys.stdout, log_file)
                sys.stderr = deps.tee_writer(sys.stderr, log_file)
                deps.log_invocation_header(log_file)
            try:
                return deps.merge_vbs_to_adf(
                    input_paths,
                    options=_MergeToAdfOptions(
                        output_path=None,
                        verify_amiga_dos=args.verify_amiga_dos,
                        repair=not args.no_repair,
                        desperate_repair=args.desperate_repair,
                        repair_blocks=args.repair_blocks,
                        block_selection=args.block_selection,
                        dry_run=args.dry_run,
                        vbs_mode=vbs_mode,
                        _output_root=output_root,
                        output_format=args.output_format,
                        verbose=args.verbose or args.very_verbose,
                        very_verbose=args.very_verbose,
                        log_errors=args.log_errors,
                        brief=args.brief,
                        show_wall_time=args.wall,
                        start_time=deps.perf_counter(),
                        repair_budget=deps.build_repair_budget(
                            max_candidates_per_block=args.repair_max_candidates_per_block,
                            max_combinations=args.repair_max_combinations,
                            max_passes=args.repair_max_passes,
                            dos_crc_max_passes=args.dos_crc_repair_max_passes,
                        ),
                        identify_disk=bool(args.id),
                        id_threshold=args.id_threshold,
                        _preloaded_tosec_index=preloaded_tosec_index,
                        _preloaded_adfw_index=preloaded_adfw_index,
                    ),
                )
            except ValueError as exc:
                print(deps.paint(f"Error: {exc}", "bad", stream=sys.stderr), file=sys.stderr)
                return None
    finally:
        sys.stdout = original_stdout
        sys.stderr = original_stderr


def _merge_result_to_disk_summary(input_path: Path, result) -> _DiskDecodeSummary:
    return _DiskDecodeSummary(
        output_path=result.output_path,
        label=result.label or input_path.stem,
        first_data_frame=0,
        last_frame=0,
        correct_tracks=result.correct_tracks,
        bad_tracks=result.bad_tracks,
        correct_sectors=result.correct_sectors,
        bad_sectors=result.bad_sectors,
        total_time=0.0,
        phase_timings=_DiskPhaseTimings(),
        missing_sectors=result.missing_sectors,
        total_vbs_blocks_detected=result.total_vbs_blocks_detected,
        total_vbs_blocks_missed=result.total_vbs_blocks_missed,
        sum_checksum_matches=result.sum_checksum_matches,
        crc8_checksum_matches=result.crc8_checksum_matches,
        detected_vbs_version=result.detected_vbs_version,
        quality_score_bp=result.quality_score_bp,
        recovery_score_bp=result.recovery_score_bp,
        disk_identification=result.disk_identification,
        bad_sector_list=result.bad_sector_list,
        bad_unused_sector_list=getattr(result, "bad_unused_sector_list", ()),
        missing_unused_sectors=getattr(result, "missing_unused_sectors", 0),
        sector_status_tooltip=getattr(result, "sector_status_tooltip", None),
        unconfirmed_sectors=len(getattr(result, "unconfirmed_sector_list", ())),
        repair_disabled=result.repair_disabled,
        desperate_repair_used=result.desperate_repair_used,
        repair_budget_hit=result.repair_budget_hit,
        verify_amiga_dos_used=result.verify_amiga_dos_used,
    )


def _vbss_batch_index_entries(batch_results) -> list[dict[str, object]]:
    entries: list[dict[str, object]] = []
    for input_path, result in batch_results:
        if result is None:
            continue
        entries.append(
            {
                "backup_name": result.label or input_path.stem,
                "dump_path": str(input_path.resolve()),
                "output_path": str(result.output_path.resolve()),
                **(getattr(result, "report_metadata", None) or {}),
                "bad_sectors": result.bad_sectors,
                "bad_unused_sectors": len(getattr(result, "bad_unused_sector_list", ())),
                "missing_unused_sectors": getattr(result, "missing_unused_sectors", 0),
                "sector_status_tooltip": getattr(result, "sector_status_tooltip", None),
                "missing_sectors": result.missing_sectors,
                "unconfirmed_sectors": len(getattr(result, "unconfirmed_sector_list", ())),
                "disk_identification": result.disk_identification,
                "decoded": True,
                "interrupted": False,
                "quality_score_bp": result.quality_score_bp,
                "recovery_score_bp": result.recovery_score_bp,
                "total_vbs_blocks_detected": result.total_vbs_blocks_detected,
                "total_vbs_blocks_missed": result.total_vbs_blocks_missed,
                "sum_checksum_matches": result.sum_checksum_matches,
                "crc8_checksum_matches": result.crc8_checksum_matches,
                "detected_vbs_version": result.detected_vbs_version,
            }
        )
    return entries


def _print_restore_batch_comparison(args, batch_results) -> None:
    baseline = getattr(args, "restore_baseline", None)
    if baseline is None:
        return
    entries = []
    for input_path, result in batch_results:
        if result is None or result.rc != 0:
            continue
        entry = _vbss_batch_index_entries([(input_path, result)])[0]
        entry["backup_number"] = int(input_path.name.partition(" - ")[0])
        entries.append(entry)
    print_restore_comparison(baseline, entries)


def _write_vbss_batch_index(
    output_root: Path,
    batch_results,
    *,
    dry_run: bool,
    total_wall: float | None,
    deps: _VbssRunnerDeps,
    invocation: dict[str, object] | None = None,
) -> Path | None:
    return deps.write_vbss_backup_index(
        output_root,
        _vbss_batch_index_entries(batch_results),
        dry_run=dry_run,
        total_wall=total_wall,
        build_vbss_backup_index_payload=(
            lambda output_dir, entries, total_wall=None: deps.build_vbss_backup_index_payload(
                output_dir,
                entries,
                program_version=deps.program_version,
                total_wall=total_wall,
                invocation=invocation,
            )
        ),
    )


def _print_vbss_batch_summary(
    batch_results,
    *,
    total_wall: float,
    vbs_mode: str,
    deps: _VbssRunnerDeps,
) -> None:
    summaries = [
        _merge_result_to_disk_summary(input_path, result) for input_path, result in batch_results if result is not None
    ]
    if not summaries:
        print()
        print(deps.paint("Final multi-disk summary (0 disks):", "track"))
        print(f"  Total Time Taken:         {total_wall:.1f}s")
        return
    print()
    deps.print_total_disk_summary(summaries, vbs_mode, total_wall=total_wall, stream=sys.stdout)


def _run_vbss_batch_inputs(
    args,
    input_paths: tuple[Path, ...],
    *,
    deps: _VbssRunnerDeps,
) -> int:
    batch_results: list[tuple[Path, object | None]] = []
    batch_start_time = deps.perf_counter()
    rc = 0
    total_inputs = len(input_paths)
    preloaded_tosec_index = None
    preloaded_adfw_index = None
    vbs_mode = deps.effective_vbs_mode(args)
    if total_inputs > 1 and args.id:
        preloaded_tosec_index, preloaded_adfw_index = deps.preload_identification_indexes(
            identify_disk=True,
            brief=args.brief,
            preload_adfw=True,
            stream=sys.stdout,
        )
    for index, input_path in enumerate(input_paths, start=1):
        if total_inputs > 1:
            if index > 1:
                print()
            print(deps.paint(f"[{index}/{total_inputs}] Processing {input_path}", "track"))
        result = _run_vbss_merge_request(
            args,
            (input_path,),
            deps=deps,
            preloaded_tosec_index=preloaded_tosec_index,
            preloaded_adfw_index=preloaded_adfw_index,
        )
        batch_results.append((input_path, result))
        if result is None:
            rc = 1
            continue
        if result.rc != 0:
            rc = result.rc
    total_wall = deps.perf_counter() - batch_start_time
    if total_inputs > 1:
        _print_vbss_batch_summary(
            batch_results,
            total_wall=total_wall,
            vbs_mode=vbs_mode,
            deps=deps,
        )
    index_path = _write_vbss_batch_index(
        args.output_dir if args.output_dir is not None else input_paths[0].parent,
        batch_results,
        dry_run=args.dry_run,
        total_wall=total_wall,
        deps=deps,
        invocation=_build_index_invocation(args),
    )
    if index_path is not None:
        if args.dry_run:
            print(f"  Dry run: would save VBSS backup index to {deps.paint(str(index_path), 'track')}")
        else:
            print(f"  Saved VBSS backup index: {deps.paint(str(index_path), 'track')}")
    _print_restore_batch_comparison(args, batch_results)
    return rc


def _run_vbss_merge_dir_requests(
    args,
    merge_requests: Sequence[object],
    *,
    output_root: Path,
    deps: _VbssRunnerDeps,
) -> int:
    total_requests = len(merge_requests)
    if total_requests == 1:
        start_time = deps.perf_counter()
        result = _run_vbss_merge_request(
            args,
            merge_requests[0].input_paths,
            auto_output_root=output_root,
            auto_log_root=output_root,
            deps=deps,
        )
        if result is None:
            return 1
        _write_vbss_batch_index(
            args.output_dir if args.output_dir is not None else output_root,
            [(merge_requests[0].input_paths[0], result)],
            dry_run=args.dry_run,
            total_wall=deps.perf_counter() - start_time,
            deps=deps,
            invocation=_build_index_invocation(args),
        )
        return result.rc

    batch_results: list[tuple[Path, object | None]] = []
    batch_start_time = deps.perf_counter()
    rc = 0
    preloaded_tosec_index = None
    preloaded_adfw_index = None
    if args.id:
        preloaded_tosec_index, preloaded_adfw_index = deps.preload_identification_indexes(
            identify_disk=True,
            brief=args.brief,
            preload_adfw=True,
            stream=sys.stdout,
        )
    for index, merge_request in enumerate(merge_requests, start=1):
        if index > 1:
            print()
        print(
            deps.paint(
                f"[{index}/{total_requests}] Merging disk {merge_request.disk_index:03d} "
                f"from {len(merge_request.input_paths)} source(s)",
                "track",
            )
        )
        result = _run_vbss_merge_request(
            args,
            merge_request.input_paths,
            auto_output_root=output_root,
            auto_log_root=output_root,
            preloaded_tosec_index=preloaded_tosec_index,
            preloaded_adfw_index=preloaded_adfw_index,
            deps=deps,
        )
        batch_results.append((merge_request.input_paths[0], result))
        if result is None:
            rc = 1
            continue
        if result.rc != 0:
            rc = result.rc
    total_wall = deps.perf_counter() - batch_start_time
    _print_vbss_batch_summary(
        batch_results,
        total_wall=total_wall,
        vbs_mode=deps.effective_vbs_mode(args),
        deps=deps,
    )
    index_path = _write_vbss_batch_index(
        output_root,
        batch_results,
        dry_run=args.dry_run,
        total_wall=total_wall,
        deps=deps,
        invocation=_build_index_invocation(args),
    )
    if index_path is not None:
        if args.dry_run:
            print(f"  Dry run: would save VBSS backup index to {deps.paint(str(index_path), 'track')}")
        else:
            print(f"  Saved VBSS backup index: {deps.paint(str(index_path), 'track')}")
    return rc


def _run_vbss_merge_inputs(
    args,
    input_paths: tuple[Path, ...],
    *,
    deps: _VbssRunnerDeps,
) -> int:
    start_time = deps.perf_counter()
    result = _run_vbss_merge_request(args, input_paths, deps=deps)
    if result is None:
        _print_restore_batch_comparison(args, [])
        return 1
    index_path = _write_vbss_batch_index(
        args.output_dir if args.output_dir is not None else deps.default_output_root(input_paths),
        [(input_paths[0], result)],
        dry_run=args.dry_run,
        total_wall=deps.perf_counter() - start_time,
        deps=deps,
        invocation=_build_index_invocation(args),
    )
    if index_path is not None:
        if args.dry_run:
            print(f"  Dry run: would save VBSS backup index to {deps.paint(str(index_path), 'track')}")
        else:
            print(f"  Saved VBSS backup index: {deps.paint(str(index_path), 'track')}")
    _print_restore_batch_comparison(args, [(input_paths[0], result)] if len(input_paths) == 1 else [])
    return result.rc
