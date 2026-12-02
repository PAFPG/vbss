from __future__ import annotations

import multiprocessing
import os
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field

from ._amigados_summary import _DosVerificationSummary, _summarize_amigados_checks
from ._decode_types import _FrameDecodeBlocks
from ._merge_reporting import _count_repaired_blocks
from ._phase2_resources import phase2_worker_count
from .block_decode import DecodedBlock, get_active_checksum_mode, set_active_checksum_mode
from .constants import SECTORS_PER_TRACK
from .floppy_restore import (
    ChecksumTrackVariant,
    RepairBudget,
    bad_sector_marker_bytes,
    find_checksum_valid_track_variants,
)


@dataclass
class _MergedTrackFinalizeStats:
    total_good_sectors: int = 0
    total_bad_sectors: int = 0
    total_mfm_bad_sectors: int = 0
    total_vbs_present: int = 0
    total_vbs_missing: int = 0
    total_repaired_blocks: int = 0
    total_known_repaired_sectors: int = 0
    correct_tracks: int = 0
    bad_tracks: int = 0
    all_bad_sectors: list[tuple[int, int]] = field(default_factory=list)
    mfm_bad_sectors: list[tuple[int, int]] = field(default_factory=list)
    dos_bad_sectors: list[tuple[int, int]] = field(default_factory=list)


@dataclass(frozen=True)
class _MergedTrackAssemblyRequest:
    merged_track: object
    adf_track_count: int
    adf_sector_size: int
    adf_data: bytearray
    raw_tracks_by_track_nr: dict[int, bytes]
    decoded_sector_payloads_by_track: dict[int, dict[int, bytes]]
    mfm_bad_sector_nrs_by_track: dict[int, set[int]]
    dos_bad_sector_nrs: set[int]


@dataclass(frozen=True)
class _MergedTrackAssemblyResult:
    track_nr: int
    sector_payloads: dict[int, bytes]
    mfm_bad_sector_nrs: set[int]
    combined_bad_sector_nrs: set[int]
    good_sectors: int


def _assemble_merged_track(
    request: _MergedTrackAssemblyRequest,
    finalized: _MergedTrackFinalizeStats,
) -> _MergedTrackAssemblyResult | None:
    merged_track = request.merged_track
    track_nr = merged_track.group_key
    if track_nr < 0 or track_nr >= request.adf_track_count:
        return None

    request.raw_tracks_by_track_nr[track_nr] = merged_track.raw_track
    base_offset = track_nr * SECTORS_PER_TRACK * request.adf_sector_size
    sector_payloads: dict[int, bytes] = {}
    for sector in merged_track.sectors:
        if 0 <= sector.sector_nr < SECTORS_PER_TRACK:
            sector_offset = base_offset + sector.sector_nr * request.adf_sector_size
            request.adf_data[sector_offset : sector_offset + request.adf_sector_size] = sector.payload
            sector_payloads[sector.sector_nr] = sector.payload
    request.decoded_sector_payloads_by_track[track_nr] = dict(sector_payloads)

    mfm_bad_sector_nrs = request.mfm_bad_sector_nrs_by_track.get(track_nr)
    if mfm_bad_sector_nrs is None:
        mfm_bad_sector_nrs = {
            sector.sector_nr
            for sector in merged_track.sectors
            if not sector.checksum_ok and 0 <= sector.sector_nr < SECTORS_PER_TRACK
        }
    mfm_bad_sector_nrs = set(mfm_bad_sector_nrs)
    request.mfm_bad_sector_nrs_by_track[track_nr] = mfm_bad_sector_nrs

    finalized.total_mfm_bad_sectors += len(mfm_bad_sector_nrs)
    finalized.total_vbs_present += merged_track.present_block_count
    finalized.total_vbs_missing += merged_track.missing_block_count
    finalized.total_repaired_blocks += _count_repaired_blocks(merged_track.repair_report)
    finalized.total_known_repaired_sectors += len(getattr(merged_track, "known_repaired_sector_nrs", ()))

    combined_bad_sector_nrs = mfm_bad_sector_nrs | request.dos_bad_sector_nrs
    good_sectors = SECTORS_PER_TRACK - len(combined_bad_sector_nrs)
    finalized.total_good_sectors += good_sectors
    finalized.total_bad_sectors += len(combined_bad_sector_nrs)
    if combined_bad_sector_nrs:
        finalized.bad_tracks += 1
    else:
        finalized.correct_tracks += 1
    finalized.all_bad_sectors.extend((track_nr, sector_nr) for sector_nr in sorted(combined_bad_sector_nrs))
    finalized.mfm_bad_sectors.extend((track_nr, sector_nr) for sector_nr in sorted(mfm_bad_sector_nrs))
    finalized.dos_bad_sectors.extend((track_nr, sector_nr) for sector_nr in sorted(request.dos_bad_sector_nrs))

    return _MergedTrackAssemblyResult(
        track_nr=track_nr,
        sector_payloads=sector_payloads,
        mfm_bad_sector_nrs=mfm_bad_sector_nrs,
        combined_bad_sector_nrs=combined_bad_sector_nrs,
        good_sectors=good_sectors,
    )


def _missing_track_nrs(adf_track_count: int, present_track_nrs) -> tuple[int, ...]:
    present_track_nr_set = set(present_track_nrs)
    return tuple(track_nr for track_nr in range(adf_track_count) if track_nr not in present_track_nr_set)


def _fill_missing_tracks(
    adf_data: bytearray,
    *,
    adf_track_count: int,
    expected_track_count: int,
    adf_sector_size: int,
    present_track_nrs,
) -> tuple[int, ...]:
    missing_track_nrs = _missing_track_nrs(
        min(adf_track_count, expected_track_count),
        present_track_nrs,
    )
    if not missing_track_nrs:
        return ()

    track_size = SECTORS_PER_TRACK * adf_sector_size
    missing_track_fill = bad_sector_marker_bytes(track_size)
    for track_nr in missing_track_nrs:
        base_offset = track_nr * track_size
        adf_data[base_offset : base_offset + track_size] = missing_track_fill
    return missing_track_nrs


@dataclass(frozen=True)
class _MergeTrackFinalizeRequest:
    merged_tracks: Sequence[object]
    adf_track_count: int
    expected_track_count: int
    adf_sector_size: int
    adf_data: bytearray
    raw_tracks_by_track_nr: dict[int, bytes]
    dos_summary: _DosVerificationSummary
    decoded_sector_payloads_by_track: dict[int, dict[int, bytes]]
    mfm_bad_sector_nrs_by_track: dict[int, set[int]]
    brief: bool
    show_progress: Callable[[str, int, int], None]
    clear_progress: Callable[[], None]
    report_invalid_track: Callable[[int], None]
    report_assembled_track: Callable[[object, _MergedTrackAssemblyResult, set[int]], None]


def _finalize_merged_tracks(request: _MergeTrackFinalizeRequest) -> _MergedTrackFinalizeStats:
    finalized = _MergedTrackFinalizeStats()
    finalize_total = len(request.merged_tracks)
    if request.brief:
        request.show_progress("Finalizing merged tracks", 0, finalize_total)
    for finalize_index, merged_track in enumerate(request.merged_tracks, start=1):
        track_nr = merged_track.group_key
        dos_bad_sector_nrs = set(request.dos_summary.bad_sector_nrs_by_track.get(track_nr, ()))
        assembly = _assemble_merged_track(
            _MergedTrackAssemblyRequest(
                merged_track=merged_track,
                adf_track_count=request.adf_track_count,
                adf_sector_size=request.adf_sector_size,
                adf_data=request.adf_data,
                raw_tracks_by_track_nr=request.raw_tracks_by_track_nr,
                decoded_sector_payloads_by_track=request.decoded_sector_payloads_by_track,
                mfm_bad_sector_nrs_by_track=request.mfm_bad_sector_nrs_by_track,
                dos_bad_sector_nrs=dos_bad_sector_nrs,
            ),
            finalized,
        )
        if assembly is None:
            request.report_invalid_track(track_nr)
            continue
        request.report_assembled_track(merged_track, assembly, dos_bad_sector_nrs)
        if request.brief:
            request.show_progress("Finalizing merged tracks", finalize_index, finalize_total)
    _fill_missing_tracks(
        request.adf_data,
        adf_track_count=request.adf_track_count,
        expected_track_count=request.expected_track_count,
        adf_sector_size=request.adf_sector_size,
        present_track_nrs=request.decoded_sector_payloads_by_track.keys(),
    )
    if request.brief:
        request.clear_progress()
    return finalized


@dataclass(frozen=True)
class _MergeDiagnosticsRequest:
    dumps: Sequence[object]
    merged_tracks: Sequence[object]
    verify_amiga_dos: bool
    verbose: bool
    very_verbose: bool
    log_errors: bool
    adf_track_count: int


@dataclass(frozen=True)
class _MergeDiagnosticsResult:
    blocks_by_group_key: dict[int, tuple[DecodedBlock, ...]]
    frame_reports_by_group_key: dict[int, tuple[_FrameDecodeBlocks, ...]]
    dos_summary: _DosVerificationSummary
    dos_disk_detected: bool | None
    dos_checks_total: int
    dos_checks_failed: int
    decoded_sector_payloads_by_track: dict[int, dict[int, bytes]]
    mfm_bad_sector_nrs_by_track: dict[int, set[int]]


def _collect_merge_diagnostics(request: _MergeDiagnosticsRequest) -> _MergeDiagnosticsResult:
    dos_summary = _DosVerificationSummary(
        disk_detected=False,
        checks_total=0,
        checks_failed=0,
        bad_sector_nrs_by_track={},
    )
    dos_disk_detected: bool | None = None
    dos_checks_total = 0
    dos_checks_failed = 0
    decoded_sector_payloads_by_track: dict[int, dict[int, bytes]] = {}
    mfm_bad_sector_nrs_by_track: dict[int, set[int]] = {}
    blocks_by_group_key: dict[int, tuple[DecodedBlock, ...]] = {}
    frame_reports_by_group_key: dict[int, tuple[_FrameDecodeBlocks, ...]] = {}

    if request.verbose or request.very_verbose or request.log_errors:
        multi_file_merge = len(request.dumps) > 1
        for dump in request.dumps:
            for track in dump.tracks:
                if multi_file_merge:
                    group_key = track.source_track_index
                else:
                    group_key = track.track_nr if track.track_nr is not None else track.source_track_index
                prev_blocks = blocks_by_group_key.get(group_key, ())
                blocks_by_group_key[group_key] = prev_blocks + track.blocks
                reconstructed: list[_FrameDecodeBlocks] = []
                for frame_report in track.frame_reports:
                    frame_blocks = track.blocks[
                        frame_report.start_index : frame_report.start_index + frame_report.block_count
                    ]
                    reconstructed.append(
                        _FrameDecodeBlocks(
                            frame_number=frame_report.frame_number,
                            start_index=len(prev_blocks) + frame_report.start_index,
                            blocks=frame_blocks,
                            empty_slot_indices=frame_report.empty_slot_indices,
                            frame_top=frame_report.frame_top,
                            slot_errors=frame_report.slot_errors,
                        )
                    )
                prev_reports = frame_reports_by_group_key.get(group_key, ())
                frame_reports_by_group_key[group_key] = prev_reports + tuple(reconstructed)

    if request.verify_amiga_dos:
        for merged_track in request.merged_tracks:
            track_nr = merged_track.group_key
            if track_nr < 0 or track_nr >= request.adf_track_count:
                continue
            decoded_sector_payloads_by_track[track_nr] = {
                sector.sector_nr: sector.payload
                for sector in merged_track.sectors
                if 0 <= sector.sector_nr < SECTORS_PER_TRACK
            }
            mfm_bad_sector_nrs_by_track[track_nr] = {
                sector.sector_nr
                for sector in merged_track.sectors
                if not sector.checksum_ok and 0 <= sector.sector_nr < SECTORS_PER_TRACK
            }

        dos_summary = _summarize_amigados_checks(decoded_sector_payloads_by_track)
        dos_disk_detected = dos_summary.disk_detected
        dos_checks_total = dos_summary.checks_total
        dos_checks_failed = dos_summary.checks_failed

    return _MergeDiagnosticsResult(
        blocks_by_group_key=blocks_by_group_key,
        frame_reports_by_group_key=frame_reports_by_group_key,
        dos_summary=dos_summary,
        dos_disk_detected=dos_disk_detected,
        dos_checks_total=dos_checks_total,
        dos_checks_failed=dos_checks_failed,
        decoded_sector_payloads_by_track=decoded_sector_payloads_by_track,
        mfm_bad_sector_nrs_by_track=mfm_bad_sector_nrs_by_track,
    )


@dataclass(frozen=True)
class _MergeAmbiguityScanRequest:
    dumps: Sequence[object]
    merged_tracks: Sequence[object]
    identify_disk: bool
    verify_amiga_dos: bool
    dos_disk_detected: bool | None
    repair_budget: RepairBudget | None
    show_progress: Callable[[str, int, int], None]
    clear_progress: Callable[[], None]


@dataclass(frozen=True)
class _MergeAmbiguityScanResult:
    ambiguity_variants_by_track: dict[int, tuple[ChecksumTrackVariant, ...]]
    checksum_alternatives_summary: str | None


@dataclass(frozen=True)
class _AmbiguityTrackScanResult:
    group_key: int
    visible_variants: tuple[ChecksumTrackVariant, ...]


def _ambiguity_parallel_worker_count(total_items: int) -> int:
    return phase2_worker_count(total_items, cpu_count=os.cpu_count() or 1, label="checksum alternatives")


def _run_ambiguity_process_pool(
    worker_fn: Callable[..., object],
    job_specs: tuple[tuple[object, ...], ...],
    *,
    worker_count: int,
    on_job_done: Callable[[int, int], object] | None = None,
) -> tuple[object, ...]:
    if worker_count <= 1 or len(job_specs) < 2:
        results: list[object] = []
        for completed, job_spec in enumerate(job_specs, start=1):
            results.append(worker_fn(*job_spec))
            if on_job_done is not None:
                on_job_done(completed, len(job_specs))
        return tuple(results)

    results_by_index: dict[int, object] = {}
    spawn_context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=worker_count, mp_context=spawn_context) as pool:
        future_to_index = {pool.submit(worker_fn, *job_spec): index for index, job_spec in enumerate(job_specs)}
        for completed, future in enumerate(as_completed(future_to_index), start=1):
            results_by_index[future_to_index[future]] = future.result()
            if on_job_done is not None:
                on_job_done(completed, len(job_specs))
    return tuple(results_by_index[index] for index in range(len(job_specs)))


def _scan_track_ambiguity_variants_worker(
    checksum_mode: str,
    group_key: int,
    raw_track: bytes,
    selected_blocks: dict[int, DecodedBlock],
    candidate_blocks: dict[int, tuple[DecodedBlock, ...]],
    effective_verify_amiga_dos: bool,
    repair_budget: RepairBudget | None,
    include_weaker_variants: bool,
) -> _AmbiguityTrackScanResult:
    set_active_checksum_mode(checksum_mode)
    variants = find_checksum_valid_track_variants(
        raw_track,
        selected_blocks,
        candidate_blocks,
        track_nr=group_key,
        verify_amiga_dos=effective_verify_amiga_dos,
        repair_budget=repair_budget,
        max_variants=None,
        min_alternative_observations=1,
    )
    visible_variants = variants
    if include_weaker_variants:
        relaxed_variants = find_checksum_valid_track_variants(
            raw_track,
            selected_blocks,
            candidate_blocks,
            track_nr=group_key,
            verify_amiga_dos=effective_verify_amiga_dos,
            repair_budget=repair_budget,
            max_variants=None,
            require_score_tie=False,
            skip_score_tie_variants=True,
        )
        strict_raw_tracks = {variant.raw_track for variant in variants}
        weaker_variants = tuple(variant for variant in relaxed_variants if variant.raw_track not in strict_raw_tracks)
        visible_variants = variants + weaker_variants
    return _AmbiguityTrackScanResult(group_key=group_key, visible_variants=visible_variants)


def _count_track_block_payload_conflicts(
    candidate_blocks: dict[int, tuple[DecodedBlock, ...]] | None,
) -> tuple[int, int]:
    if not candidate_blocks:
        return 0, 0

    payload_conflicts = 0
    checksum_valid_payload_conflicts = 0
    for entries in candidate_blocks.values():
        distinct_payloads = {
            bytes(data)
            for block in entries
            for data in (getattr(block, "normalized_data", None),)
            if isinstance(data, (bytes, bytearray))
        }
        if len(distinct_payloads) > 1:
            payload_conflicts += 1

        checksum_valid_payloads = {
            bytes(data)
            for block in entries
            for data in (getattr(block, "normalized_data", None),)
            if isinstance(data, (bytes, bytearray)) and bool(getattr(block, "normalized_checksum_matches", False))
        }
        if len(checksum_valid_payloads) > 1:
            checksum_valid_payload_conflicts += 1

    return payload_conflicts, checksum_valid_payload_conflicts


def _scan_ambiguity_variants(
    request: _MergeAmbiguityScanRequest,
) -> _MergeAmbiguityScanResult:
    ambiguity_variants_by_track: dict[int, tuple[ChecksumTrackVariant, ...]] = {}
    if not request.identify_disk:
        return _MergeAmbiguityScanResult(
            ambiguity_variants_by_track=ambiguity_variants_by_track,
            checksum_alternatives_summary=None,
        )
    if len(request.dumps) != 1:
        return _MergeAmbiguityScanResult(
            ambiguity_variants_by_track=ambiguity_variants_by_track,
            checksum_alternatives_summary="skipped for multi-source .vbss merge",
        )

    effective_verify_amiga_dos = bool(request.verify_amiga_dos and request.dos_disk_detected)
    ambiguity_total = len(request.merged_tracks)
    request.show_progress("Scanning checksum-valid alternatives", 0, ambiguity_total)
    checksum_mode = get_active_checksum_mode()
    completed_tracks = 0
    scan_job_specs: list[tuple[object, ...]] = []

    for merged_track in request.merged_tracks:
        selected_blocks = getattr(merged_track, "selected_blocks", None)
        candidate_blocks = getattr(merged_track, "candidate_blocks", None)
        if selected_blocks is None or candidate_blocks is None:
            completed_tracks += 1
            request.show_progress("Scanning checksum-valid alternatives", completed_tracks, ambiguity_total)
            continue
        (
            track_payload_conflicts,
            track_checksum_valid_payload_conflicts,
        ) = _count_track_block_payload_conflicts(candidate_blocks)
        if track_checksum_valid_payload_conflicts == 0:
            completed_tracks += 1
            request.show_progress("Scanning checksum-valid alternatives", completed_tracks, ambiguity_total)
            continue
        scan_job_specs.append(
            (
                checksum_mode,
                merged_track.group_key,
                merged_track.raw_track,
                selected_blocks,
                candidate_blocks,
                effective_verify_amiga_dos,
                request.repair_budget,
                track_payload_conflicts > 0,
            )
        )

    scan_results = _run_ambiguity_process_pool(
        _scan_track_ambiguity_variants_worker,
        tuple(scan_job_specs),
        worker_count=_ambiguity_parallel_worker_count(len(scan_job_specs)),
        on_job_done=lambda completed, _total: request.show_progress(
            "Scanning checksum-valid alternatives",
            completed_tracks + completed,
            ambiguity_total,
        ),
    )
    for scan_result in scan_results:
        if not isinstance(scan_result, _AmbiguityTrackScanResult):
            continue
        if scan_result.visible_variants:
            ambiguity_variants_by_track[scan_result.group_key] = scan_result.visible_variants
    request.clear_progress()
    return _MergeAmbiguityScanResult(
        ambiguity_variants_by_track=ambiguity_variants_by_track,
        checksum_alternatives_summary=None,
    )
