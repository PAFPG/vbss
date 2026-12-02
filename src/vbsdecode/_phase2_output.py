from __future__ import annotations

import hashlib
import time
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from ._ambiguity_outputs import (
    _ambiguity_sector_map,
    _format_abs_sector_ranges,
    _problem_sector_suffix_tag,
)
from ._decode_types import _DiskDecodeSummary, _DiskPhaseTimings, _FrameDecodeBlocks, _MergeResult
from ._merge_disk_identification import _ADFW_LABEL_OVERRIDE_SIMILARITY_THRESHOLD
from ._output_paths import (
    _append_output_label_tag,
    _extended_adf_tracks_from_disk_state,
    _is_eadf_output_format,
    _output_path_with_label,
    _special_disk_type_tag,
)
from ._phase2_merge import _MergedTrackFinalizeStats
from ._phase2_summary import _MergeSummaryState
from ._summary_formatting import _disk_recovery_score_bp, _format_track_position, _score_basis_points
from ._unconfirmed_sectors import adfw_confirmed_track_nrs, unconfirmed_sectors
from .amigados_verify import split_bad_sectors_by_usage
from .block_decode import set_active_checksum_mode
from .console_colors import _fmt_time_taken, _paint
from .constants import SECTORS_PER_TRACK
from .extended_adf import DEFAULT_TRACK_COUNT, build_extended_adf_bytes
from .floppy_restore import ChecksumTrackVariant


@dataclass(frozen=True)
class _MergeFinalizeOutputRequest:
    summary_state: _MergeSummaryState
    finalized: _MergedTrackFinalizeStats
    ambiguity_variants_by_track: dict[int, tuple[ChecksumTrackVariant, ...]]
    frame_reports_by_group_key: dict[int, tuple[_FrameDecodeBlocks, ...]]
    preloaded_adfw_index: object | None
    preloaded_tosec_index: object | None
    identify_disk: bool
    brief: bool
    verbose: bool
    very_verbose: bool
    adf_data: bytearray
    raw_tracks_by_track_nr: dict[int, bytes]
    merged_tracks: Sequence[object]
    total_selected_sum_checksum: int
    total_selected_crc8_checksum: int
    output_format: str
    start_time: float
    output_path: Path | None
    final_output_path: Path
    allow_output_label_override: bool
    interrupted: bool
    repair: bool
    desperate_repair: bool
    verify_amiga_dos: bool
    defer_hints: bool
    dry_run: bool
    id_threshold: float = _ADFW_LABEL_OVERRIDE_SIMILARITY_THRESHOLD
    adfw_track_oracle_payload: dict[str, object] | None = None
    previous_backup_label: str | None = None


@dataclass(frozen=True)
class _Phase2OutputAmbiguityRequest:
    identify_disk: bool
    brief: bool
    show_resolution_messages: bool
    adf_data: bytearray
    raw_tracks_by_track_nr: dict[int, bytes]
    ambiguity_variants_by_track: dict[int, tuple[ChecksumTrackVariant, ...]]
    adfw_index: object | None


@dataclass(frozen=True)
class _Phase2OutputIdentificationRequest:
    identify_disk: bool
    brief: bool
    verbose: bool
    label: str
    output_label: str
    adfw_index: object | None
    adf_data: bytearray
    present_track_nrs: tuple[int, ...]
    bad_sector_list: tuple[tuple[int, int], ...]
    bad_track_nrs: tuple[int, ...]
    adf_md5: str
    adf_crc32: int
    correct_tracks: int
    bad_tracks: int
    preloaded_tosec_index: object | None
    id_threshold: float = _ADFW_LABEL_OVERRIDE_SIMILARITY_THRESHOLD
    previous_backup_label: str | None = None


@dataclass(frozen=True)
class _Phase2OutputDeps:
    resolve_adfw_ambiguity: Callable[
        [_Phase2OutputAmbiguityRequest],
        tuple[dict[int, tuple[ChecksumTrackVariant, ...]], object | None],
    ]
    identify_merged_disk: Callable[[_Phase2OutputIdentificationRequest], object]
    unique_output_path: Callable[[Path], Path]
    print_disk_summary_hints: Callable[[Sequence[_DiskDecodeSummary]], None]


def _unconfirmed_sector_list(
    request: _MergeFinalizeOutputRequest,
    *,
    bad_sector_list: tuple[tuple[int, int], ...],
    disk_identification: dict[str, object] | None,
    adfw_best_match: object | None,
    adfw_index: object | None,
    ambiguity_variants_by_track: dict[int, tuple[ChecksumTrackVariant, ...]],
) -> tuple[tuple[int, int], ...]:
    if disk_identification is not None and disk_identification.get("selected_source") == "tosec":
        return ()
    # Alternatives left after the ADF-W resolution: another checksum-valid payload exists for these sectors.
    ambiguous_sectors = tuple(
        divmod(abs_sector, SECTORS_PER_TRACK)
        for abs_sectors in _ambiguity_sector_map(ambiguity_variants_by_track).values()
        for abs_sector in abs_sectors
    )
    candidates = unconfirmed_sectors(
        request.merged_tracks,
        bad_sectors=bad_sector_list,
        ambiguous_sectors=ambiguous_sectors,
    )
    if not candidates:
        return ()
    confirmed_tracks = set(
        adfw_confirmed_track_nrs(
            request.adf_data,
            {track_nr for track_nr, _sector_nr in candidates},
            best_match=adfw_best_match,
            index=adfw_index,
        )
    )
    return tuple(item for item in candidates if item[0] not in confirmed_tracks)


def _print_unconfirmed_sectors(unconfirmed_sector_list: tuple[tuple[int, int], ...]) -> None:
    header = (
        f"  Unconfirmed sectors: {_paint(str(len(unconfirmed_sector_list)), 'track')} "
        "(synthetic or known-pattern repair, position-derived sector number, or unresolved checksum-valid alternative; "
        "not confirmed by TOSEC or ADF-W)"
    )
    abs_sectors = [track_nr * SECTORS_PER_TRACK + sector_nr for track_nr, sector_nr in unconfirmed_sector_list]
    if len(abs_sectors) <= 15:
        print(f"{header}: {_paint(_format_abs_sector_ranges(abs_sectors), 'track')}")
        return
    print(f"{header}:")
    by_track: dict[int, list[int]] = {}
    for track_nr, sector_nr in unconfirmed_sector_list:
        by_track.setdefault(track_nr, []).append(track_nr * SECTORS_PER_TRACK + sector_nr)
    for track_nr, track_abs_sectors in sorted(by_track.items()):
        print(
            f"    {_paint(_format_track_position(track_nr), 'track')} "
            f"(track {track_nr:03d}): {_paint(', '.join(str(value) for value in track_abs_sectors), 'track')}"
        )


def _output_quality_suffix_tag(
    request: _MergeFinalizeOutputRequest,
    *,
    compact_suffix: bool,
    bad_unused_sectors: tuple[tuple[int, int], ...] = (),
) -> str:
    suffix_tag = ""
    if request.interrupted:
        suffix_tag = "[interrupted]" if compact_suffix else " [interrupted]"
    if request.finalized.total_bad_sectors + request.summary_state.total_missing_sectors:
        suffix_tag += _problem_sector_suffix_tag(
            all_bad_sectors=request.finalized.all_bad_sectors,
            missing_track_nrs=request.summary_state.missing_track_nrs,
            interrupted=request.interrupted,
            compact_suffix=compact_suffix,
            bad_unused_sectors=bad_unused_sectors,
        )
    return suffix_tag


def _finalize_merge_result(
    request: _MergeFinalizeOutputRequest,
    *,
    deps: _Phase2OutputDeps,
) -> _MergeResult:
    ambiguity_variants_by_track, adfw_index = deps.resolve_adfw_ambiguity(
        _Phase2OutputAmbiguityRequest(
            identify_disk=request.identify_disk,
            brief=request.brief,
            show_resolution_messages=request.verbose,
            adf_data=request.adf_data,
            raw_tracks_by_track_nr=request.raw_tracks_by_track_nr,
            ambiguity_variants_by_track=request.ambiguity_variants_by_track,
            adfw_index=request.preloaded_adfw_index,
        )
    )

    image_label = "Extended ADF" if _is_eadf_output_format(request.output_format) else "ADF"
    extended_adf_tracks = _extended_adf_tracks_from_disk_state(
        request.raw_tracks_by_track_nr,
        request.adf_data,
        request.output_format,
    )
    extended_adf_bytes = (
        build_extended_adf_bytes(extended_adf_tracks, track_count=DEFAULT_TRACK_COUNT)
        if _is_eadf_output_format(request.output_format)
        else b""
    )
    output_bytes = extended_adf_bytes if _is_eadf_output_format(request.output_format) else bytes(request.adf_data)
    output_size = len(extended_adf_bytes) if _is_eadf_output_format(request.output_format) else len(request.adf_data)
    adf_crc32 = zlib.crc32(output_bytes) & 0xFFFFFFFF
    adf_md5 = hashlib.md5(output_bytes).hexdigest()
    print(f"  {image_label} fingerprint: CRC32 {_paint(f'{adf_crc32:08x}', 'ok')}, MD5 {_paint(adf_md5, 'ok')}")
    bad_sector_list = tuple(request.finalized.all_bad_sectors)
    mfm_bad_sector_list = tuple(request.finalized.mfm_bad_sectors)
    dos_bad_sector_list = tuple(request.finalized.dos_bad_sectors)
    missing_sector_list = tuple(
        (track, sector) for track in request.summary_state.missing_track_nrs for sector in range(SECTORS_PER_TRACK)
    )
    problem_sector_list = tuple(sorted(set(bad_sector_list) | set(missing_sector_list)))
    _, bad_unused_sector_list = split_bad_sectors_by_usage(request.adf_data, problem_sector_list)
    missing_unused_sectors = len(set(bad_unused_sector_list) & set(missing_sector_list))
    sector_status_lines = []
    for category, sectors in (
        ("Bad", set(bad_sector_list)),
        ("Bad MFM", set(mfm_bad_sector_list)),
        ("Bad DOS", set(dos_bad_sector_list)),
        ("Bad unused", set(bad_sector_list) & set(bad_unused_sector_list)),
        ("Bad unused MFM", set(mfm_bad_sector_list) & set(bad_unused_sector_list)),
        ("Bad unused DOS", set(dos_bad_sector_list) & set(bad_unused_sector_list)),
        ("Missing", set(missing_sector_list)),
        ("Missing unused", set(missing_sector_list) & set(bad_unused_sector_list)),
    ):
        ranges = (
            _format_abs_sector_ranges([track * SECTORS_PER_TRACK + sector for track, sector in sectors])
            if sectors
            else "none"
        )
        sector_status_lines.append(f"{category}: {ranges}")
    sector_status_tooltip = "\n".join(sector_status_lines)
    if bad_unused_sector_list:
        unused_ranges = _format_abs_sector_ranges(
            [track * SECTORS_PER_TRACK + sector for track, sector in bad_unused_sector_list]
        )
        print(f"  Unused bad/missing sectors: {len(bad_unused_sector_list)}: {unused_ranges}")
        if len(bad_unused_sector_list) == len(problem_sector_list) and not request.interrupted:
            print("  Recovery status: OK (all bad sectors are unused according to BAM)")
    bad_track_nrs = tuple(sorted({track_nr for track_nr, _sector_nr in bad_sector_list}))

    identification_result = deps.identify_merged_disk(
        _Phase2OutputIdentificationRequest(
            identify_disk=request.identify_disk,
            brief=request.brief,
            verbose=request.verbose,
            label=request.summary_state.label,
            output_label=request.summary_state.output_label,
            adfw_index=adfw_index,
            adf_data=request.adf_data,
            present_track_nrs=tuple(sorted(track_nr for track_nr in request.raw_tracks_by_track_nr if track_nr >= 0)),
            bad_sector_list=bad_sector_list,
            bad_track_nrs=bad_track_nrs,
            adf_md5=adf_md5,
            adf_crc32=adf_crc32,
            correct_tracks=request.finalized.correct_tracks,
            bad_tracks=request.finalized.bad_tracks,
            preloaded_tosec_index=request.preloaded_tosec_index,
            id_threshold=request.id_threshold,
            previous_backup_label=request.previous_backup_label,
        )
    )

    label = identification_result.label
    output_label = identification_result.output_label
    disk_identification = identification_result.disk_identification
    if disk_identification is not None and request.adfw_track_oracle_payload is not None:
        disk_identification = {**disk_identification, "adfw_track_oracle": request.adfw_track_oracle_payload}
    output_label = _append_output_label_tag(output_label, _special_disk_type_tag(request.adf_data))
    unconfirmed_sector_list = _unconfirmed_sector_list(
        request,
        bad_sector_list=bad_sector_list,
        disk_identification=disk_identification,
        adfw_best_match=getattr(identification_result, "adfw_best_match", None),
        adfw_index=getattr(identification_result, "adfw_index", None) or adfw_index,
        ambiguity_variants_by_track=ambiguity_variants_by_track,
    )
    if unconfirmed_sector_list:
        _print_unconfirmed_sectors(unconfirmed_sector_list)
    if not request.brief and label != request.summary_state.label:
        print(f"  Resolved backup label: {_paint(label, 'ok')}")
    print(f"  Backup Processing Time: {_fmt_time_taken(time.perf_counter() - request.start_time)}")
    print("  ---")

    candidate_output_path = request.final_output_path
    if request.allow_output_label_override or request.output_path is None:
        candidate_output_path = _output_path_with_label(candidate_output_path, output_label)
    suffix_tag = _output_quality_suffix_tag(
        request,
        compact_suffix=candidate_output_path.stem.rstrip().endswith(("]", ")")),
        bad_unused_sectors=bad_unused_sector_list,
    )
    if suffix_tag:
        candidate_output_path = candidate_output_path.with_stem(candidate_output_path.stem + suffix_tag)
    candidate_output_path = deps.unique_output_path(candidate_output_path)

    repair_budget_hit = any(
        track.repair_report is not None and bool(track.repair_report.skipped_slots) for track in request.merged_tracks
    )
    result_kwargs = dict(
        output_path=candidate_output_path,
        label=label,
        correct_tracks=request.finalized.correct_tracks,
        bad_tracks=request.finalized.bad_tracks,
        correct_sectors=request.finalized.total_good_sectors,
        bad_sectors=request.finalized.total_bad_sectors,
        missing_sectors=request.summary_state.total_missing_sectors,
        adf_crc32=adf_crc32,
        adf_md5=adf_md5,
        disk_identification=disk_identification,
        bad_sector_list=bad_sector_list,
        mfm_bad_sector_list=mfm_bad_sector_list,
        dos_bad_sector_list=dos_bad_sector_list,
        unconfirmed_sector_list=unconfirmed_sector_list,
        missing_sector_list=missing_sector_list,
        selected_blocks_by_track={
            track.track_nr: track.selected_blocks
            for track in request.merged_tracks
            if getattr(track, "selected_blocks", None) is not None
        },
        bad_unused_sector_list=bad_unused_sector_list,
        missing_unused_sectors=missing_unused_sectors,
        sector_status_tooltip=sector_status_tooltip,
        repair_disabled=not request.repair,
        desperate_repair_used=request.desperate_repair,
        repair_budget_hit=repair_budget_hit,
        verify_amiga_dos_used=request.verify_amiga_dos,
        quality_score_bp=_disk_recovery_score_bp(
            request.finalized.total_good_sectors,
            request.summary_state.total_expected_sectors,
            disk_identification,
            bad_sector_list=bad_sector_list,
            sectors_per_track=SECTORS_PER_TRACK,
        ),
        recovery_score_bp=_score_basis_points(
            request.finalized.total_good_sectors,
            request.summary_state.total_expected_sectors,
        ),
        total_vbs_blocks_detected=request.finalized.total_vbs_present,
        total_vbs_blocks_missed=request.finalized.total_vbs_missing,
        sum_checksum_matches=request.total_selected_sum_checksum,
        crc8_checksum_matches=request.total_selected_crc8_checksum,
        detected_vbs_version=request.summary_state.detected_vbs_version,
        rc=0,
    )

    if ambiguity_variants_by_track and request.verbose:
        ambiguity_sector_map = _ambiguity_sector_map(ambiguity_variants_by_track)
        print(
            "  Unresolved checksum-valid alternatives: "
            f"{_paint(str(len(ambiguity_sector_map)), 'track')} tracks, "
            f"{_paint(str(sum(len(sectors) for sectors in ambiguity_sector_map.values())), 'track')} sectors"
        )
        for track_nr, abs_sectors in ambiguity_sector_map.items():
            print(
                f"    {_paint(_format_track_position(track_nr), 'track')} "
                f"(track {track_nr:03d}): variants={_paint(str(len(ambiguity_variants_by_track[track_nr])), 'track')} "
                f"sectors={_paint(', '.join(str(value) for value in abs_sectors), 'track')}"
            )

    if request.dry_run:
        print(
            f"  Dry run: would save {image_label} to "
            f"{_paint(str(candidate_output_path), 'track')} ({output_size} bytes)"
        )
        set_active_checksum_mode("auto")
        return _MergeResult(**result_kwargs)

    candidate_output_path.parent.mkdir(parents=True, exist_ok=True)
    candidate_output_path.write_bytes(
        extended_adf_bytes if _is_eadf_output_format(request.output_format) else output_bytes
    )
    if request.brief:
        print(f"  {_paint(str(candidate_output_path), 'track')} ({output_size} bytes)")
    else:
        print(f"  Saved {image_label} to {_paint(str(candidate_output_path), 'track')} ({output_size} bytes)")

    if not request.defer_hints and (request.verbose or request.very_verbose):
        deps.print_disk_summary_hints(
            (
                _DiskDecodeSummary(
                    output_path=candidate_output_path,
                    label=label,
                    first_data_frame=0,
                    last_frame=0,
                    correct_tracks=request.finalized.correct_tracks,
                    bad_tracks=request.finalized.bad_tracks,
                    correct_sectors=request.finalized.total_good_sectors,
                    bad_sectors=request.finalized.total_bad_sectors,
                    total_time=0.0,
                    phase_timings=_DiskPhaseTimings(),
                    disk_identification=disk_identification,
                    repair_disabled=not request.repair,
                    desperate_repair_used=request.desperate_repair,
                    repair_budget_hit=repair_budget_hit,
                    verify_amiga_dos_used=request.verify_amiga_dos,
                ),
            )
        )
    set_active_checksum_mode("auto")
    return _MergeResult(**result_kwargs)
