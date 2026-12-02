from __future__ import annotations

import multiprocessing
import os
from collections import Counter
from collections.abc import Callable, Hashable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from functools import lru_cache

from . import constants as _constants
from ._observation_groups import classify_frame_blocks, observation_groups_from_frame_reports
from ._phase2_resources import phase2_worker_count
from ._vbs_dump_codec import (
    VbsDiskDump,
    VbsTrackDump,
)
from .block_decode import (
    BLOCK_NUMBER_REMAP_REPAIR,
    DecodedBlock,
    get_active_checksum_mode,
    repair_block_header,
    set_active_checksum_mode,
)
from .constants import BLOCKS_PER_TRACK, SECTOR_SIZE, SECTORS_PER_TRACK
from .floppy_restore import (
    REPAIR_BLOCK_KNOWN,
    REPAIR_BLOCK_NUMBER,
    BlockSelectionMode,
    DecodedSector,
    RepairBudget,
    SelectionRepairReport,
    _dos_crc_bad_slots_from_reports,
    _logical_bad_slot_indices,
    assemble_track_from_blocks,
    collect_track_block_candidates,
    decode_sector_payload,
    decode_track_sectors,
    dos_crc_repair_track,
    inject_sector_sync_words,
    mfm_data_checksum,
    normalize_repair_block_options,
    select_best_track_blocks,
)
from .known_sector_repair import match_known_sector_payload


@dataclass(frozen=True)
class RepairedBlockEntry:
    source_track_index: int
    track_nr: int | None
    frame_number: int | None
    slot_index: int | None
    block_number: int
    repair_actions: tuple[str, ...]
    selected: bool


@dataclass(frozen=True)
class MergedVbsTrack:
    group_key: int
    track_nr: int
    raw_track: bytes
    present_block_count: int
    missing_block_count: int
    selected_bad_checksum: int
    selected_sum_checksum: int
    selected_crc8_checksum: int
    candidate_count: int
    sectors: tuple[DecodedSector, ...]
    repair_report: SelectionRepairReport | None = None
    candidate_blocks: dict[int, tuple[DecodedBlock, ...]] | None = None
    selected_blocks: dict[int, DecodedBlock] | None = None
    known_sector_repair_enabled: bool = False
    known_sector_quality: tuple[int, int, int] = (0, 0, 0)
    known_repaired_sector_nrs: tuple[int, ...] = ()


def _assemble_track_from_blocks_for_mode(
    blocks: tuple[DecodedBlock, ...],
    *,
    block_selection: BlockSelectionMode,
    extra_candidate_blocks: tuple[DecodedBlock, ...] = (),
    repair: bool = True,
    desperate_repair: bool = False,
    repair_blocks: tuple[str, ...] | None = None,
    quiet_repair: bool = False,
    repair_budget: RepairBudget | None = None,
    observation_groups: tuple[Hashable | None, ...] | None = None,
):
    kwargs = {
        "repair": repair,
        "desperate_repair": desperate_repair,
        "quiet_repair": quiet_repair,
    }
    if repair_blocks is not None:
        kwargs["repair_blocks"] = repair_blocks
    if repair_budget is not None:
        kwargs["repair_budget"] = repair_budget
    if extra_candidate_blocks:
        kwargs["extra_candidate_blocks"] = extra_candidate_blocks
    if block_selection != "vbss":
        kwargs["block_selection"] = block_selection
    if observation_groups is not None:
        kwargs["observation_groups"] = observation_groups
    return assemble_track_from_blocks(blocks, **kwargs)


def _collect_track_block_candidates_for_mode(
    blocks: tuple[DecodedBlock, ...],
    *,
    block_selection: BlockSelectionMode,
    observation_groups: tuple[Hashable | None, ...] | None = None,
) -> dict[int, tuple[DecodedBlock, ...]]:
    kwargs = {} if observation_groups is None else {"observation_groups": observation_groups}
    if block_selection == "vbss":
        return collect_track_block_candidates(blocks, **kwargs)
    return collect_track_block_candidates(blocks, block_selection=block_selection, **kwargs)


def _select_best_track_blocks_for_mode(
    blocks: tuple[DecodedBlock, ...],
    *,
    block_selection: BlockSelectionMode,
    observation_groups: tuple[Hashable | None, ...] | None = None,
) -> tuple[DecodedBlock, ...]:
    kwargs = {} if observation_groups is None else {"observation_groups": observation_groups}
    if block_selection == "vbss":
        return select_best_track_blocks(blocks, **kwargs)
    return select_best_track_blocks(blocks, block_selection=block_selection, **kwargs)


def bad_sector_list_from_dump(dump: VbsDiskDump) -> tuple[tuple[int, int], ...]:
    bad_sectors: set[tuple[int, int]] = set()
    for track in dump.tracks:
        if not track.blocks:
            continue
        try:
            assembled = _assemble_track_from_blocks_for_mode(
                track.blocks,
                block_selection=track.block_selection,
                repair=True,
                desperate_repair=False,
                quiet_repair=True,
                observation_groups=observation_groups_from_frame_reports(
                    track.frame_reports,
                    blocks=track.blocks,
                    track_nr=track.track_nr,
                ),
            )
        except Exception:
            continue
        for sector in decode_track_sectors(assembled.raw_track):
            if sector.checksum_ok:
                continue
            if not (0 <= sector.track_nr < 160 and 0 <= sector.sector_nr < SECTORS_PER_TRACK):
                continue
            bad_sectors.add((sector.track_nr, sector.sector_nr))
    return tuple(sorted(bad_sectors))


def repaired_block_entries_from_dump(dump: VbsDiskDump) -> tuple[RepairedBlockEntry, ...]:
    entries = {entry for track in dump.tracks for entry in repaired_block_entries_from_track(track)}
    return tuple(
        sorted(
            entries,
            key=lambda entry: (
                entry.track_nr is None,
                entry.track_nr if entry.track_nr is not None else -1,
                entry.frame_number is None,
                entry.frame_number if entry.frame_number is not None else -1,
                entry.slot_index is None,
                entry.slot_index if entry.slot_index is not None else -1,
                entry.block_number,
                entry.repair_actions,
            ),
        )
    )


def repair_merged_tracks_dos_crc(
    merged_tracks: tuple[MergedVbsTrack, ...],
    *,
    repair_budget: RepairBudget | None = None,
    on_track_done: Callable[[int, int], object] | None = None,
    quiet_repair: bool = False,
) -> tuple[MergedVbsTrack, ...]:
    total_tracks = len(merged_tracks)
    worker_count = _phase2_parallel_worker_count(total_tracks, show_progress=on_track_done is not None)
    checksum_mode = get_active_checksum_mode()

    if worker_count == 1:
        repaired_tracks: list[MergedVbsTrack] = []
        for completed, track in enumerate(merged_tracks, start=1):
            repaired_tracks.append(
                _repair_merged_track_dos_crc(
                    track,
                    repair_budget=repair_budget,
                    quiet_repair=quiet_repair,
                )
            )
            if on_track_done is not None:
                on_track_done(completed, total_tracks)
        return tuple(repaired_tracks)

    job_specs = tuple((checksum_mode, track, repair_budget, quiet_repair) for track in merged_tracks)
    repaired_tracks = _run_phase2_process_pool(
        _repair_merged_track_dos_crc_worker,
        job_specs,
        worker_count=worker_count,
        on_job_done=on_track_done,
    )
    return tuple(repaired_tracks)


def merge_vbs_dumps(
    dumps: tuple[VbsDiskDump, ...],
    *,
    repair: bool = True,
    desperate_repair: bool = False,
    repair_blocks: tuple[str, ...] | None = None,
    block_selection: BlockSelectionMode = "vbss",
    verify_amiga_dos: bool = False,
    repair_budget: RepairBudget | None = None,
    on_track_done: Callable[[int, int], object] | None = None,
) -> tuple[MergedVbsTrack, ...]:
    if len(dumps) > 1:
        return _merge_multi_file_vbs_dumps(
            dumps,
            repair=repair,
            desperate_repair=desperate_repair,
            repair_blocks=repair_blocks,
            block_selection=block_selection,
            verify_amiga_dos=verify_amiga_dos,
            repair_budget=repair_budget,
            on_track_done=on_track_done,
        )
    return _merge_single_file_vbs_dumps(
        dumps,
        repair=repair,
        desperate_repair=desperate_repair,
        repair_blocks=repair_blocks,
        block_selection=block_selection,
        verify_amiga_dos=verify_amiga_dos,
        repair_budget=repair_budget,
        on_track_done=on_track_done,
    )


@dataclass(frozen=True)
class _SelectedBlockSummary:
    selected: tuple[DecodedBlock, ...]
    candidate_blocks: dict[int, tuple[DecodedBlock, ...]]
    selected_map: dict[int, DecodedBlock]


def _phase2_parallel_worker_count(total_items: int, *, show_progress: bool) -> int:
    return phase2_worker_count(
        total_items, cpu_count=os.cpu_count() or 1, label="track assembly/repair", enabled=show_progress
    )


def _run_phase2_process_pool(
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


def _resolve_merged_track_nr(sectors: tuple[DecodedSector, ...], group_key: int) -> int:
    valid_track_nrs = {sector.track_nr for sector in sectors if 0 <= sector.track_nr < 160}
    if len(valid_track_nrs) == 1:
        return next(iter(valid_track_nrs))
    if len(valid_track_nrs) > 1:
        good_nrs = [sector.track_nr for sector in sectors if sector.checksum_ok and 0 <= sector.track_nr < 160]
        vote_pool = good_nrs if good_nrs else [sector.track_nr for sector in sectors if 0 <= sector.track_nr < 160]
        return Counter(vote_pool).most_common(1)[0][0]
    if 0 <= group_key < 160:
        return group_key
    return 0


def _analyze_known_sector_payloads(
    sectors: tuple[DecodedSector, ...],
    *,
    enabled: bool,
) -> tuple[tuple[DecodedSector, ...], tuple[int, ...], tuple[int, int, int]]:
    if not enabled:
        return sectors, (), (0, 0, 0)

    repaired_sectors: list[DecodedSector] = []
    repaired_sector_nrs: list[int] = []
    exact_matches = 0
    matches = 0
    changed_byte_count = 0
    for sector in sectors:
        if not (0 <= sector.sector_nr < SECTORS_PER_TRACK):
            repaired_sectors.append(sector)
            continue
        match = match_known_sector_payload(sector.payload)
        if match is None:
            repaired_sectors.append(sector)
            continue
        checksum_matches = (
            sector.stored_data_checksum is not None and mfm_data_checksum(match.payload) == sector.stored_data_checksum
        )
        if sector.checksum_ok and checksum_matches:
            exact_matches += match.changed_byte_count == 0
            matches += 1
            changed_byte_count += match.changed_byte_count
        if not checksum_matches or match.changed_byte_count == 0:
            repaired_sectors.append(sector)
            continue
        if sector.checksum_ok and match.pattern == "constant":
            repaired_sectors.append(sector)
            continue
        repaired_sectors.append(replace(sector, payload=match.payload, checksum_ok=True))
        repaired_sector_nrs.append(sector.sector_nr)
    return (
        tuple(repaired_sectors),
        tuple(repaired_sector_nrs),
        (-exact_matches, -matches, changed_byte_count),
    )


def _repair_known_sector_payloads(
    sectors: tuple[DecodedSector, ...],
    *,
    enabled: bool,
) -> tuple[tuple[DecodedSector, ...], tuple[int, ...]]:
    repaired_sectors, repaired_sector_nrs, _ = _analyze_known_sector_payloads(sectors, enabled=enabled)
    return repaired_sectors, repaired_sector_nrs


def _track_group_key(track: VbsTrackDump) -> int:
    return track.track_nr if track.track_nr is not None else track.source_track_index


def _summarize_selected_blocks(
    blocks: tuple[DecodedBlock, ...],
    assembled,
    *,
    block_selection: BlockSelectionMode,
    observation_groups: tuple[Hashable | None, ...] | None = None,
) -> _SelectedBlockSummary:
    assembled_candidate_blocks = getattr(assembled, "candidate_blocks", None)
    candidate_blocks = (
        assembled_candidate_blocks
        if assembled_candidate_blocks is not None
        else _collect_track_block_candidates_for_mode(
            blocks,
            block_selection=block_selection,
            observation_groups=observation_groups,
        )
    )
    assembled_selected_blocks = getattr(assembled, "selected_blocks", None)
    selected_map = (
        assembled_selected_blocks
        if assembled_selected_blocks is not None
        else {
            block.normalized_block_number: block
            for block in _select_best_track_blocks_for_mode(
                blocks,
                block_selection=block_selection,
                observation_groups=observation_groups,
            )
        }
    )
    return _SelectedBlockSummary(
        selected=tuple(selected_map[index] for index in sorted(selected_map)),
        candidate_blocks=candidate_blocks,
        selected_map=selected_map,
    )


def _merge_multi_file_vbs_dumps(
    dumps: tuple[VbsDiskDump, ...],
    *,
    repair: bool,
    desperate_repair: bool,
    repair_blocks: tuple[str, ...] | None,
    block_selection: BlockSelectionMode,
    verify_amiga_dos: bool,
    repair_budget: RepairBudget | None,
    on_track_done: Callable[[int, int], object] | None,
) -> tuple[MergedVbsTrack, ...]:
    grouped_tracks: dict[int, list[tuple[int, VbsTrackDump]]] = {}
    for dump_index, dump in enumerate(dumps):
        for track in dump.tracks:
            grouped_tracks.setdefault(_track_group_key(track), []).append((dump_index, track))

    sorted_groups = [
        (group_key, tuple(grouped_tracks[group_key]))
        for group_key in sorted(grouped_tracks)
        if grouped_tracks[group_key]
    ]
    total_groups = len(sorted_groups)
    completed = 0
    merged_tracks: list[MergedVbsTrack] = []
    quiet_repair = on_track_done is not None

    for group_key, track_group in sorted_groups:
        grouped_blocks: list[DecodedBlock] = []
        grouped_observation_groups: list[Hashable | None] = []
        grouped_extra_candidate_blocks: list[DecodedBlock] = []
        for dump_index, track_dump in track_group:
            track_blocks, track_groups = _candidate_blocks_with_observation_groups(
                track_dump,
                repeat_track_vote_repair=repair,
                repeat_track_vote_desperate_repair=desperate_repair,
                repair_blocks=repair_blocks,
                source_key=dump_index,
            )
            grouped_blocks.extend(track_blocks)
            grouped_observation_groups.extend(track_groups)
            grouped_extra_candidate_blocks.extend(track_dump.extra_candidate_blocks)

        if not grouped_blocks:
            continue

        merged_tracks.append(
            _build_merged_track_candidate(
                group_key=group_key,
                blocks=tuple(grouped_blocks),
                extra_candidate_blocks=tuple(grouped_extra_candidate_blocks),
                block_selection=block_selection,
                verify_amiga_dos=verify_amiga_dos,
                repair=repair,
                desperate_repair=desperate_repair,
                repair_blocks=repair_blocks,
                quiet_repair=quiet_repair,
                repair_budget=repair_budget,
                candidate_count=len(grouped_blocks),
                observation_groups=tuple(grouped_observation_groups),
            )
        )
        completed += 1
        if on_track_done is not None:
            on_track_done(completed, total_groups)

    return tuple(merged_tracks)


def _build_merged_track_candidate(  # noqa: PLR0913
    *,
    group_key: int,
    blocks: tuple[DecodedBlock, ...],
    extra_candidate_blocks: tuple[DecodedBlock, ...],
    block_selection: BlockSelectionMode,
    verify_amiga_dos: bool,
    repair: bool,
    desperate_repair: bool,
    repair_blocks: tuple[str, ...] | None,
    quiet_repair: bool,
    repair_budget: RepairBudget | None,
    candidate_count: int,
    observation_groups: tuple[Hashable | None, ...] | None = None,
) -> MergedVbsTrack:
    assemble_kwargs = {
        "block_selection": block_selection,
        "extra_candidate_blocks": extra_candidate_blocks,
        "repair": repair,
        "desperate_repair": desperate_repair,
        "quiet_repair": quiet_repair,
        "repair_budget": repair_budget,
    }
    if repair_blocks is not None:
        assemble_kwargs["repair_blocks"] = repair_blocks
    if observation_groups is not None:
        assemble_kwargs["observation_groups"] = observation_groups
    assembled = _assemble_track_from_blocks_for_mode(
        blocks,
        **assemble_kwargs,
    )
    known_sector_repair_enabled = repair and REPAIR_BLOCK_KNOWN in normalize_repair_block_options(repair_blocks)
    raw_track = assembled.raw_track
    repair_report = assembled.repair_report
    sectors = decode_track_sectors(raw_track, position_numbers=True)
    selected_summary = _summarize_selected_blocks(
        blocks,
        assembled,
        block_selection=block_selection,
        observation_groups=observation_groups,
    )
    track_nr = _resolve_merged_track_nr(sectors, group_key)
    if repair and verify_amiga_dos and getattr(assembled, "selected_blocks", None):
        dos_kwargs = {}
        if repair_budget is not None:
            dos_kwargs["repair_budget"] = repair_budget
        raw_track, dos_repair_report, selected_blocks = dos_crc_repair_track(
            raw_track,
            selected_summary.selected_map,
            selected_summary.candidate_blocks,
            track_nr,
            quiet_repair=quiet_repair,
            return_selected_blocks=True,
            **dos_kwargs,
        )
        repair_report = _merge_repair_reports(repair_report, dos_repair_report)
        sectors = decode_track_sectors(raw_track, position_numbers=True)
    else:
        selected_blocks = getattr(assembled, "selected_blocks", None)
    sectors, known_repaired_sector_nrs, known_sector_quality = _analyze_known_sector_payloads(
        sectors,
        enabled=known_sector_repair_enabled,
    )
    return MergedVbsTrack(
        group_key=group_key,
        track_nr=track_nr,
        raw_track=raw_track,
        present_block_count=len(assembled.present_blocks),
        missing_block_count=len(assembled.missing_blocks),
        selected_bad_checksum=sum(1 for block in selected_summary.selected if not block.normalized_checksum_matches),
        selected_sum_checksum=sum(
            1 for block in selected_summary.selected if block.checksum_match_kind(normalized=True) == "sum"
        ),
        selected_crc8_checksum=sum(
            1 for block in selected_summary.selected if block.checksum_match_kind(normalized=True) == "crc8"
        ),
        candidate_count=candidate_count,
        sectors=sectors,
        repair_report=repair_report,
        candidate_blocks=selected_summary.candidate_blocks,
        selected_blocks=selected_blocks,
        known_sector_repair_enabled=known_sector_repair_enabled,
        known_sector_quality=known_sector_quality,
        known_repaired_sector_nrs=known_repaired_sector_nrs,
    )


def _known_sector_quality_key(sectors: tuple[DecodedSector, ...]) -> tuple[int, int, int]:
    exact_matches = 0
    matches = 0
    changed_byte_count = 0
    for sector in sectors:
        if not sector.checksum_ok or sector.stored_data_checksum is None:
            continue
        match = match_known_sector_payload(sector.payload)
        if match is None or mfm_data_checksum(match.payload) != sector.stored_data_checksum:
            continue
        exact_matches += match.changed_byte_count == 0
        matches += 1
        changed_byte_count += match.changed_byte_count
    return (-exact_matches, -matches, changed_byte_count)


def _merged_track_quality_key(track: MergedVbsTrack, *, verify_amiga_dos: bool) -> tuple[int, ...]:
    mfm_bad = sum(1 for sector in track.sectors if not sector.checksum_ok)
    dos_bad = len(_dos_crc_bad_slots_from_reports(track.sectors, track.track_nr)) if verify_amiga_dos else 0
    logical_bad = len(_logical_bad_slot_indices(track.sectors))
    known_quality = track.known_sector_quality if track.known_sector_repair_enabled else ()
    return (
        mfm_bad,
        dos_bad,
        logical_bad,
        track.missing_block_count,
        track.selected_bad_checksum,
        -track.present_block_count,
        *known_quality,
        -track.candidate_count,
    )


def _merge_single_file_vbs_dumps(
    dumps: tuple[VbsDiskDump, ...],
    *,
    repair: bool,
    desperate_repair: bool,
    repair_blocks: tuple[str, ...] | None,
    block_selection: BlockSelectionMode,
    verify_amiga_dos: bool,
    repair_budget: RepairBudget | None,
    on_track_done: Callable[[int, int], object] | None,
) -> tuple[MergedVbsTrack, ...]:
    grouped_tracks: dict[int, list[VbsTrackDump]] = {}
    for dump in dumps:
        for track in dump.tracks:
            grouped_tracks.setdefault(_track_group_key(track), []).append(track)

    sorted_groups = [
        (group_key, tuple(grouped_tracks[group_key]))
        for group_key in sorted(grouped_tracks)
        if grouped_tracks[group_key]
    ]
    total_groups = len(sorted_groups)
    quiet_repair = on_track_done is not None
    worker_count = _phase2_parallel_worker_count(total_groups, show_progress=quiet_repair)
    checksum_mode = get_active_checksum_mode()

    if worker_count == 1:
        completed = 0
        merged_tracks: list[MergedVbsTrack] = []
        for group_key, track_group in sorted_groups:
            merged_track = _merge_single_file_track_group(
                group_key=group_key,
                track_group=track_group,
                repair=repair,
                desperate_repair=desperate_repair,
                repair_blocks=repair_blocks,
                block_selection=block_selection,
                verify_amiga_dos=verify_amiga_dos,
                repair_budget=repair_budget,
                quiet_repair=quiet_repair,
            )
            if merged_track is None:
                continue
            merged_tracks.append(merged_track)
            completed += 1
            if on_track_done is not None:
                on_track_done(completed, total_groups)
        return tuple(merged_tracks)

    job_specs = tuple(
        (
            checksum_mode,
            group_key,
            track_group,
            repair,
            desperate_repair,
            repair_blocks,
            block_selection,
            verify_amiga_dos,
            repair_budget,
            True,
        )
        for group_key, track_group in sorted_groups
    )
    merged_tracks = _run_phase2_process_pool(
        _merge_single_file_track_group_worker,
        job_specs,
        worker_count=worker_count,
        on_job_done=on_track_done,
    )

    return tuple(track for track in merged_tracks if track is not None)


def _merge_single_file_track_group(  # noqa: PLR0913
    *,
    group_key: int,
    track_group: tuple[VbsTrackDump, ...],
    repair: bool,
    desperate_repair: bool,
    repair_blocks: tuple[str, ...] | None,
    block_selection: BlockSelectionMode,
    verify_amiga_dos: bool,
    repair_budget: RepairBudget | None,
    quiet_repair: bool,
) -> MergedVbsTrack | None:
    best_track: MergedVbsTrack | None = None
    best_key: tuple[int, ...] | None = None
    individual_candidates: list[tuple[VbsTrackDump, MergedVbsTrack, tuple[int, ...]]] = []
    for track_dump in sorted(track_group, key=lambda item: (item.source_track_index, item.start_frame)):
        merged_track = _merge_single_file_source_track_group(
            group_key=group_key,
            track_group=(track_dump,),
            repair=repair,
            desperate_repair=desperate_repair,
            repair_blocks=repair_blocks,
            block_selection=block_selection,
            verify_amiga_dos=verify_amiga_dos,
            repair_budget=repair_budget,
            quiet_repair=quiet_repair,
        )
        if merged_track is None:
            continue
        subgroup_quality_key = _merged_track_quality_key(merged_track, verify_amiga_dos=verify_amiga_dos)
        known_quality = merged_track.known_sector_quality if merged_track.known_sector_repair_enabled else ()
        merged_track_key = (
            subgroup_quality_key[:5]
            + known_quality
            + (
                len(track_dump.extra_candidate_blocks),
                -merged_track.candidate_count,
                track_dump.start_frame,
                track_dump.source_track_index,
            )
        )
        individual_candidates.append((track_dump, merged_track, merged_track_key))
        if best_track is None or merged_track_key < best_key:
            best_track = merged_track
            best_key = merged_track_key

    if (
        len(individual_candidates) > 1
        and len({track_dump.source_track_index for track_dump, _, _ in individual_candidates}) == 1
    ):
        ordered_track_group = tuple(
            track_dump for track_dump, _, _ in sorted(individual_candidates, key=lambda item: item[2])
        )
        combined_track = _merge_single_file_source_track_group(
            group_key=group_key,
            track_group=ordered_track_group,
            repair=repair,
            desperate_repair=desperate_repair,
            repair_blocks=repair_blocks,
            block_selection=block_selection,
            verify_amiga_dos=verify_amiga_dos,
            repair_budget=repair_budget,
            quiet_repair=quiet_repair,
        )
        combined_quality_key = _merged_track_quality_key(combined_track, verify_amiga_dos=verify_amiga_dos)
        combined_known_quality = (
            combined_track.known_sector_quality if combined_track.known_sector_repair_enabled else ()
        )
        combined_key = (
            combined_quality_key[:5]
            + combined_known_quality
            + (
                sum(len(track_dump.extra_candidate_blocks) for track_dump in ordered_track_group),
                -combined_track.candidate_count,
                ordered_track_group[0].start_frame,
                ordered_track_group[0].source_track_index,
            )
        )
        if best_track is None or combined_key < best_key:
            best_track = combined_track

    return best_track


def _merge_single_file_source_track_group(  # noqa: PLR0913
    *,
    group_key: int,
    track_group: tuple[VbsTrackDump, ...],
    repair: bool,
    desperate_repair: bool,
    repair_blocks: tuple[str, ...] | None,
    block_selection: BlockSelectionMode,
    verify_amiga_dos: bool,
    repair_budget: RepairBudget | None,
    quiet_repair: bool,
) -> MergedVbsTrack | None:
    grouped_blocks: list[DecodedBlock] = []
    grouped_observation_groups: list[Hashable | None] = []
    grouped_extra_candidate_blocks: list[DecodedBlock] = []
    for track_dump in track_group:
        track_blocks, track_groups = _candidate_blocks_with_observation_groups(
            track_dump,
            repeat_track_vote_repair=repair,
            repeat_track_vote_desperate_repair=desperate_repair,
            repair_blocks=repair_blocks,
        )
        grouped_blocks.extend(track_blocks)
        grouped_observation_groups.extend(track_groups)
        grouped_extra_candidate_blocks.extend(track_dump.extra_candidate_blocks)
    if not grouped_blocks:
        return None
    merged_track = _build_merged_track_candidate(
        group_key=group_key,
        blocks=tuple(grouped_blocks),
        extra_candidate_blocks=tuple(grouped_extra_candidate_blocks),
        block_selection=block_selection,
        verify_amiga_dos=verify_amiga_dos,
        repair=repair,
        desperate_repair=desperate_repair,
        repair_blocks=repair_blocks,
        quiet_repair=quiet_repair,
        repair_budget=repair_budget,
        candidate_count=len(grouped_blocks),
        observation_groups=tuple(grouped_observation_groups),
    )
    merged_track_key = _merged_track_quality_key(merged_track, verify_amiga_dos=verify_amiga_dos)
    if len(track_group) <= 1 or (
        merged_track_key[:2] == (0, 0)
        and (not merged_track.known_sector_repair_enabled or merged_track.known_sector_quality[0] == -SECTORS_PER_TRACK)
    ):
        return merged_track
    for track_dump in track_group:
        candidate_blocks, candidate_groups = _candidate_blocks_with_observation_groups(
            track_dump,
            repeat_track_vote_repair=repair,
            repeat_track_vote_desperate_repair=desperate_repair,
            repair_blocks=repair_blocks,
        )
        if not candidate_blocks:
            continue
        per_dump_track = _build_merged_track_candidate(
            group_key=group_key,
            blocks=candidate_blocks,
            extra_candidate_blocks=track_dump.extra_candidate_blocks,
            block_selection=block_selection,
            verify_amiga_dos=verify_amiga_dos,
            repair=repair,
            desperate_repair=desperate_repair,
            repair_blocks=repair_blocks,
            quiet_repair=quiet_repair,
            repair_budget=repair_budget,
            candidate_count=len(candidate_blocks),
            observation_groups=candidate_groups,
        )
        per_dump_key = _merged_track_quality_key(per_dump_track, verify_amiga_dos=verify_amiga_dos)
        if per_dump_key < merged_track_key:
            merged_track = per_dump_track
            merged_track_key = per_dump_key
            if merged_track_key[:2] == (0, 0):
                break
    return merged_track


def _merge_single_file_track_group_worker(
    checksum_mode: str,
    group_key: int,
    track_group: tuple[VbsTrackDump, ...],
    repair: bool,
    desperate_repair: bool,
    repair_blocks: tuple[str, ...] | None,
    block_selection: BlockSelectionMode,
    verify_amiga_dos: bool,
    repair_budget: RepairBudget | None,
    quiet_repair: bool,
) -> MergedVbsTrack | None:
    set_active_checksum_mode(checksum_mode)
    return _merge_single_file_track_group(
        group_key=group_key,
        track_group=track_group,
        repair=repair,
        desperate_repair=desperate_repair,
        repair_blocks=repair_blocks,
        block_selection=block_selection,
        verify_amiga_dos=verify_amiga_dos,
        repair_budget=repair_budget,
        quiet_repair=quiet_repair,
    )


def _blocks_with_out_of_range_candidates(
    track: VbsTrackDump,
    *,
    repeat_track_vote_repair: bool = True,
    repeat_track_vote_desperate_repair: bool = True,
    repair_blocks: tuple[str, ...] | None = None,
) -> tuple[DecodedBlock, ...]:
    return _candidate_blocks_with_observation_groups(
        track,
        repeat_track_vote_repair=repeat_track_vote_repair,
        repeat_track_vote_desperate_repair=repeat_track_vote_desperate_repair,
        repair_blocks=repair_blocks,
    )[0]


@lru_cache(maxsize=512)
def _candidate_blocks_with_observation_groups(
    track: VbsTrackDump,
    *,
    repeat_track_vote_repair: bool = True,
    repeat_track_vote_desperate_repair: bool = True,
    repair_blocks: tuple[str, ...] | None = None,
    source_key: int | None = None,
) -> tuple[tuple[DecodedBlock, ...], tuple[Hashable | None, ...]]:
    """Return merge candidates for one track dump plus the source frame of each candidate.

    Blocks decoded from a track pass of another track are not candidates of this track.
    """
    provenance = classify_frame_blocks(
        track.frame_reports,
        blocks=track.blocks,
        track_nr=track.track_nr,
        source_key=source_key,
    )
    frame_groups = provenance.groups
    foreign_indices = frozenset(index for index, is_foreign in enumerate(provenance.foreign) if is_foreign)
    # A confirmed own track pass means the pass classification already excludes the
    # frames of other tracks frame by frame. The fixed six-frame repeat vote is then not
    # used: its chunks need not line up with the real repeats and would drop own frames.
    own_pass_confirmed = any(group is not None for group in frame_groups)
    conflicting_repeat_indices = (
        frozenset()
        if own_pass_confirmed
        else _conflicting_repeat_candidate_indices(
            track,
            repair=repeat_track_vote_repair,
            desperate_repair=repeat_track_vote_desperate_repair,
        )
    )
    suppressed_indices = (
        _false_positive_zero_run_candidate_indices(track) | conflicting_repeat_indices | foreign_indices
    )
    kept_indices = tuple(index for index in range(len(track.blocks)) if index not in suppressed_indices)
    base_blocks = tuple(track.blocks[index] for index in kept_indices)
    base_groups = tuple(frame_groups[index] for index in kept_indices)

    if not track.frame_reports:
        return base_blocks, base_groups

    if REPAIR_BLOCK_NUMBER not in normalize_repair_block_options(repair_blocks):
        return base_blocks, base_groups

    seen_by_block: dict[int, set[bytes]] = {}
    for block in base_blocks:
        block_number = block.normalized_block_number
        if 0 <= block_number < BLOCKS_PER_TRACK:
            seen_by_block.setdefault(block_number, set()).add(block.normalized_data)

    augmented: list[DecodedBlock] = list(base_blocks)
    augmented_groups: list[Hashable | None] = list(base_groups)
    for frame_report in track.frame_reports:
        frame_blocks = track.blocks[frame_report.start_index : frame_report.start_index + frame_report.block_count]
        out_of_range_by_slot = {
            slot_error.slot_index: slot_error.block_number
            for slot_error in frame_report.slot_errors
            if slot_error.category == "Out of range"
            and isinstance(slot_error.block_number, int)
            and not isinstance(slot_error.block_number, bool)
            and 0 <= slot_error.block_number < BLOCKS_PER_TRACK
        }
        for slot_index, block in enumerate(frame_blocks):
            source_index = frame_report.start_index + slot_index
            if source_index in suppressed_indices:
                continue
            expected_block_number = out_of_range_by_slot.get(slot_index)
            if expected_block_number is None:
                continue
            if block.normalized_data in seen_by_block.setdefault(expected_block_number, set()):
                continue
            augmented.append(
                repair_block_header(
                    block,
                    block_number=expected_block_number,
                    repair_actions=(BLOCK_NUMBER_REMAP_REPAIR,),
                )
            )
            augmented_groups.append(frame_groups[source_index] if source_index < len(frame_groups) else None)
            seen_by_block[expected_block_number].add(block.normalized_data)

    return tuple(augmented), tuple(augmented_groups)


def _false_positive_zero_run_candidate_indices(track: VbsTrackDump) -> frozenset[int]:
    if not track.frame_reports:
        return frozenset()

    zero_payload = bytes(64)
    candidates_by_block: dict[int, list[tuple[int, DecodedBlock]]] = {}
    for index, block in enumerate(track.blocks):
        candidates_by_block.setdefault(block.normalized_block_number, []).append((index, block))

    suppressed_indices: set[int] = set()
    for frame_report in track.frame_reports:
        frame_blocks = track.blocks[frame_report.start_index : frame_report.start_index + frame_report.block_count]
        zero_run_candidates: list[tuple[int, int]] = []
        for slot_index, block in enumerate(frame_blocks):
            if not block.normalized_checksum_matches or block.normalized_data != zero_payload:
                continue
            zero_run_candidates.append((slot_index, block.normalized_block_number))

        if len(zero_run_candidates) < 5:
            continue

        block_numbers = sorted(block_number for _, block_number in zero_run_candidates)
        if block_numbers[-1] - block_numbers[0] > len(block_numbers) + 1:
            continue

        for slot_index, block_number in zero_run_candidates:
            current_index = frame_report.start_index + slot_index
            other_candidates = [
                candidate
                for candidate_index, candidate in candidates_by_block.get(block_number, ())
                if candidate_index != current_index
            ]
            if (
                other_candidates
                and all(not candidate.normalized_checksum_matches for candidate in other_candidates)
                and block.plausibility_score <= max(candidate.plausibility_score for candidate in other_candidates)
            ):
                suppressed_indices.add(current_index)

    return frozenset(suppressed_indices)


def _repeat_candidate_families(
    track: VbsTrackDump,
) -> tuple[tuple[tuple[int, ...], tuple[DecodedBlock, ...]], ...]:
    repeat_families: list[tuple[tuple[int, ...], tuple[DecodedBlock, ...]]] = []
    frames_per_track = _constants.FRAMES_PER_TRACK
    for repeat_start in range(0, len(track.frame_reports), frames_per_track):
        repeat_indices: list[int] = []
        repeat_blocks: list[DecodedBlock] = []
        for frame_report in track.frame_reports[repeat_start : repeat_start + frames_per_track]:
            frame_blocks = track.blocks[frame_report.start_index : frame_report.start_index + frame_report.block_count]
            for slot_index, block in enumerate(frame_blocks):
                repeat_indices.append(frame_report.start_index + slot_index)
                repeat_blocks.append(block)
        if repeat_blocks:
            repeat_families.append((tuple(repeat_indices), tuple(repeat_blocks)))
    return tuple(repeat_families)


def _repeat_track_vote_summaries(
    track: VbsTrackDump,
    repeat_families: tuple[tuple[tuple[int, ...], tuple[DecodedBlock, ...]], ...],
    *,
    repair: bool,
    desperate_repair: bool,
) -> tuple[tuple[tuple[int, ...], int | None, int], ...]:
    repeat_summaries: list[tuple[tuple[int, ...], int | None, int]] = []
    for repeat_indices, repeat_blocks in repeat_families:
        assembled = _assemble_track_from_blocks_for_mode(
            repeat_blocks,
            block_selection=track.block_selection,
            repair=repair,
            desperate_repair=desperate_repair,
            quiet_repair=True,
        )
        sectors = decode_track_sectors(assembled.raw_track)
        good_track_nrs = [sector.track_nr for sector in sectors if sector.checksum_ok and 0 <= sector.track_nr < 160]
        dominant_track_nr = Counter(good_track_nrs).most_common(1)[0][0] if good_track_nrs else None
        repeat_summaries.append((repeat_indices, dominant_track_nr, len(good_track_nrs)))
    return tuple(repeat_summaries)


def _suppressed_conflicting_repeat_indices(
    track_nr: int,
    repeat_summaries: tuple[tuple[tuple[int, ...], int | None, int], ...],
) -> frozenset[int]:
    matching_repeats = [summary for summary in repeat_summaries if summary[1] == track_nr and summary[2] > 0]
    conflicting_repeats = [
        summary for summary in repeat_summaries if summary[1] not in (None, track_nr) and summary[2] > 0
    ]
    if not matching_repeats or not conflicting_repeats:
        return frozenset()

    return frozenset(index for indices, _, _ in conflicting_repeats for index in indices)


def _conflicting_repeat_candidate_indices(
    track: VbsTrackDump,
    *,
    repair: bool = True,
    desperate_repair: bool = True,
) -> frozenset[int]:
    if not repair:
        return frozenset()

    if (
        not track.frame_reports
        or track.track_nr is None
        or _constants.FRAMES_PER_TRACK <= 0
        or len(track.frame_reports) <= _constants.FRAMES_PER_TRACK
    ):
        return frozenset()

    repeat_families = _repeat_candidate_families(track)
    if len(repeat_families) <= 1:
        return frozenset()

    repeat_summaries = _repeat_track_vote_summaries(
        track,
        repeat_families,
        repair=repair,
        desperate_repair=False,
    )
    if repair and desperate_repair and any(good_sector_count == 0 for _, _, good_sector_count in repeat_summaries):
        repeat_summaries = _repeat_track_vote_summaries(
            track,
            repeat_families,
            repair=True,
            desperate_repair=True,
        )

    return _suppressed_conflicting_repeat_indices(track.track_nr, repeat_summaries)


def repaired_block_entries_from_track(track: VbsTrackDump) -> tuple[RepairedBlockEntry, ...]:
    index_to_frame_slot: dict[int, tuple[int | None, int | None]] = {}
    for frame_report in track.frame_reports:
        for slot_index in range(frame_report.block_count):
            index_to_frame_slot[frame_report.start_index + slot_index] = (frame_report.frame_number, slot_index)

    augmented_blocks, augmented_groups = _candidate_blocks_with_observation_groups(track, repair_blocks=None)
    selected_blocks = set(
        _select_best_track_blocks_for_mode(
            augmented_blocks,
            block_selection=track.block_selection,
            observation_groups=augmented_groups,
        )
    )

    entries: list[RepairedBlockEntry] = []
    for index, block in enumerate(track.blocks):
        if not block.repair_actions:
            continue
        frame_number, slot_index = index_to_frame_slot.get(index, (None, None))
        entries.append(
            RepairedBlockEntry(
                source_track_index=track.source_track_index,
                track_nr=track.track_nr,
                frame_number=frame_number,
                slot_index=slot_index,
                block_number=block.normalized_block_number,
                repair_actions=tuple(block.repair_actions),
                selected=block in selected_blocks,
            )
        )

    if not track.frame_reports:
        return tuple(entries)

    seen_by_block: dict[int, set[bytes]] = {}
    for block in track.blocks:
        block_number = block.normalized_block_number
        if 0 <= block_number < BLOCKS_PER_TRACK:
            seen_by_block.setdefault(block_number, set()).add(block.normalized_data)

    for frame_report in track.frame_reports:
        frame_blocks = track.blocks[frame_report.start_index : frame_report.start_index + frame_report.block_count]
        out_of_range_by_slot = {
            slot_error.slot_index: slot_error.block_number
            for slot_error in frame_report.slot_errors
            if slot_error.category == "Out of range"
            and isinstance(slot_error.block_number, int)
            and not isinstance(slot_error.block_number, bool)
            and 0 <= slot_error.block_number < BLOCKS_PER_TRACK
        }
        for slot_index, block in enumerate(frame_blocks):
            expected_block_number = out_of_range_by_slot.get(slot_index)
            if expected_block_number is None:
                continue
            if block.normalized_data in seen_by_block.setdefault(expected_block_number, set()):
                continue
            repaired = repair_block_header(
                block,
                block_number=expected_block_number,
                repair_actions=(BLOCK_NUMBER_REMAP_REPAIR,),
            )
            seen_by_block[expected_block_number].add(block.normalized_data)
            entries.append(
                RepairedBlockEntry(
                    source_track_index=track.source_track_index,
                    track_nr=track.track_nr,
                    frame_number=frame_report.frame_number,
                    slot_index=slot_index,
                    block_number=expected_block_number,
                    repair_actions=repaired.repair_actions,
                    selected=repaired in selected_blocks,
                )
            )

    entries.sort(
        key=lambda entry: (
            entry.track_nr is None,
            entry.track_nr if entry.track_nr is not None else -1,
            entry.frame_number is None,
            entry.frame_number if entry.frame_number is not None else -1,
            entry.slot_index is None,
            entry.slot_index if entry.slot_index is not None else -1,
            entry.block_number,
            entry.repair_actions,
        )
    )
    return tuple(entries)


def _decode_raw_track_physical_slots(raw_track: bytes) -> tuple[DecodedSector, ...]:
    track_with_sync = inject_sector_sync_words(raw_track)
    return tuple(
        decode_sector_payload(track_with_sync[start : start + SECTOR_SIZE])
        for start in range(0, SECTORS_PER_TRACK * SECTOR_SIZE, SECTOR_SIZE)
    )


def _best_slots_by_sector_nr(slot_reports: tuple[DecodedSector, ...]) -> dict[int, int]:
    best: dict[int, int] = {}
    for slot_index, sector in enumerate(slot_reports):
        if not (0 <= sector.sector_nr < SECTORS_PER_TRACK):
            continue
        current_slot = best.get(sector.sector_nr)
        if current_slot is None or (sector.checksum_ok and not slot_reports[current_slot].checksum_ok):
            best[sector.sector_nr] = slot_index
    return best


def _replacement_slot_for_sector(
    slot_reports: tuple[DecodedSector, ...],
    sector_nr: int,
) -> int:
    for slot_index, sector in enumerate(slot_reports):
        if sector.sector_nr == sector_nr and not sector.checksum_ok:
            return slot_index
    for slot_index, sector in enumerate(slot_reports):
        if not sector.checksum_ok:
            return slot_index

    seen_sector_nrs: set[int] = set()
    for slot_index, sector in enumerate(slot_reports):
        if not sector.checksum_ok or not (0 <= sector.sector_nr < SECTORS_PER_TRACK):
            continue
        if sector.sector_nr in seen_sector_nrs:
            return slot_index
        seen_sector_nrs.add(sector.sector_nr)

    return sector_nr


def _merge_raw_tracks_at_sector_level(raw_tracks: list[bytes]) -> bytes:
    """Merge multiple independently-assembled raw tracks at the sector level.

    For each sector slot, prefers the first raw track that has a valid MFM
    checksum for that slot.  The result starts from the first track and
    injects better sectors from subsequent tracks where needed.
    """
    if len(raw_tracks) == 1:
        return raw_tracks[0]

    merged = bytearray(raw_tracks[0])
    current_slots = _decode_raw_track_physical_slots(bytes(merged))
    current_by_sector_nr = _best_slots_by_sector_nr(current_slots)

    for other_raw in raw_tracks[1:]:
        other_slots = _decode_raw_track_physical_slots(other_raw)
        other_by_sector_nr = _best_slots_by_sector_nr(other_slots)
        for sector_nr, other_slot_index in other_by_sector_nr.items():
            other_sector = other_slots[other_slot_index]
            if not other_sector.checksum_ok:
                continue
            current_slot_index = current_by_sector_nr.get(sector_nr)
            if current_slot_index is not None and current_slots[current_slot_index].checksum_ok:
                continue

            target_slot_index = _replacement_slot_for_sector(current_slots, sector_nr)
            source_start = other_slot_index * SECTOR_SIZE
            target_start = target_slot_index * SECTOR_SIZE
            merged[target_start : target_start + SECTOR_SIZE] = other_raw[source_start : source_start + SECTOR_SIZE]
            current_slots = _decode_raw_track_physical_slots(bytes(merged))
            current_by_sector_nr = _best_slots_by_sector_nr(current_slots)

    return bytes(merged)


def _merge_repair_reports(
    primary: SelectionRepairReport | None,
    secondary: SelectionRepairReport | None,
) -> SelectionRepairReport | None:
    if primary is None:
        return secondary
    if secondary is None:
        return primary
    return SelectionRepairReport(
        applied_passes=primary.applied_passes + secondary.applied_passes,
        skipped_slots=tuple(dict.fromkeys(primary.skipped_slots + secondary.skipped_slots)),
    )


def _repair_merged_track_dos_crc(
    track: MergedVbsTrack,
    *,
    repair_budget: RepairBudget | None,
    quiet_repair: bool,
) -> MergedVbsTrack:
    repaired_track = track
    selected_blocks = getattr(track, "selected_blocks", None)
    candidate_blocks = getattr(track, "candidate_blocks", None)
    if not selected_blocks or not candidate_blocks:
        return repaired_track

    dos_kwargs = {}
    if repair_budget is not None:
        dos_kwargs["repair_budget"] = repair_budget
    raw_track, dos_repair_report, selected_blocks = dos_crc_repair_track(
        track.raw_track,
        selected_blocks,
        candidate_blocks,
        track.track_nr,
        quiet_repair=quiet_repair,
        return_selected_blocks=True,
        **dos_kwargs,
    )
    decoded_sectors = decode_track_sectors(raw_track, position_numbers=True)
    sectors, known_repaired_sector_nrs, known_sector_quality = _analyze_known_sector_payloads(
        decoded_sectors,
        enabled=track.known_sector_repair_enabled,
    )
    return MergedVbsTrack(
        group_key=track.group_key,
        track_nr=track.track_nr,
        raw_track=raw_track,
        present_block_count=track.present_block_count,
        missing_block_count=track.missing_block_count,
        selected_bad_checksum=track.selected_bad_checksum,
        selected_sum_checksum=track.selected_sum_checksum,
        selected_crc8_checksum=track.selected_crc8_checksum,
        candidate_count=track.candidate_count,
        sectors=sectors,
        repair_report=_merge_repair_reports(track.repair_report, dos_repair_report),
        candidate_blocks=candidate_blocks,
        selected_blocks=selected_blocks,
        known_sector_repair_enabled=track.known_sector_repair_enabled,
        known_sector_quality=known_sector_quality,
        known_repaired_sector_nrs=known_repaired_sector_nrs,
    )


def _repair_merged_track_dos_crc_worker(
    checksum_mode: str,
    track: MergedVbsTrack,
    repair_budget: RepairBudget | None,
    quiet_repair: bool,
) -> MergedVbsTrack:
    set_active_checksum_mode(checksum_mode)
    return _repair_merged_track_dos_crc(
        track,
        repair_budget=repair_budget,
        quiet_repair=quiet_repair,
    )
