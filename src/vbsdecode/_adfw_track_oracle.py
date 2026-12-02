"""ADF-W track CRC16 oracle for merged tracks with bad sectors.

Enabled by ``--repair-blocks adf-w`` together with ``--id``. The oracle is used only when
every clean track of the disk matches one ADF-W entry. The entry's CRC16 of a bad track
is then the target. First, combinations of observed candidate blocks of the bad sector
slots are tried; then the bits of blocks without a checksum-valid read are solved for
(``_adfw_bit_solver``). Either result is accepted only when every sector of the track
passes its checksum, the track CRC16 equals the target, and exactly one track content does.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from itertools import product
from math import prod
from typing import Any

from . import adfw_identification as _adfw_identification
from ._adfw_bit_solver import (
    NO_BROKEN_BLOCK,
    BitProblem,
    BitSolution,
    broken_blocks_for_slots,
    solve_bit_problems,
    solve_broken_blocks,
    suspect_blocks_for_slot,
)
from .adfw_identification import AdfwIndex, AdfwMatch, compute_adfw_track_signatures
from .block_decode import DecodedBlock
from .constants import SECTORS_PER_TRACK
from .floppy_restore import (
    ADFW_BIT_CHANGE_INDEX,
    REPAIR_KIND_ADFW,
    REPAIR_KIND_ADFW_BIT,
    DecodedSector,
    RepairBudget,
    SelectionRepairPass,
    SelectionRepairReport,
    _decode_block_into_track,
    _decode_track_slot_reports,
    _decode_track_slot_reports_for_indices,
    _dos_crc_bad_slots_from_reports,
    _logical_bad_slot_indices,
    _sector_has_bad_dos_crc,
    _slot_overlapping_block_numbers,
    decode_track_sectors,
)

ADFW_ORACLE_TOP_MATCH_LIMIT = 16
ADFW_ORACLE_MIN_DISTINCT_MATCHED_TRACKS = 32
ADFW_ORACLE_MAX_CANDIDATES_PER_BLOCK = 8
ADFW_ORACLE_MAX_SLOT_COMBINATIONS = 65_536
ADFW_ORACLE_MAX_SLOT_OPTIONS = 64
ADFW_ORACLE_MAX_TRACK_COMBINATIONS = 4_096

_ADF_SECTOR_SIZE = 512
_ADF_TRACK_SIZE = SECTORS_PER_TRACK * _ADF_SECTOR_SIZE
_ADF_TRACK_COUNT = 160


@dataclass(frozen=True)
class AdfwOracleTrackRepair:
    track_nr: int
    method: str
    sector_nrs: tuple[int, ...]
    changed_blocks: tuple[int, ...]
    changed_bits: int
    tried_combinations: int


@dataclass(frozen=True)
class AdfwOracleOutcome:
    merged_tracks: tuple[Any, ...]
    matches: tuple[AdfwMatch, ...] = ()
    repairs: tuple[AdfwOracleTrackRepair, ...] = ()
    unresolved: tuple[tuple[int, str], ...] = ()

    def payload(self) -> dict[str, object] | None:
        if not self.matches:
            return None
        return {
            "entries": [match.name for match in self.matches],
            "confirmed": [
                {
                    "track": repair.track_nr,
                    "method": repair.method,
                    "sectors": list(repair.sector_nrs),
                    "blocks": list(repair.changed_blocks),
                    "changed_bits": repair.changed_bits,
                }
                for repair in self.repairs
            ],
            "unresolved": [{"track": track_nr, "reason": reason} for track_nr, reason in self.unresolved],
        }


@dataclass(frozen=True)
class _SlotOptions:
    slot_index: int
    block_numbers: tuple[int, ...]
    block_options: tuple[tuple[DecodedBlock, ...], ...]
    passing: tuple[dict[int, DecodedBlock], ...]
    total_combinations: int
    tried_combinations: int


def _format_track(track_nr: int) -> str:
    return f"T{track_nr // 2:02d}.{track_nr % 2}"


def _track_bytes(sectors: Sequence[DecodedSector]) -> bytes | None:
    by_sector_nr = {sector.sector_nr: sector.payload for sector in sectors if 0 <= sector.sector_nr < SECTORS_PER_TRACK}
    if len(by_sector_nr) != SECTORS_PER_TRACK:
        return None
    return b"".join(by_sector_nr[sector_nr] for sector_nr in range(SECTORS_PER_TRACK))


def _track_crc16(track_bytes: bytes) -> int:
    return compute_adfw_track_signatures(track_bytes)[0].crc16


def _is_distinctive(track_bytes: bytes) -> bool:
    return track_bytes.count(track_bytes[:1]) != len(track_bytes)


def _merged_track_is_clean(track: Any, *, check_dos: bool) -> bool:
    if any(not sector.checksum_ok for sector in track.sectors):
        return False
    return not (check_dos and _dos_crc_bad_slots_from_reports(track.sectors, track.group_key))


def _qualifying_matches(
    clean_tracks: dict[int, bytes],
    *,
    index: AdfwIndex,
    identify: Callable[..., tuple[AdfwMatch, ...]],
) -> tuple[AdfwMatch, ...]:
    """ADF-W entries whose informative CRC16 of every clean track matches the disk."""
    adf_data = bytearray(_ADF_TRACK_COUNT * _ADF_TRACK_SIZE)
    for track_nr, track_bytes in clean_tracks.items():
        adf_data[track_nr * _ADF_TRACK_SIZE : (track_nr + 1) * _ADF_TRACK_SIZE] = track_bytes
    matches = identify(
        bytes(adf_data),
        index=index,
        similarity_threshold=0.0,
        present_track_nrs=tuple(sorted(clean_tracks)),
        ignored_track_nrs=tuple(track_nr for track_nr in range(_ADF_TRACK_COUNT) if track_nr not in clean_tracks),
    )
    clean_crcs = {track_nr: _track_crc16(track_bytes) for track_nr, track_bytes in clean_tracks.items()}
    distinctive_track_nrs = {track_nr for track_nr, track_bytes in clean_tracks.items() if _is_distinctive(track_bytes)}
    qualifying: list[AdfwMatch] = []
    for match in matches[:ADFW_ORACLE_TOP_MATCH_LIMIT]:
        signatures = index.disk_signatures_np[match.disk_id]
        matched_distinctive = 0
        for track_nr, crc16 in clean_crcs.items():
            expected = int(signatures[track_nr])
            if expected == 0:
                continue
            if expected != crc16:
                break
            matched_distinctive += track_nr in distinctive_track_nrs
        else:
            if matched_distinctive >= ADFW_ORACLE_MIN_DISTINCT_MATCHED_TRACKS:
                qualifying.append(match)
    return tuple(qualifying)


def _target_crc16(track_nr: int, matches: Sequence[AdfwMatch], index: AdfwIndex) -> int | None:
    values = {int(index.disk_signatures_np[match.disk_id][track_nr]) for match in matches}
    if len(values) != 1:
        return None
    value = values.pop()
    return value or None


def _block_options(
    block_number: int,
    selected_blocks: dict[int, DecodedBlock],
    candidate_blocks: dict[int, tuple[DecodedBlock, ...]],
) -> tuple[DecodedBlock, ...]:
    current = selected_blocks.get(block_number)
    ordered = ((current,) if current is not None else ()) + tuple(candidate_blocks.get(block_number, ()))
    options: list[DecodedBlock] = []
    seen_data: set[bytes] = set()
    for block in ordered:
        if block.normalized_data in seen_data:
            continue
        seen_data.add(block.normalized_data)
        options.append(block)
    return tuple(options)


def _slot_options(
    raw_track: bytes,
    slot_index: int,
    *,
    track_nr: int,
    check_dos: bool,
    selected_blocks: dict[int, DecodedBlock],
    candidate_blocks: dict[int, tuple[DecodedBlock, ...]],
) -> _SlotOptions | str:
    block_numbers: list[int] = []
    block_options: list[tuple[DecodedBlock, ...]] = []
    for block_number in _slot_overlapping_block_numbers(slot_index):
        options = _block_options(block_number, selected_blocks, candidate_blocks)
        if options:
            block_numbers.append(block_number)
            block_options.append(options)

    cap = ADFW_ORACLE_MAX_CANDIDATES_PER_BLOCK
    capped = [options[:cap] for options in block_options]
    while prod(len(options) for options in capped) > ADFW_ORACLE_MAX_SLOT_COMBINATIONS and cap > 1:
        cap -= 1
        capped = [options[:cap] for options in block_options]
    total_combinations = prod(len(options) for options in capped)
    if total_combinations > ADFW_ORACLE_MAX_SLOT_COMBINATIONS:
        return "combination budget"

    trial = bytearray(raw_track)
    passing: list[dict[int, DecodedBlock]] = []
    tried = 0
    for choice in product(*capped):
        tried += 1
        for block in choice:
            _decode_block_into_track(trial, block)
        sector = _decode_track_slot_reports_for_indices(bytes(trial), (slot_index,))[slot_index]
        if not sector.checksum_ok or sector.track_nr != track_nr or not 0 <= sector.sector_nr < SECTORS_PER_TRACK:
            continue
        if check_dos and _sector_has_bad_dos_crc(track_nr, sector):
            continue
        passing.append(dict(zip(block_numbers, choice, strict=True)))
        if len(passing) > ADFW_ORACLE_MAX_SLOT_OPTIONS:
            return "too many checksum-valid variants"
    if not passing:
        return "no checksum-valid variant"
    return _SlotOptions(
        slot_index=slot_index,
        block_numbers=tuple(block_numbers),
        block_options=tuple(capped),
        passing=tuple(passing),
        total_combinations=total_combinations,
        tried_combinations=tried,
    )


def _combined_assignment(parts: Sequence[dict[int, DecodedBlock]]) -> dict[int, DecodedBlock] | None:
    assignment: dict[int, DecodedBlock] = {}
    for part in parts:
        for block_number, block in part.items():
            existing = assignment.get(block_number)
            if existing is not None and existing.normalized_data != block.normalized_data:
                return None
            assignment[block_number] = block
    return assignment


def _resolve_track(
    track: Any,
    *,
    target_crc16: int,
    check_dos: bool,
) -> tuple[Any, AdfwOracleTrackRepair] | str:
    slot_reports = _decode_track_slot_reports(track.raw_track)
    bad_slots = set(_logical_bad_slot_indices(slot_reports))
    if check_dos:
        bad_slots.update(_dos_crc_bad_slots_from_reports(slot_reports, track.group_key))
    if not bad_slots:
        return "no bad sector slot"
    ordered_bad_slots = tuple(sorted(bad_slots))

    block_result = _resolve_track_blocks(
        track,
        bad_slots=ordered_bad_slots,
        target_crc16=target_crc16,
        check_dos=check_dos,
    )
    if not isinstance(block_result, str) or block_result.startswith("ambiguous"):
        return block_result
    bit_result = _resolve_track_bits(track, bad_slots=ordered_bad_slots, target_crc16=target_crc16)
    if isinstance(bit_result, str):
        return f"blocks: {block_result}; bits: {bit_result}"
    return bit_result


def _resolve_track_blocks(
    track: Any,
    *,
    bad_slots: tuple[int, ...],
    target_crc16: int,
    check_dos: bool,
) -> tuple[Any, AdfwOracleTrackRepair] | str:
    selected_blocks = track.selected_blocks or {}
    candidate_blocks = track.candidate_blocks or {}
    slot_options: list[_SlotOptions] = []
    for slot_index in bad_slots:
        options = _slot_options(
            track.raw_track,
            slot_index,
            track_nr=track.group_key,
            check_dos=check_dos,
            selected_blocks=selected_blocks,
            candidate_blocks=candidate_blocks,
        )
        if isinstance(options, str):
            return f"slot {slot_index}: {options}"
        slot_options.append(options)

    if prod(len(options.passing) for options in slot_options) > ADFW_ORACLE_MAX_TRACK_COMBINATIONS:
        return "combination budget"

    matching: dict[bytes, tuple[bytes, dict[int, DecodedBlock], tuple[DecodedSector, ...]]] = {}
    for parts in product(*(options.passing for options in slot_options)):
        assignment = _combined_assignment(parts)
        if assignment is None:
            continue
        trial = bytearray(track.raw_track)
        for block in assignment.values():
            _decode_block_into_track(trial, block)
        trial_raw = bytes(trial)
        if _logical_bad_slot_indices(_decode_track_slot_reports(trial_raw)):
            continue
        sectors = decode_track_sectors(trial_raw, position_numbers=True)
        track_bytes = _track_bytes(sectors)
        if track_bytes is None or _track_crc16(track_bytes) != target_crc16:
            continue
        matching.setdefault(track_bytes, (trial_raw, assignment, sectors))
        if len(matching) > 1:
            return "ambiguous CRC16 match"
    if not matching:
        return "no CRC16 match"

    raw_track, assignment, sectors = next(iter(matching.values()))
    changed_block_numbers = _changed_block_numbers(track, assignment)
    passes = tuple(
        SelectionRepairPass(
            slot_index=options.slot_index,
            candidate_block_numbers=options.block_numbers,
            changed_blocks=tuple(
                (block_number, _option_index(block_options, assignment[block_number]))
                for block_number, block_options in zip(options.block_numbers, options.block_options, strict=True)
                if block_number in changed_block_numbers
            ),
            total_combinations=options.total_combinations,
            tried_combinations=options.tried_combinations,
            bad_slots_before=len(slot_options),
            bad_slots_after=0,
            kind=REPAIR_KIND_ADFW,
        )
        for options in slot_options
    )
    return _apply_track_repair(
        track,
        raw_track=raw_track,
        assignment=assignment,
        sectors=sectors,
        passes=passes,
        repair=AdfwOracleTrackRepair(
            track_nr=track.group_key,
            method="blocks",
            sector_nrs=(),
            changed_blocks=changed_block_numbers,
            changed_bits=0,
            tried_combinations=sum(options.tried_combinations for options in slot_options),
        ),
    )


def _resolve_track_bits(
    track: Any,
    *,
    bad_slots: tuple[int, ...],
    target_crc16: int,
) -> tuple[Any, AdfwOracleTrackRepair] | str:
    method = "bits"
    broken = broken_blocks_for_slots(
        bad_slots,
        selected_blocks=track.selected_blocks or {},
        candidate_blocks=track.candidate_blocks or {},
    )
    if broken == NO_BROKEN_BLOCK and len(bad_slots) == 1:
        method = "silent-vbs-bits"
        solution = _solve_silent_vbs_block(track, slot_index=bad_slots[0], target_crc16=target_crc16)
    elif isinstance(broken, str):
        return broken
    else:
        solution = solve_broken_blocks(
            track.raw_track,
            track_nr=track.group_key,
            bad_slots=bad_slots,
            broken=broken,
            target_crc16=target_crc16,
            track_crc16=_track_crc16,
        )
    if isinstance(solution, str):
        return solution
    passes = tuple(
        SelectionRepairPass(
            slot_index=slot_index,
            candidate_block_numbers=_slot_overlapping_block_numbers(slot_index),
            changed_blocks=tuple(
                (block_number, ADFW_BIT_CHANGE_INDEX)
                for block_number in _slot_overlapping_block_numbers(slot_index)
                if block_number in solution.blocks
            ),
            total_combinations=solution.evaluated,
            tried_combinations=solution.evaluated,
            bad_slots_before=len(bad_slots),
            bad_slots_after=0,
            kind=REPAIR_KIND_ADFW_BIT,
        )
        for slot_index in bad_slots
    )
    return _apply_track_repair(
        track,
        raw_track=solution.raw_track,
        assignment=solution.blocks,
        sectors=solution.sectors,
        passes=passes,
        repair=AdfwOracleTrackRepair(
            track_nr=track.group_key,
            method=method,
            sector_nrs=(),
            changed_blocks=tuple(sorted(solution.blocks)),
            changed_bits=solution.changed_bits,
            tried_combinations=solution.evaluated,
        ),
    )


def _solve_silent_vbs_block(track: Any, *, slot_index: int, target_crc16: int) -> BitSolution | str:
    """Try each VBS-valid block of the slot as the one carrying wrong data; one track content must win.

    All suspects share one candidate budget, so the CRC16 decides among at most as many candidates
    as for a single broken block.
    """
    suspects = suspect_blocks_for_slot(slot_index, selected_blocks=track.selected_blocks or {})
    if not suspects:
        return NO_BROKEN_BLOCK
    problems = tuple(
        BitProblem(
            track.raw_track,
            track_nr=track.group_key,
            bad_slots=(slot_index,),
            broken=(suspect,),
            target_crc16=target_crc16,
            track_crc16=_track_crc16,
        )
        for suspect in suspects
    )
    result = solve_bit_problems(problems)
    return result if isinstance(result, BitSolution) else f"silent VBS: {result}"


def _option_index(options: Sequence[DecodedBlock], chosen: DecodedBlock) -> int:
    return next(index for index, block in enumerate(options) if block.normalized_data == chosen.normalized_data)


def _changed_block_numbers(track: Any, assignment: dict[int, DecodedBlock]) -> tuple[int, ...]:
    selected_blocks = track.selected_blocks or {}
    return tuple(
        sorted(
            block_number
            for block_number, block in assignment.items()
            if block_number not in selected_blocks
            or selected_blocks[block_number].normalized_data != block.normalized_data
        )
    )


def _apply_track_repair(
    track: Any,
    *,
    raw_track: bytes,
    assignment: dict[int, DecodedBlock],
    sectors: tuple[DecodedSector, ...],
    passes: tuple[SelectionRepairPass, ...],
    repair: AdfwOracleTrackRepair,
) -> tuple[Any, AdfwOracleTrackRepair]:
    previous = track.repair_report
    repair_report = SelectionRepairReport(
        applied_passes=(previous.applied_passes if previous is not None else ()) + passes,
        skipped_slots=previous.skipped_slots if previous is not None else (),
        budget=previous.budget if previous is not None else RepairBudget(),
    )
    selected_blocks = dict(track.selected_blocks or {})
    selected_blocks.update(assignment)
    previous_sectors = {sector.sector_nr: sector for sector in track.sectors}
    changed_sector_nrs = tuple(
        sector.sector_nr
        for sector in sectors
        if (previous_sector := previous_sectors.get(sector.sector_nr)) is None
        or not previous_sector.checksum_ok
        or previous_sector.payload != sector.payload
    )
    repaired_track = replace(
        track,
        raw_track=raw_track,
        sectors=sectors,
        selected_blocks=selected_blocks,
        repair_report=repair_report,
        known_repaired_sector_nrs=(),
    )
    return repaired_track, replace(repair, sector_nrs=changed_sector_nrs)


def resolve_bad_tracks_with_adfw(
    merged_tracks: Sequence[Any],
    *,
    index: AdfwIndex,
    check_dos: bool,
    identify: Callable[..., tuple[AdfwMatch, ...]] | None = None,
    on_track_done: Callable[[int, int], None] | None = None,
) -> AdfwOracleOutcome:
    if identify is None:
        identify = _adfw_identification.identify_adf_with_adfw
    tracks = tuple(merged_tracks)
    clean_tracks: dict[int, bytes] = {}
    bad_positions: list[int] = []
    for position, track in enumerate(tracks):
        if not 0 <= track.group_key < _ADF_TRACK_COUNT:
            continue
        track_bytes = _track_bytes(track.sectors)
        if track_bytes is not None and _merged_track_is_clean(track, check_dos=check_dos):
            clean_tracks[track.group_key] = track_bytes
        else:
            bad_positions.append(position)
    distinctive_clean_count = sum(1 for track_bytes in clean_tracks.values() if _is_distinctive(track_bytes))
    if not bad_positions or distinctive_clean_count < ADFW_ORACLE_MIN_DISTINCT_MATCHED_TRACKS:
        return AdfwOracleOutcome(merged_tracks=tracks)

    matches = _qualifying_matches(clean_tracks, index=index, identify=identify)
    if not matches:
        return AdfwOracleOutcome(merged_tracks=tracks)

    resolved_tracks = list(tracks)
    repairs: list[AdfwOracleTrackRepair] = []
    unresolved: list[tuple[int, str]] = []
    for completed, position in enumerate(bad_positions, start=1):
        track = tracks[position]
        target_crc16 = _target_crc16(track.group_key, matches, index)
        if target_crc16 is None:
            unresolved.append((track.group_key, "no unique ADF-W CRC16"))
        else:
            result = _resolve_track(track, target_crc16=target_crc16, check_dos=check_dos)
            if isinstance(result, str):
                unresolved.append((track.group_key, result))
            else:
                resolved_tracks[position], repair = result
                repairs.append(repair)
        if on_track_done is not None:
            on_track_done(completed, len(bad_positions))
    return AdfwOracleOutcome(
        merged_tracks=tuple(resolved_tracks),
        matches=matches,
        repairs=tuple(repairs),
        unresolved=tuple(unresolved),
    )


def format_adfw_oracle_lines(outcome: AdfwOracleOutcome) -> tuple[str, ...]:
    if not outcome.matches:
        return ()
    lines = [f"ADF-W track oracle: {outcome.matches[0].name}"]
    for repair in outcome.repairs:
        sectors = ", ".join(str(sector_nr) for sector_nr in repair.sector_nrs) or "none"
        blocks = ", ".join(f"b{block_number:03d}" for block_number in repair.changed_blocks) or "none"
        bits = f"; {repair.changed_bits} bits changed" if repair.method == "bits" else ""
        lines.append(
            f"  {_format_track(repair.track_nr)}: confirmed by ADF-W CRC16 via {repair.method} "
            f"(sectors {sectors}; blocks {blocks}{bits}; {repair.tried_combinations} tries)"
        )
    for track_nr, reason in outcome.unresolved:
        lines.append(f"  {_format_track(track_nr)}: not resolved ({reason})")
    return tuple(lines)
