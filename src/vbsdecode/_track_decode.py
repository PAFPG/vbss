from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable, MutableMapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import constants as _constants
from ._decode_types import _FrameDecodeBlocks, _FrameErrorSummary, _TrackDecodeResult
from ._empty_slots import empty_slot_indices_from_bitplane
from ._observation_groups import classify_frame_blocks
from .block_decode import DecodedBlock, decode_frame_blocks
from .constants import BLOCKS_PER_TRACK, SECTOR_SIZE, SECTORS_PER_TRACK, TRACK_REPEAT_COUNT
from .floppy_restore import (
    BYTES_PER_BLOCK,
    REPAIR_BLOCK_NUMBER,
    REPAIR_BLOCK_SYNC,
    BlockSelectionMode,
    normalize_repair_block_options,
)
from .png_input import FrameSource, refine_bbox_top_to_first_white_row
from .vbs_dump import VbsFrameSlotError


@dataclass(frozen=True)
class _TrackDecodePhase1Config:
    bbox: tuple[int, int, int, int]
    row_offset: int
    row_jitter: int
    y0_jitter: int
    col_jitter: int
    verbose: bool
    very_verbose: bool
    skip_redundant_repeats: bool
    block_selection: BlockSelectionMode
    use_raw_bad_window_search: bool = False
    force_phase1_window_scan: bool = False
    avoid_track_nrs: tuple[int, ...] = ()


@dataclass(frozen=True)
class _TrackDecodePhase1Deps:
    raise_if_cancelled: Callable[..., None]
    decode_track_blocks_from_frames: Callable[
        ...,
        tuple[
            tuple[DecodedBlock, ...],
            tuple[_FrameDecodeBlocks, ...],
            tuple[_FrameErrorSummary, ...],
            float,
            float,
            int | None,
        ],
    ]
    trim_trailing_non_data_frame_reports: Callable[[tuple[_FrameDecodeBlocks, ...]], tuple[_FrameDecodeBlocks, ...]]
    repair_track_frame_blocks: Callable[
        [tuple[DecodedBlock, ...], tuple[_FrameDecodeBlocks, ...]],
        tuple[tuple[DecodedBlock, ...], tuple[_FrameDecodeBlocks, ...], tuple[_FrameErrorSummary, ...]],
    ]
    augment_blocks_with_out_of_range_repair_candidates: Callable[
        [tuple[DecodedBlock, ...], tuple[_FrameDecodeBlocks, ...]], tuple[DecodedBlock, ...]
    ]
    assemble_track_from_blocks: Callable[..., Any]
    select_best_track_blocks: Callable[..., tuple[DecodedBlock, ...]]
    count_raw_bad_selected_blocks: Callable[[tuple[DecodedBlock, ...], tuple[DecodedBlock, ...]], int]
    checksum_match_kind: Callable[[DecodedBlock], str]
    decode_track_sectors: Callable[..., Sequence[Any]]
    detect_track_nr_from_raw: Callable[[bytes], int | None]


@dataclass(frozen=True)
class _TrackBlockDecodeOptions:
    capture_frame_blocks: bool = False
    capture_empty_slots: bool = False
    row_jitter: int = 0
    y0_jitter: int = 0
    col_jitter: int = 0
    verbose: bool = False
    very_verbose: bool = False
    initial_override_top: int | None = None


@dataclass(frozen=True)
class _TrackBlockDecodeDeps:
    decode_frame_blocks: Callable[..., tuple[DecodedBlock, ...] | list[DecodedBlock]]
    refine_bbox_top: Callable[..., tuple[int, int, int, int]]
    empty_slot_indices_from_loaded: Callable[..., tuple[int, ...]]
    frame_error_summary_from_blocks: Callable[..., _FrameErrorSummary]


@dataclass(frozen=True)
class _TrackBlockDecodeGeometry:
    left: int
    top: int
    right: int
    bottom: int

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        return (self.left, self.top, self.right, self.bottom)

    @property
    def bbox_height(self) -> int:
        return self.bottom - self.top


@dataclass(frozen=True)
class _LoadedVariantRequest:
    source: FrameSource
    frame_number: int
    gray: np.ndarray
    base_top: int
    geometry: _TrackBlockDecodeGeometry
    col_shifts: tuple[int, ...]
    y0_shifts: tuple[int, ...]
    anchor_xs: Any
    is_binary_source: bool
    refine_top_bbox: bool
    refine_bbox_top: Callable[..., tuple[int, int, int, int]]


@dataclass(frozen=True)
class _VariantBlockDecodeRequest:
    loaded_variants: Sequence[Any]
    row_offset: int
    row_jitter: int
    decode_frame_blocks: Callable[..., tuple[DecodedBlock, ...] | list[DecodedBlock]]


@dataclass(frozen=True)
class _LockedTopRescueRequest:
    source: FrameSource
    frame_number: int
    gray: np.ndarray
    geometry: _TrackBlockDecodeGeometry
    active_top: int
    primary_valid: int
    col_shifts: tuple[int, ...]
    row_offset: int
    row_jitter: int
    anchor_xs: Any
    is_binary_source: bool
    decode_frame_blocks: Callable[..., tuple[DecodedBlock, ...] | list[DecodedBlock]]


@dataclass(frozen=True)
class _LockedTopRescueResult:
    loaded_variants: list[Any] | None
    primary_blocks: tuple[DecodedBlock, ...] | None
    frame_blocks: tuple[DecodedBlock, ...] | None
    active_top: int
    override_top: int | None
    primary_valid: int
    t_load: float
    t_decode: float
    rescued: bool


@dataclass(frozen=True)
class _TopSweepRequest:
    source: FrameSource
    frame_number: int
    gray: np.ndarray
    geometry: _TrackBlockDecodeGeometry
    row_offset: int
    col_shifts: tuple[int, ...]
    y0_shifts: tuple[int, ...]
    anchor_xs: Any
    is_binary_source: bool
    decode_frame_blocks: Callable[..., tuple[DecodedBlock, ...] | list[DecodedBlock]]
    refine_bbox_top: Callable[..., tuple[int, int, int, int]]


@dataclass(frozen=True)
class _TopSweepResult:
    loaded_variants: list[Any]
    primary_blocks: tuple[DecodedBlock, ...]
    frame_blocks: tuple[DecodedBlock, ...]
    active_top: int
    override_top: int | None
    found: bool


@dataclass(frozen=True)
class _Phase1DecodedFrame:
    report: _FrameDecodeBlocks
    frame_blocks: tuple[DecodedBlock, ...]
    frame_error_summary: _FrameErrorSummary | None = None


@dataclass(frozen=True)
class _Phase1FrameDecodeContext:
    source: FrameSource
    geometry: _TrackBlockDecodeGeometry
    row_offset: int
    decode_options: _TrackBlockDecodeOptions
    decode_deps: _TrackBlockDecodeDeps
    col_shifts: tuple[int, ...]
    y0_shifts: tuple[int, ...]
    anchor_xs: Any
    is_binary_source: bool
    gray_frame_cache: MutableMapping[int, np.ndarray]


_FrameDecodeCache = dict[tuple[int, int, int | None], tuple[_Phase1DecodedFrame | None, int, int | None]]


def _count_valid_track_blocks(blocks: tuple[DecodedBlock, ...]) -> int:
    return sum(
        1
        for block in blocks
        if block.normalized_header_is_expected
        and block.normalized_block_number is not None
        and 0 <= int(block.normalized_block_number) < BLOCKS_PER_TRACK
    )


def _track_block_quality_key(blocks: tuple[DecodedBlock, ...]) -> tuple[int, int, int]:
    valid_numbers: set[int] = set()
    checksum_numbers: set[int] = set()
    data_distance = 0
    for block in blocks:
        if not block.normalized_header_is_expected:
            continue
        block_number = block.normalized_block_number
        if block_number is None or not 0 <= int(block_number) < BLOCKS_PER_TRACK:
            continue
        valid_numbers.add(int(block_number))
        data_distance += int(block.data_distance_sum)
        if block.normalized_checksum_matches:
            checksum_numbers.add(int(block_number))
    return (len(valid_numbers), len(checksum_numbers), -data_distance)


def _tbc_candidate_slot_indices(blocks: tuple[DecodedBlock, ...]) -> tuple[int, ...]:
    slot_indices: list[int] = []
    non_data_syncs = {
        _constants.FIRSTBLOCKSYNC,
        _constants.TRACKSYNC,
        _constants.BACKUPSYNC,
        _constants.ERRORSYNC,
    }
    for slot_index, block in enumerate(blocks[: _constants.BLOCKS_PER_FRAME]):
        if block.normalized_header_sync in non_data_syncs:
            continue
        block_number = block.normalized_block_number
        if (
            not block.normalized_header_is_expected
            or block_number is None
            or not 0 <= int(block_number) < BLOCKS_PER_TRACK
        ):
            slot_indices.append(slot_index)
    return tuple(slot_indices)


def _should_try_tbc_resample(blocks: tuple[DecodedBlock, ...]) -> bool:
    return bool(_tbc_candidate_slot_indices(blocks))


# Frames whose content moved vertically by a row or two (whole frame or below a mid-frame jump)
# have several slots with an invalid header. Two such slots are normal: every track has two
# filler slots, so the rescue starts at three.
_SLOT_PHASE_RESCUE_MIN_UNKNOWN_SLOTS = 3
_SLOT_PHASE_RESCUE_DELTAS = (1, -1, 2, -2)
_NON_DATA_HEADER_SYNCS = frozenset(
    (_constants.FIRSTBLOCKSYNC, _constants.TRACKSYNC, _constants.BACKUPSYNC, _constants.ERRORSYNC)
)


def _is_usable_track_block(block: DecodedBlock) -> bool:
    block_number = block.normalized_block_number
    return (
        block.normalized_header_is_expected
        and block.normalized_checksum_matches
        and block_number is not None
        and 0 <= int(block_number) < BLOCKS_PER_TRACK
    )


def _rescue_slot_row_phases(
    primary_blocks: tuple[DecodedBlock, ...],
    *,
    decode_shifted: Callable[[int], Sequence[DecodedBlock]],
) -> tuple[tuple[DecodedBlock, ...], tuple[DecodedBlock, ...]]:
    """Re-read damaged slots from the frame loaded one or two logical rows lower or higher.

    ``decode_shifted(delta)`` decodes the frame with its top moved by ``delta`` logical rows. A slot
    takes the first block of +1, -1, +2, -2 that has a valid header, a matching checksum and a block
    number not yet usable in this frame. A slot with a valid header keeps its block number. Returns
    ``(primary_blocks, displaced_blocks)``; displaced blocks with a valid header stay candidates.
    Without a replacement the original tuple is returned and nothing is displaced.
    """
    frame_slots = primary_blocks[: _constants.BLOCKS_PER_FRAME]
    unknown_slots = sum(
        1
        for block in frame_slots
        if not block.normalized_header_is_expected and block.normalized_header_sync not in _NON_DATA_HEADER_SYNCS
    )
    if unknown_slots < _SLOT_PHASE_RESCUE_MIN_UNKNOWN_SLOTS:
        return primary_blocks, ()

    slots = list(primary_blocks)
    usable_numbers = {int(block.normalized_block_number) for block in frame_slots if _is_usable_track_block(block)}
    displaced: list[DecodedBlock] = []
    for delta in _SLOT_PHASE_RESCUE_DELTAS:
        for slot_index, candidate in enumerate(decode_shifted(delta)):
            if slot_index >= len(frame_slots) or not _is_usable_track_block(candidate):
                continue
            current = slots[slot_index]
            block_number = int(candidate.normalized_block_number)
            if _is_usable_track_block(current) or current.normalized_header_sync in _NON_DATA_HEADER_SYNCS:
                continue
            if block_number in usable_numbers:
                continue
            if current.normalized_header_is_expected:
                if current.normalized_block_number != block_number:
                    continue
                displaced.append(current)
            slots[slot_index] = candidate
            usable_numbers.add(block_number)
    if not displaced and all(new is old for new, old in zip(slots, primary_blocks, strict=True)):
        return primary_blocks, ()
    return tuple(slots), tuple(displaced)


def _phase1_track_stride(source: FrameSource) -> int:
    repeat_count = (
        TRACK_REPEAT_COUNT * 2
        if getattr(source, "scan_mode", None) == "i" and bool(getattr(source, "ntsc_in_pal", False))
        else TRACK_REPEAT_COUNT
    )
    return _constants.FRAMES_PER_TRACK * repeat_count


_PRIMARY_SHIFTS = (0,)
_GEOMETRY_VARIANT_SLOT_CATEGORIES = frozenset({"Unknown", "Bad checksum", "Out of range"})


def _geometry_variant_slot_indices(context: _Phase1FrameDecodeContext, summary: _FrameErrorSummary) -> frozenset[int]:
    """Damaged primary slots that get ``--y0-jitter``/``--col-jitter`` geometry variants."""
    if len(context.y0_shifts) * len(context.col_shifts) <= 1:
        return frozenset()
    return frozenset(
        error.slot_index for error in summary.slot_errors if error.category in _GEOMETRY_VARIANT_SLOT_CATEGORIES
    )


def _decode_geometry_variants(
    context: _Phase1FrameDecodeContext,
    *,
    frame_number: int,
    gray: np.ndarray,
    primary_top: int,
    slot_indices: frozenset[int],
) -> tuple[tuple[DecodedBlock, ...], float, float]:
    """Decode the jittered geometries around the primary bbox, keeping only blocks of ``slot_indices``."""
    started = time.perf_counter()
    loaded_variants, _active_top = _build_loaded_variants(
        _LoadedVariantRequest(
            source=context.source,
            frame_number=frame_number,
            gray=gray,
            base_top=primary_top,
            geometry=context.geometry,
            col_shifts=context.col_shifts,
            y0_shifts=context.y0_shifts,
            anchor_xs=context.anchor_xs,
            is_binary_source=context.is_binary_source,
            refine_top_bbox=False,
            refine_bbox_top=context.decode_deps.refine_bbox_top,
        )
    )
    t_load = time.perf_counter() - started
    started = time.perf_counter()
    row_jitter = context.decode_options.row_jitter
    row_offsets = range(
        max(0, context.row_offset - row_jitter),
        min(16, context.row_offset + row_jitter) + 1,
    )
    blocks = [
        block
        for loaded in loaded_variants[1:]
        for row_offset in row_offsets
        for block in context.decode_deps.decode_frame_blocks(
            loaded, block_count=None, row_offset=row_offset, slot_indices=slot_indices
        )
    ]
    return tuple(blocks), t_load, time.perf_counter() - started


def _decode_single_track_frame(
    context: _Phase1FrameDecodeContext,
    frame_number: int,
    *,
    active_top: int,
    override_top: int | None,
) -> tuple[_Phase1DecodedFrame | None, int, int | None, float, float]:
    t_load = 0.0
    t_decode = 0.0
    source = context.source
    geometry = context.geometry
    decode_options = context.decode_options
    decode_deps = context.decode_deps

    t0 = time.perf_counter()
    gray = context.gray_frame_cache.get(frame_number)
    if gray is None:
        try:
            gray = source.load_gray(frame_number)
        except (ValueError, OSError):
            return None, active_top, override_top, t_load, t_decode
        context.gray_frame_cache[frame_number] = gray

    if override_top is not None:
        loaded_variants, active_top = _build_loaded_variants(
            _LoadedVariantRequest(
                source=source,
                frame_number=frame_number,
                gray=gray,
                base_top=override_top,
                geometry=geometry,
                col_shifts=_PRIMARY_SHIFTS,
                y0_shifts=_PRIMARY_SHIFTS,
                anchor_xs=context.anchor_xs,
                is_binary_source=context.is_binary_source,
                refine_top_bbox=False,
                refine_bbox_top=decode_deps.refine_bbox_top,
            )
        )
    else:
        loaded_variants, active_top = _build_loaded_variants(
            _LoadedVariantRequest(
                source=source,
                frame_number=frame_number,
                gray=gray,
                base_top=active_top,
                geometry=geometry,
                col_shifts=_PRIMARY_SHIFTS,
                y0_shifts=_PRIMARY_SHIFTS,
                anchor_xs=context.anchor_xs,
                is_binary_source=context.is_binary_source,
                refine_top_bbox=True,
                refine_bbox_top=decode_deps.refine_bbox_top,
            )
        )
    t_load += time.perf_counter() - t0

    t0 = time.perf_counter()
    primary_blocks, frame_blocks = _decode_variant_blocks(
        _VariantBlockDecodeRequest(
            loaded_variants=loaded_variants,
            row_offset=context.row_offset,
            row_jitter=decode_options.row_jitter,
            decode_frame_blocks=decode_deps.decode_frame_blocks,
        )
    )

    primary_valid = _count_valid_track_blocks(primary_blocks)

    if override_top is not None and primary_valid <= 1:
        locked_valid = primary_valid
        rescue = _try_rescue_locked_top(
            _LockedTopRescueRequest(
                source=source,
                frame_number=frame_number,
                gray=gray,
                geometry=geometry,
                active_top=active_top,
                primary_valid=primary_valid,
                col_shifts=_PRIMARY_SHIFTS,
                row_offset=context.row_offset,
                row_jitter=decode_options.row_jitter,
                anchor_xs=context.anchor_xs,
                is_binary_source=context.is_binary_source,
                decode_frame_blocks=decode_deps.decode_frame_blocks,
            )
        )
        t_load += rescue.t_load
        t_decode += rescue.t_decode
        if rescue.rescued:
            loaded_variants = rescue.loaded_variants or loaded_variants
            primary_blocks = rescue.primary_blocks or primary_blocks
            frame_blocks = rescue.frame_blocks or frame_blocks
            active_top = rescue.active_top
            override_top = rescue.override_top
            primary_valid = rescue.primary_valid
            if decode_options.very_verbose:
                print(
                    f"        [{source.label(frame_number)}] y0 nudge: "
                    f"locked y0={active_top - 1} -> {active_top} "
                    f"(blocks {locked_valid} -> {primary_valid})"
                )

    if primary_valid == 0:
        sweep = _sweep_primary_top(
            _TopSweepRequest(
                source=source,
                frame_number=frame_number,
                gray=gray,
                geometry=geometry,
                row_offset=context.row_offset,
                col_shifts=_PRIMARY_SHIFTS,
                y0_shifts=_PRIMARY_SHIFTS,
                anchor_xs=context.anchor_xs,
                is_binary_source=context.is_binary_source,
                decode_frame_blocks=decode_deps.decode_frame_blocks,
                refine_bbox_top=decode_deps.refine_bbox_top,
            )
        )
        if sweep.found:
            primary_blocks = sweep.primary_blocks
            loaded_variants = sweep.loaded_variants
            frame_blocks = sweep.frame_blocks
            active_top = sweep.active_top
            override_top = sweep.override_top
            if getattr(decode_options, "very_verbose", False) and sweep.override_top is not None:
                dy = sweep.override_top - geometry.top
                print(
                    f"        [{source.label(frame_number)}] y0 sweep: "
                    f"best y0={sweep.override_top} (dy={dy:+d} from bbox), "
                    f"blocks={_count_valid_track_blocks(primary_blocks)} -> locked for rest of chunk"
                )
        else:
            override_top = None

    tbc_loaded_variants, tbc_primary_blocks, tbc_frame_blocks, tbc_load, tbc_decode = _try_tbc_resample_primary(
        context,
        frame_number=frame_number,
        gray=gray,
        loaded_variants=loaded_variants,
        primary_blocks=primary_blocks,
        frame_blocks=frame_blocks,
    )
    t_load += tbc_load
    t_decode += tbc_decode
    if tbc_primary_blocks is not primary_blocks:
        loaded_variants = tbc_loaded_variants
        primary_blocks = tbc_primary_blocks
        frame_blocks = tbc_frame_blocks
        primary_valid = _count_valid_track_blocks(primary_blocks)

    primary_blocks, frame_blocks, phase_decode = _apply_slot_row_phase_rescue(
        context,
        frame_number=frame_number,
        gray=gray,
        primary_loaded=loaded_variants[0],
        primary_blocks=primary_blocks,
        frame_blocks=frame_blocks,
    )
    t_decode += phase_decode

    empty_slot_indices = decode_deps.empty_slot_indices_from_loaded(
        loaded_variants[0], len(primary_blocks), row_phase=context.row_offset
    )
    frame_error_summary = decode_deps.frame_error_summary_from_blocks(
        frame_number=frame_number,
        blocks=primary_blocks,
        empty_slot_indices=empty_slot_indices,
    )
    variant_slot_indices = _geometry_variant_slot_indices(context, frame_error_summary)
    if variant_slot_indices:
        variant_blocks, variant_load, variant_decode = _decode_geometry_variants(
            context,
            frame_number=frame_number,
            gray=gray,
            primary_top=loaded_variants[0].bbox[1],
            slot_indices=variant_slot_indices,
        )
        frame_blocks = tuple(frame_blocks) + variant_blocks
        t_load += variant_load
        t_decode += variant_decode
    stored_summary = frame_error_summary if frame_error_summary.has_errors() else None
    report = _FrameDecodeBlocks(
        frame_number=frame_number,
        start_index=0,
        blocks=primary_blocks,
        empty_slot_indices=empty_slot_indices if decode_options.capture_empty_slots else (),
        frame_top=active_top,
        slot_errors=frame_error_summary.slot_errors,
    )
    t_decode += time.perf_counter() - t0
    return (
        _Phase1DecodedFrame(
            report=report,
            frame_blocks=frame_blocks,
            frame_error_summary=stored_summary,
        ),
        active_top,
        override_top,
        t_load,
        t_decode,
    )


def _apply_slot_row_phase_rescue(
    context: _Phase1FrameDecodeContext,
    *,
    frame_number: int,
    gray: np.ndarray,
    primary_loaded: Any,
    primary_blocks: tuple[DecodedBlock, ...],
    frame_blocks: tuple[DecodedBlock, ...],
) -> tuple[tuple[DecodedBlock, ...], tuple[DecodedBlock, ...], float]:
    """Run ``_rescue_slot_row_phases`` around the primary bbox; returns ``(primary, frame_blocks, t_decode)``."""
    if context.decode_options.row_jitter != 0:
        # With --slot-phase-jitter the primary tuple already holds every trial phase.
        return primary_blocks, frame_blocks, 0.0

    def decode_shifted(delta: int) -> Sequence[DecodedBlock]:
        left, top, right, bottom = primary_loaded.bbox
        row_height = (bottom - top) / _constants.FRAME_HEIGHT
        shifted_top = top + round(delta * row_height)
        if shifted_top < 0 or shifted_top + (bottom - top) > gray.shape[0]:
            return ()
        shifted = context.source.build_loaded_frame(
            frame_number,
            gray,
            (left, shifted_top, right, shifted_top + (bottom - top)),
            anchor_xs=context.anchor_xs,
            already_binary=context.is_binary_source,
        )
        return context.decode_deps.decode_frame_blocks(shifted, block_count=None, row_offset=context.row_offset)

    started = time.perf_counter()
    phase_blocks, displaced_blocks = _rescue_slot_row_phases(primary_blocks, decode_shifted=decode_shifted)
    t_decode = time.perf_counter() - started
    if phase_blocks is primary_blocks:
        return primary_blocks, frame_blocks, t_decode
    if context.decode_options.very_verbose:
        rescued = sum(1 for new, old in zip(phase_blocks, primary_blocks, strict=True) if new is not old)
        print(f"        [{context.source.label(frame_number)}] slot row phase: {rescued} slot(s) re-read")
    return phase_blocks, phase_blocks + displaced_blocks + tuple(frame_blocks[len(primary_blocks) :]), t_decode


def _append_phase1_decoded_frames(
    decoded_frames: Sequence[_Phase1DecodedFrame],
    *,
    decoded_blocks: list[DecodedBlock],
    frame_reports: list[_FrameDecodeBlocks],
    frame_error_summaries: list[_FrameErrorSummary],
) -> None:
    for decoded_frame in decoded_frames:
        base_block_index = len(decoded_blocks)
        decoded_blocks.extend(decoded_frame.frame_blocks)
        frame_reports.append(
            _FrameDecodeBlocks(
                frame_number=decoded_frame.report.frame_number,
                start_index=base_block_index,
                blocks=decoded_frame.report.blocks,
                empty_slot_indices=decoded_frame.report.empty_slot_indices,
                frame_top=decoded_frame.report.frame_top,
                slot_errors=decoded_frame.report.slot_errors,
                tail_probe=decoded_frame.report.tail_probe,
            )
        )
        if decoded_frame.frame_error_summary is not None:
            frame_error_summaries.append(decoded_frame.frame_error_summary)


def _repeat_good_track_counts(
    decoded_frames: Sequence[_Phase1DecodedFrame],
    *,
    deps: _TrackDecodePhase1Deps,
) -> Counter[int]:
    repeat_blocks = tuple(block for decoded_frame in decoded_frames for block in decoded_frame.report.blocks)
    if not repeat_blocks:
        return Counter()

    assembled = deps.assemble_track_from_blocks(repeat_blocks, repair=False)
    sectors = deps.decode_track_sectors(assembled.raw_track)
    return Counter(
        sector.track_nr for sector in sectors if getattr(sector, "checksum_ok", False) and 0 <= sector.track_nr < 160
    )


def _track_good_track_counts(
    blocks: tuple[DecodedBlock, ...],
    *,
    block_selection: BlockSelectionMode,
    deps: _TrackDecodePhase1Deps,
) -> Counter[int]:
    if not blocks:
        return Counter()
    blocks = tuple(block for block in blocks if not any("block number" in action for action in block.repair_actions))
    if not blocks:
        return Counter()
    if block_selection == "vbss":
        assembled = deps.assemble_track_from_blocks(blocks, repair=False)
    else:
        assembled = deps.assemble_track_from_blocks(blocks, repair=False, block_selection=block_selection)
    sectors = deps.decode_track_sectors(assembled.raw_track)
    return Counter(
        sector.track_nr for sector in sectors if getattr(sector, "checksum_ok", False) and 0 <= sector.track_nr < 160
    )


def _sector_block_numbers(sector_nr: int) -> tuple[int, ...]:
    start = sector_nr * SECTOR_SIZE
    stop = start + SECTOR_SIZE
    first_block = start // BYTES_PER_BLOCK
    last_block = min(BLOCKS_PER_TRACK - 1, (stop - 1) // BYTES_PER_BLOCK)
    return tuple(range(first_block, last_block + 1))


def _selected_blocks_by_number(
    blocks: tuple[DecodedBlock, ...],
    assembled: object,
    *,
    block_selection: BlockSelectionMode,
    deps: _TrackDecodePhase1Deps,
) -> dict[int, DecodedBlock]:
    selected_map = getattr(assembled, "selected_blocks", None)
    if selected_map is not None:
        return dict(selected_map)
    if block_selection == "vbss":
        selected = deps.select_best_track_blocks(blocks)
    else:
        selected = deps.select_best_track_blocks(blocks, block_selection=block_selection)
    return {block.normalized_block_number: block for block in selected}


def _distinct_candidate_blocks(
    blocks: tuple[DecodedBlock, ...],
) -> tuple[DecodedBlock, ...]:
    seen: set[tuple[int, bytes]] = set()
    distinct: list[DecodedBlock] = []
    for block in blocks:
        block_number = block.normalized_block_number
        if not 0 <= block_number < BLOCKS_PER_TRACK:
            continue
        key = (block_number, block.normalized_data)
        if key in seen:
            continue
        seen.add(key)
        distinct.append(block)
    return tuple(distinct)


def _merge_extra_track_blocks(
    target: dict[int, list[DecodedBlock]],
    source: dict[int, tuple[DecodedBlock, ...]],
) -> None:
    for track_nr, blocks in source.items():
        target.setdefault(track_nr, []).extend(blocks)


def _extra_candidate_blocks_by_track_from_hybrid_candidates(
    candidate_results: Sequence[tuple[_TrackDecodeResult, int | None, object | None, int | None, Counter[int]]],
    *,
    block_selection: BlockSelectionMode,
    deps: _TrackDecodePhase1Deps,
    allowed_track_nrs: set[int] | None = None,
) -> dict[int, tuple[DecodedBlock, ...]]:
    extra_blocks_by_track_nr: dict[int, list[DecodedBlock]] = {}
    for (
        candidate_result,
        _candidate_override_top,
        _candidate_carry_frame,
        _candidate_next_track_start,
        candidate_good_track_counts,
    ) in candidate_results:
        track_nrs = set(candidate_good_track_counts)
        if candidate_result.detected_track_nr is not None:
            track_nrs.add(candidate_result.detected_track_nr)
        for track_nr in track_nrs:
            if allowed_track_nrs is not None and track_nr not in allowed_track_nrs:
                continue
            # A neighbouring window also holds frames of other tracks; only blocks that
            # are not from another track's pass may become candidates of this track.
            foreign = classify_frame_blocks(
                candidate_result.frame_reports,
                blocks=candidate_result.blocks,
                track_nr=track_nr,
            ).foreign
            own_blocks = tuple(
                block for block, is_foreign in zip(candidate_result.blocks, foreign, strict=True) if not is_foreign
            )
            extra_blocks_by_track_nr.setdefault(track_nr, []).extend(_distinct_candidate_blocks(own_blocks))
    return {track_nr: tuple(blocks) for track_nr, blocks in extra_blocks_by_track_nr.items()}


def _extra_track_candidates_from_phase1_candidate_results(
    candidate_results: Sequence[tuple[_TrackDecodeResult, int | None, object | None, int | None, Counter[int]]],
    *,
    selected_result: _TrackDecodeResult,
    requested_start: int,
    avoid_track_nrs: tuple[int, ...],
) -> tuple[_TrackDecodeResult, ...]:
    selected_candidate_key = (selected_result.detected_track_nr, selected_result.start_frame)
    majority_threshold = SECTORS_PER_TRACK // 2 + 1
    candidates_by_track_nr: dict[int, tuple[_TrackDecodeResult, tuple[int, ...]]] = {}
    for candidate_result, _override_top, _carry_frame, _next_start, good_track_counts in candidate_results:
        detected_track_nr = candidate_result.detected_track_nr
        candidate_key = (detected_track_nr, candidate_result.start_frame)
        if detected_track_nr is None or candidate_key == selected_candidate_key:
            continue
        if (
            good_track_counts[detected_track_nr] < majority_threshold
            and candidate_result.present_block_count < BLOCKS_PER_TRACK
        ):
            continue
        candidate_score = _phase1_window_score(
            candidate_result,
            good_track_counts,
            requested_start=requested_start,
            avoid_track_nrs=avoid_track_nrs,
        )
        previous = candidates_by_track_nr.get(detected_track_nr)
        if previous is None or candidate_score > previous[1]:
            candidates_by_track_nr[detected_track_nr] = (candidate_result, candidate_score)
    return tuple(candidate_result for _track_nr, (candidate_result, _score) in sorted(candidates_by_track_nr.items()))


def _frame_start_block_number(blocks: Sequence[DecodedBlock]) -> int | None:
    first_blocks = sorted(
        {
            int(block.normalized_block_number)
            for block in blocks
            if block.normalized_header_is_expected and 0 <= int(block.normalized_block_number) < BLOCKS_PER_TRACK
        }
    )
    if not first_blocks:
        return None
    return first_blocks[0]


def _dominant_repeat_track_nr(track_counts: Counter[int]) -> int | None:
    if not track_counts:
        return None
    most_common = track_counts.most_common(2)
    if len(most_common) > 1 and most_common[0][1] == most_common[1][1]:
        return None
    return most_common[0][0]


def _phase1_result_has_block_damage(result: _TrackDecodeResult, *, include_raw_bad: bool = False) -> bool:
    return (
        result.missing_block_count > 0
        or result.selected_bad_checksum > 0
        or (include_raw_bad and result.raw_bad_checksum > 0)
    )


def _phase1_all_sectors_ok(sectors: Sequence[object]) -> bool:
    return len(sectors) >= SECTORS_PER_TRACK and all(bool(getattr(sector, "checksum_ok", False)) for sector in sectors)


def _phase1_decoded_sectors_for_skip(
    result: _TrackDecodeResult,
    deps: _TrackDecodePhase1Deps,
) -> tuple[object, ...]:
    if result.sectors:
        return result.sectors
    if not result.raw_track:
        return ()
    sectors = tuple(deps.decode_track_sectors(result.raw_track))
    result.sectors = sectors
    return sectors


def _phase1_can_skip_window_candidates(
    base_result: _TrackDecodeResult,
    base_good_track_counts: Counter[int],
    *,
    deps: _TrackDecodePhase1Deps,
) -> bool:
    return (
        len(base_good_track_counts) <= 1
        and base_result.detected_track_nr is not None
        and _phase1_all_sectors_ok(_phase1_decoded_sectors_for_skip(base_result, deps))
    )


def _phase1_window_score(
    track_result: _TrackDecodeResult,
    good_track_counts: Counter[int],
    *,
    requested_start: int,
    avoid_track_nrs: tuple[int, ...] = (),
) -> tuple[int, ...]:
    dominant_good = max(good_track_counts.values(), default=0)
    duplicate_penalty = 2 if track_result.detected_track_nr in avoid_track_nrs else 0
    distinct_good = len(good_track_counts)
    total_good = sum(good_track_counts.values())
    return (
        dominant_good - duplicate_penalty,
        -distinct_good,
        total_good,
        track_result.present_block_count,
        -track_result.selected_bad_checksum,
        -abs(track_result.start_frame - requested_start),
        -track_result.raw_bad_checksum,
        len(track_result.frame_reports),
        -track_result.start_frame,
    )


def _is_tail_phase1_window(source: FrameSource, frame_number: int) -> bool:
    has_frame = getattr(source, "has_frame", None)
    if not callable(has_frame):
        return False
    try:
        return not has_frame(frame_number)
    except NotImplementedError:
        return False


def _phase1_candidate_starts(
    source: FrameSource,
    track_start: int,
    track_stride: int,
) -> tuple[int, ...]:
    """Neighbouring window starts (±1/±2 tracks) used by forced phase-1 window scan."""
    starts = [
        track_start - 2 * _constants.FRAMES_PER_TRACK,
        track_start - _constants.FRAMES_PER_TRACK,
        track_start + _constants.FRAMES_PER_TRACK,
        track_start + 2 * _constants.FRAMES_PER_TRACK,
    ]
    if _is_tail_phase1_window(source, track_start + track_stride):
        starts.append(track_start + 2 * _constants.FRAMES_PER_TRACK)
    return tuple(starts)


def _phase1_duplicate_fallback_starts(track_start: int) -> tuple[int, ...]:
    return (
        track_start + 2 * _constants.FRAMES_PER_TRACK,
        track_start + 3 * _constants.FRAMES_PER_TRACK,
    )


def _phase1_candidate_can_decode_without_backward_load(
    source: FrameSource,
    candidate_start: int,
    track_start: int,
    track_stride: int,
    gray_frame_cache: MutableMapping[int, np.ndarray],
) -> bool:
    if candidate_start >= track_start:
        return True
    first_frame = candidate_start
    if getattr(source, "scan_mode", None) == "i" and candidate_start > 0:
        first_frame -= 1
    last_backward_frame = min(candidate_start + track_stride, track_start)
    return all(frame_number in gray_frame_cache for frame_number in range(first_frame, last_backward_frame))


def _decode_phase1_repeat_frames(
    repeat_start: int,
    *,
    context: _Phase1FrameDecodeContext,
    active_top: int,
    override_top: int | None,
    buffered_frame: _Phase1DecodedFrame | None,
    anchor_track_nr: int | None,
    frame_decode_cache: _FrameDecodeCache,
    deps: _TrackDecodePhase1Deps,
) -> tuple[tuple[_Phase1DecodedFrame, ...], _Phase1DecodedFrame | None, int, int | None, float, float]:
    repeat_frames: list[_Phase1DecodedFrame] = []
    t_load = 0.0
    t_decode = 0.0
    next_track_frame: _Phase1DecodedFrame | None = None

    for frame_number in range(repeat_start, repeat_start + _constants.FRAMES_PER_TRACK):
        if buffered_frame is not None and buffered_frame.report.frame_number == frame_number:
            decoded_frame = buffered_frame
            buffered_frame = None
        else:
            cache_key = (frame_number, active_top, override_top)
            cached = frame_decode_cache.get(cache_key)
            if cached is None:
                decoded_frame, active_top, override_top, frame_load, frame_decode = _decode_single_track_frame(
                    context,
                    frame_number,
                    active_top=active_top,
                    override_top=override_top,
                )
                frame_decode_cache[cache_key] = (decoded_frame, active_top, override_top)
                t_load += frame_load
                t_decode += frame_decode
            else:
                decoded_frame, active_top, override_top = cached

        if decoded_frame is None:
            continue

        repeat_frames.append(decoded_frame)
        if anchor_track_nr is None or len(repeat_frames) < 4:
            continue

        repeat_track_counts = _repeat_good_track_counts(repeat_frames, deps=deps)
        if repeat_track_counts.get(anchor_track_nr, 0) <= 0:
            continue
        # Only treat a non-anchor track_nr as the real next-track boundary when it has
        # a meaningful presence (more than one good sector). A single stray CRC-OK
        # block bleeding in from a neighbour would otherwise cut the track early,
        # smearing one physical track across two task slots and drifting every
        # subsequent track start (losing whole tracks at the tail).
        if not any(track_nr != anchor_track_nr and count >= 2 for track_nr, count in repeat_track_counts.items()):
            continue

        next_track_frame = decoded_frame
        repeat_frames.pop()
        break

    return tuple(repeat_frames), next_track_frame, active_top, override_top, t_load, t_decode


def _build_phase1_decode_context(
    source: FrameSource,
    *,
    config: _TrackDecodePhase1Config,
    carry_override_top: int | None,
    gray_frame_cache: MutableMapping[int, np.ndarray] | None = None,
) -> tuple[_Phase1FrameDecodeContext, int | None]:
    decode_options = _TrackBlockDecodeOptions(
        capture_frame_blocks=True,
        capture_empty_slots=True,
        row_jitter=config.row_jitter,
        y0_jitter=config.y0_jitter,
        col_jitter=config.col_jitter,
        verbose=config.verbose or config.very_verbose,
        very_verbose=config.very_verbose,
        initial_override_top=carry_override_top,
    )
    decode_deps = _TrackBlockDecodeDeps(
        decode_frame_blocks=decode_frame_blocks,
        refine_bbox_top=refine_bbox_top_to_first_white_row,
        empty_slot_indices_from_loaded=_empty_slot_indices_from_loaded,
        frame_error_summary_from_blocks=_frame_error_summary_from_blocks,
    )
    col_shifts = (
        tuple(range(0, decode_options.col_jitter + 1)) + tuple(range(-1, -decode_options.col_jitter - 1, -1))
        if decode_options.col_jitter > 0
        else (0,)
    )
    y0_shifts = (
        tuple(range(0, decode_options.y0_jitter + 1)) + tuple(range(-1, -decode_options.y0_jitter - 1, -1))
        if decode_options.y0_jitter > 0
        else (0,)
    )
    return (
        _Phase1FrameDecodeContext(
            source=source,
            geometry=_TrackBlockDecodeGeometry(*config.bbox),
            row_offset=config.row_offset,
            decode_options=decode_options,
            decode_deps=decode_deps,
            col_shifts=col_shifts,
            y0_shifts=y0_shifts,
            anchor_xs=getattr(source, "sync_anchor_xs", None),
            is_binary_source=bool(getattr(source, "supports_time_range", False)),
            gray_frame_cache=gray_frame_cache if gray_frame_cache is not None else {},
        ),
        carry_override_top,
    )


def _finalize_phase1_track_result(
    *,
    track_index: int,
    track_start: int,
    decoded_blocks: list[DecodedBlock],
    frame_reports: list[_FrameDecodeBlocks],
    track_frame_error_summaries: list[_FrameErrorSummary],
    config: _TrackDecodePhase1Config,
    deps: _TrackDecodePhase1Deps,
    t_load: float,
    t_decode: float,
) -> _TrackDecodeResult:
    trimmed_frame_reports = deps.trim_trailing_non_data_frame_reports(tuple(frame_reports))
    if len(trimmed_frame_reports) < len(frame_reports):
        if trimmed_frame_reports:
            cutoff = frame_reports[len(trimmed_frame_reports)].start_index
            decoded_blocks = decoded_blocks[:cutoff]
            kept_frame_numbers = {frame_report.frame_number for frame_report in trimmed_frame_reports}
            track_frame_error_summaries = [
                summary for summary in track_frame_error_summaries if summary.frame_number in kept_frame_numbers
            ]
        else:
            decoded_blocks = []
            track_frame_error_summaries = []

    blocks_tuple, trimmed_frame_reports, repaired_frame_error_summaries = deps.repair_track_frame_blocks(
        tuple(decoded_blocks),
        trimmed_frame_reports,
    )
    blocks_tuple = deps.augment_blocks_with_out_of_range_repair_candidates(blocks_tuple, trimmed_frame_reports)
    track_frame_error_summaries = list(repaired_frame_error_summaries)
    present_block_nrs = {
        block.normalized_block_number for block in blocks_tuple if 0 <= block.normalized_block_number < BLOCKS_PER_TRACK
    }
    present_count = len(present_block_nrs)
    missing_count = BLOCKS_PER_TRACK - present_count

    detected_track_nr: int | None = None
    raw_track = b""
    if present_count > 0:
        if config.block_selection == "vbss":
            assembled = deps.assemble_track_from_blocks(blocks_tuple, repair=False)
        else:
            assembled = deps.assemble_track_from_blocks(
                blocks_tuple, repair=False, block_selection=config.block_selection
            )
        raw_track = assembled.raw_track
        selected_map = getattr(assembled, "selected_blocks", None)
        if selected_map is None:
            if config.block_selection == "vbss":
                selected = deps.select_best_track_blocks(blocks_tuple)
            else:
                selected = deps.select_best_track_blocks(blocks_tuple, block_selection=config.block_selection)
        else:
            selected = tuple(selected_map[index] for index in sorted(selected_map))
        selected_bad_checksum = sum(1 for block in selected if not block.normalized_checksum_matches)
        raw_bad_checksum = deps.count_raw_bad_selected_blocks(blocks_tuple, selected)
        selected_sum_checksum = sum(1 for block in selected if deps.checksum_match_kind(block) == "sum")
        selected_crc8_checksum = sum(1 for block in selected if deps.checksum_match_kind(block) == "crc8")
        detected_track_nr = deps.detect_track_nr_from_raw(assembled.raw_track)
    else:
        selected_bad_checksum = 0
        raw_bad_checksum = 0
        selected_sum_checksum = 0
        selected_crc8_checksum = 0

    return _TrackDecodeResult(
        track_index=track_index,
        start_frame=track_start,
        sectors=(),
        raw_track=raw_track,
        blocks=blocks_tuple,
        present_block_count=present_count,
        missing_block_count=missing_count,
        selected_bad_checksum=selected_bad_checksum,
        raw_bad_checksum=raw_bad_checksum,
        selected_sum_checksum=selected_sum_checksum,
        selected_crc8_checksum=selected_crc8_checksum,
        repair_report=None,
        dos_crc_repair_report=None,
        detected_track_nr=detected_track_nr,
        frame_reports=trimmed_frame_reports,
        t_load=t_load,
        t_decode=t_decode,
        t_assemble=0.0,
        t_sectors=0.0,
        frame_error_summaries=tuple(track_frame_error_summaries),
    )


def _decode_phase1_track_by_chunks(
    source: FrameSource,
    track_index: int,
    track_start: int,
    *,
    carry_override_top: int | None,
    config: _TrackDecodePhase1Config,
    deps: _TrackDecodePhase1Deps,
) -> tuple[_TrackDecodeResult, int | None, object | None, int | None]:
    track_stride = _phase1_track_stride(source)
    decoded_blocks: list[DecodedBlock] = []
    frame_reports: list[_FrameDecodeBlocks] = []
    track_frame_error_summaries: list[_FrameErrorSummary] = []
    t_load = 0.0
    t_decode = 0.0
    chunk_override_top = carry_override_top

    for repeat_start in range(track_start, track_start + track_stride, _constants.FRAMES_PER_TRACK):
        deps.raise_if_cancelled(stage="disk decode", frame_number=repeat_start)
        chunk_blocks, chunk_reports, chunk_frame_errors, chunk_load, chunk_decode, chunk_override_top = (
            deps.decode_track_blocks_from_frames(
                source=source,
                start_frame=repeat_start,
                frames=_constants.FRAMES_PER_TRACK,
                bbox=config.bbox,
                row_offset=config.row_offset,
                options=_TrackBlockDecodeOptions(
                    capture_frame_blocks=True,
                    capture_empty_slots=True,
                    row_jitter=config.row_jitter,
                    y0_jitter=config.y0_jitter,
                    col_jitter=config.col_jitter,
                    verbose=config.verbose or config.very_verbose,
                    very_verbose=config.very_verbose,
                    initial_override_top=chunk_override_top,
                ),
            )
        )
        base_block_index = len(decoded_blocks)
        decoded_blocks.extend(chunk_blocks)
        frame_reports.extend(
            _FrameDecodeBlocks(
                frame_number=report.frame_number,
                start_index=base_block_index + report.start_index,
                blocks=report.blocks,
                empty_slot_indices=report.empty_slot_indices,
                frame_top=report.frame_top,
                slot_errors=report.slot_errors,
                tail_probe=report.tail_probe,
            )
            for report in chunk_reports
        )
        track_frame_error_summaries.extend(chunk_frame_errors)
        t_load += chunk_load
        t_decode += chunk_decode

        if not config.skip_redundant_repeats:
            continue
        present_block_nrs = {
            block.normalized_block_number
            for block in decoded_blocks
            if block.normalized_checksum_matches and 0 <= block.normalized_block_number < BLOCKS_PER_TRACK
        }
        if len(present_block_nrs) == BLOCKS_PER_TRACK:
            break

    if getattr(source, "scan_mode", None) == "i" and track_index == 0 and frame_reports and track_start > 0:
        context, _context_override_top = _build_phase1_decode_context(
            source,
            config=config,
            carry_override_top=chunk_override_top,
            gray_frame_cache={},
        )
        first_report = frame_reports[0]
        first_top = first_report.frame_top if first_report.frame_top is not None else context.geometry.top
        leading_frame, _active_top, _override_top, leading_load, leading_decode = _decode_single_track_frame(
            context,
            track_start - 1,
            active_top=first_top,
            override_top=first_top,
        )
        t_load += leading_load
        t_decode += leading_decode
        if (
            leading_frame is not None
            and first_report.frame_number == track_start
            and first_report.frame_number % 2 == 1
        ):
            _prepend_phase1_decoded_frame(
                leading_frame,
                decoded_blocks=decoded_blocks,
                frame_reports=frame_reports,
                track_frame_error_summaries=track_frame_error_summaries,
            )

    track_result = _finalize_phase1_track_result(
        track_index=track_index,
        track_start=track_start,
        decoded_blocks=decoded_blocks,
        frame_reports=frame_reports,
        track_frame_error_summaries=track_frame_error_summaries,
        config=config,
        deps=deps,
        t_load=t_load,
        t_decode=t_decode,
    )
    return track_result, chunk_override_top, None, None


def _build_loaded_variants(request: _LoadedVariantRequest) -> tuple[list[Any], int]:
    geometry = request.geometry
    if request.refine_top_bbox:
        seed_top = max(0, request.base_top - 1)
        base_bbox = request.refine_bbox_top(
            request.gray,
            (geometry.left, seed_top, geometry.right, seed_top + geometry.bbox_height),
            already_binary=request.is_binary_source,
        )
        resolved_top = base_bbox[1]
    else:
        resolved_top = request.base_top

    variant_bboxes: list[tuple[int, int, int, int]] = []
    for dy in request.y0_shifts:
        variant_top = resolved_top + dy
        if variant_top < 0 or variant_top + geometry.bbox_height > request.gray.shape[0]:
            continue
        for dx in request.col_shifts:
            if geometry.left + dx < 0 or geometry.right + dx > request.gray.shape[1]:
                continue
            variant_bboxes.append(
                (
                    geometry.left + dx,
                    variant_top,
                    geometry.right + dx,
                    variant_top + geometry.bbox_height,
                )
            )
    if not variant_bboxes:
        variant_bboxes.append((geometry.left, resolved_top, geometry.right, resolved_top + geometry.bbox_height))

    loaded_variants = [
        request.source.build_loaded_frame(
            request.frame_number,
            request.gray,
            variant_bbox,
            anchor_xs=request.anchor_xs,
            already_binary=request.is_binary_source,
        )
        for variant_bbox in variant_bboxes
    ]
    return loaded_variants, resolved_top


def _decode_variant_blocks(
    request: _VariantBlockDecodeRequest,
) -> tuple[tuple[DecodedBlock, ...], tuple[DecodedBlock, ...]]:
    if request.row_jitter > 0:
        trial_offsets = range(
            max(0, request.row_offset - request.row_jitter),
            min(16, request.row_offset + request.row_jitter) + 1,
        )
        primary_blocks = tuple(
            block
            for trial in trial_offsets
            for block in request.decode_frame_blocks(
                request.loaded_variants[0],
                block_count=None,
                row_offset=trial,
            )
        )
        frame_blocks = primary_blocks + tuple(
            block
            for loaded in request.loaded_variants[1:]
            for trial in trial_offsets
            for block in request.decode_frame_blocks(loaded, block_count=None, row_offset=trial)
        )
        return primary_blocks, frame_blocks

    primary_blocks = tuple(
        request.decode_frame_blocks(request.loaded_variants[0], block_count=None, row_offset=request.row_offset)
    )
    frame_blocks = primary_blocks + tuple(
        block
        for loaded in request.loaded_variants[1:]
        for block in request.decode_frame_blocks(loaded, block_count=None, row_offset=request.row_offset)
    )
    return primary_blocks, frame_blocks


def _try_rescue_locked_top(request: _LockedTopRescueRequest) -> _LockedTopRescueResult:
    rescue_top = request.active_top + 1
    if rescue_top + request.geometry.bbox_height > request.gray.shape[0]:
        return _LockedTopRescueResult(
            loaded_variants=None,
            primary_blocks=None,
            frame_blocks=None,
            active_top=request.active_top,
            override_top=None,
            primary_valid=request.primary_valid,
            t_load=0.0,
            t_decode=0.0,
            rescued=False,
        )

    t_load_start = time.perf_counter()
    rescue_bboxes = [
        (
            request.geometry.left + dx,
            rescue_top,
            request.geometry.right + dx,
            rescue_top + request.geometry.bbox_height,
        )
        for dx in request.col_shifts
    ]
    rescue_loaded_variants = [
        request.source.build_loaded_frame(
            request.frame_number,
            request.gray,
            rescue_bbox,
            anchor_xs=request.anchor_xs,
            already_binary=request.is_binary_source,
        )
        for rescue_bbox in rescue_bboxes
    ]
    t_load = time.perf_counter() - t_load_start

    t_decode_start = time.perf_counter()
    rescue_primary_blocks, rescue_frame_blocks = _decode_variant_blocks(
        _VariantBlockDecodeRequest(
            loaded_variants=rescue_loaded_variants,
            row_offset=request.row_offset,
            row_jitter=request.row_jitter,
            decode_frame_blocks=request.decode_frame_blocks,
        )
    )
    t_decode = time.perf_counter() - t_decode_start
    rescue_valid = _count_valid_track_blocks(rescue_primary_blocks)
    if rescue_valid <= request.primary_valid:
        return _LockedTopRescueResult(
            loaded_variants=None,
            primary_blocks=None,
            frame_blocks=None,
            active_top=request.active_top,
            override_top=None,
            primary_valid=request.primary_valid,
            t_load=t_load,
            t_decode=t_decode,
            rescued=False,
        )

    return _LockedTopRescueResult(
        loaded_variants=rescue_loaded_variants,
        primary_blocks=rescue_primary_blocks,
        frame_blocks=rescue_frame_blocks,
        active_top=rescue_top,
        override_top=rescue_top,
        primary_valid=rescue_valid,
        t_load=t_load,
        t_decode=t_decode,
        rescued=True,
    )


def _try_tbc_resample_primary(
    context: _Phase1FrameDecodeContext,
    *,
    frame_number: int,
    gray: np.ndarray,
    loaded_variants: list[Any],
    primary_blocks: tuple[DecodedBlock, ...],
    frame_blocks: tuple[DecodedBlock, ...],
) -> tuple[list[Any], tuple[DecodedBlock, ...], tuple[DecodedBlock, ...], float, float]:
    if not bool(getattr(context.source, "tbc_enabled", False)):
        return loaded_variants, primary_blocks, frame_blocks, 0.0, 0.0
    tbc_slot_indices = _tbc_candidate_slot_indices(primary_blocks)
    if context.anchor_xs is None or not loaded_variants or not tbc_slot_indices:
        return loaded_variants, primary_blocks, frame_blocks, 0.0, 0.0

    t_load_start = time.perf_counter()
    tbc_loaded = context.source.build_loaded_frame(
        frame_number,
        gray,
        loaded_variants[0].bbox,
        anchor_xs=context.anchor_xs,
        already_binary=context.is_binary_source,
        tbc=True,
        tbc_slot_indices=tbc_slot_indices,
    )
    t_load = time.perf_counter() - t_load_start

    t_decode_start = time.perf_counter()
    tbc_primary_blocks, _tbc_frame_blocks = _decode_variant_blocks(
        _VariantBlockDecodeRequest(
            loaded_variants=[tbc_loaded],
            row_offset=context.row_offset,
            row_jitter=context.decode_options.row_jitter,
            decode_frame_blocks=context.decode_deps.decode_frame_blocks,
        )
    )
    t_decode = time.perf_counter() - t_decode_start
    primary_quality = _track_block_quality_key(primary_blocks)
    tbc_quality = _track_block_quality_key(tbc_primary_blocks)
    if tbc_quality[0] <= primary_quality[0] or tbc_quality <= primary_quality:
        return loaded_variants, primary_blocks, frame_blocks, t_load, t_decode

    return (
        [tbc_loaded, *loaded_variants[1:]],
        tbc_primary_blocks,
        tbc_primary_blocks + frame_blocks[len(primary_blocks) :],
        t_load,
        t_decode,
    )


def _sweep_primary_top(request: _TopSweepRequest) -> _TopSweepResult:
    slot_h = max(8, int(round(17.0 * request.gray.shape[0] / float(_constants.FRAME_HEIGHT))))
    best_sw_blocks: tuple[DecodedBlock, ...] | None = None
    best_sw_top = request.geometry.top
    best_sw_count = 0
    for direction in (-1, +1):
        prev_sw = 0
        start_sw = 0 if direction == -1 else 1
        for step in range(start_sw, slot_h + 1):
            sw_top = request.geometry.top + direction * step
            if sw_top < 0 or sw_top + request.geometry.bbox_height > request.gray.shape[0]:
                break
            sw_bbox = (
                request.geometry.left,
                sw_top,
                request.geometry.right,
                sw_top + request.geometry.bbox_height,
            )
            sw_loaded = request.source.build_loaded_frame(
                request.frame_number,
                request.gray,
                sw_bbox,
                anchor_xs=request.anchor_xs,
                already_binary=request.is_binary_source,
            )
            sw_blocks = tuple(request.decode_frame_blocks(sw_loaded, block_count=None, row_offset=request.row_offset))
            sw_count = _count_valid_track_blocks(sw_blocks)
            if sw_count > best_sw_count:
                best_sw_blocks = sw_blocks
                best_sw_top = sw_top
                best_sw_count = sw_count
            if best_sw_count >= _constants.BLOCKS_PER_FRAME:
                break
            if prev_sw > 0 and sw_count < prev_sw:
                break
            prev_sw = sw_count
        if best_sw_count >= _constants.BLOCKS_PER_FRAME:
            break

    if best_sw_blocks is None or best_sw_count == 0:
        return _TopSweepResult(
            loaded_variants=[],
            primary_blocks=(),
            frame_blocks=(),
            active_top=request.geometry.top,
            override_top=None,
            found=False,
        )

    loaded_variants, active_top = _build_loaded_variants(
        _LoadedVariantRequest(
            source=request.source,
            frame_number=request.frame_number,
            gray=request.gray,
            base_top=best_sw_top,
            geometry=request.geometry,
            col_shifts=request.col_shifts,
            y0_shifts=request.y0_shifts,
            anchor_xs=request.anchor_xs,
            is_binary_source=request.is_binary_source,
            refine_top_bbox=False,
            refine_bbox_top=request.refine_bbox_top,
        )
    )
    frame_blocks = best_sw_blocks + tuple(
        block
        for loaded in loaded_variants[1:]
        for block in request.decode_frame_blocks(loaded, block_count=None, row_offset=request.row_offset)
    )
    return _TopSweepResult(
        loaded_variants=loaded_variants,
        primary_blocks=best_sw_blocks,
        frame_blocks=frame_blocks,
        active_top=active_top,
        override_top=best_sw_top,
        found=True,
    )


def _decode_phase1_track_window(
    source: FrameSource,
    track_index: int,
    track_start: int,
    *,
    carry_override_top: int | None = None,
    carry_decoded_frame: object | None = None,
    config: _TrackDecodePhase1Config,
    deps: _TrackDecodePhase1Deps,
    frame_decode_cache: _FrameDecodeCache | None = None,
    gray_frame_cache: MutableMapping[int, np.ndarray] | None = None,
) -> tuple[_TrackDecodeResult, int | None, object | None, int | None]:
    track_stride = _phase1_track_stride(source)
    decoded_blocks: list[DecodedBlock] = []
    frame_reports: list[_FrameDecodeBlocks] = []
    track_frame_error_summaries: list[_FrameErrorSummary] = []
    t_load = 0.0
    t_decode = 0.0

    context, chunk_override_top = _build_phase1_decode_context(
        source,
        config=config,
        carry_override_top=carry_override_top,
        gray_frame_cache=gray_frame_cache,
    )
    active_top = context.geometry.top
    buffered_frame = carry_decoded_frame if isinstance(carry_decoded_frame, _Phase1DecodedFrame) else None
    anchor_track_nr: int | None = None
    aggregate_track_counts: Counter[int] = Counter()
    next_track_frame: _Phase1DecodedFrame | None = None
    if frame_decode_cache is None:
        frame_decode_cache = {}

    for repeat_start in range(track_start, track_start + track_stride, _constants.FRAMES_PER_TRACK):
        deps.raise_if_cancelled(stage="disk decode", frame_number=repeat_start)
        repeat_frames, next_track_frame, active_top, chunk_override_top, repeat_load, repeat_decode = (
            _decode_phase1_repeat_frames(
                repeat_start,
                context=context,
                active_top=active_top,
                override_top=chunk_override_top,
                buffered_frame=buffered_frame,
                anchor_track_nr=anchor_track_nr,
                frame_decode_cache=frame_decode_cache,
                deps=deps,
            )
        )
        buffered_frame = None
        t_load += repeat_load
        t_decode += repeat_decode

        _append_phase1_decoded_frames(
            repeat_frames,
            decoded_blocks=decoded_blocks,
            frame_reports=frame_reports,
            frame_error_summaries=track_frame_error_summaries,
        )
        repeat_track_counts = _repeat_good_track_counts(repeat_frames, deps=deps)
        aggregate_track_counts.update(repeat_track_counts)
        dominant_track_nr = _dominant_repeat_track_nr(aggregate_track_counts)
        if dominant_track_nr is not None:
            anchor_track_nr = dominant_track_nr

        if next_track_frame is not None:
            break

        if config.skip_redundant_repeats:
            present_block_nrs = {
                block.normalized_block_number
                for block in decoded_blocks
                if block.normalized_checksum_matches and 0 <= block.normalized_block_number < BLOCKS_PER_TRACK
            }
            if len(present_block_nrs) == BLOCKS_PER_TRACK:
                break

    leading_load, leading_decode = _maybe_prepend_interlaced_leading_frame(
        track_start,
        prepend_boundary_frame=track_index == 0,
        context=context,
        decoded_blocks=decoded_blocks,
        frame_reports=frame_reports,
        track_frame_error_summaries=track_frame_error_summaries,
    )
    t_load += leading_load
    t_decode += leading_decode

    track_result = _finalize_phase1_track_result(
        track_index=track_index,
        track_start=track_start,
        decoded_blocks=decoded_blocks,
        frame_reports=frame_reports,
        track_frame_error_summaries=track_frame_error_summaries,
        config=config,
        deps=deps,
        t_load=t_load,
        t_decode=t_decode,
    )
    if next_track_frame is not None:
        # Sharp boundary detected: the next track's data already appeared, so hand
        # the exact frame back as both the carry frame and the next start.
        next_track_start: int | None = next_track_frame.report.frame_number
    else:
        # No boundary fired within the window. Advance by the rigid nominal stride
        # from THIS track's start rather than "last decoded frame + 1": a track that
        # happened to decode a couple frames short (dropout / missing field) must not
        # pull every subsequent track start backwards, or the cumulative drift loses
        # whole tracks at the tail (e.g. T79.1).
        next_track_start = track_start + track_stride
    return track_result, chunk_override_top, next_track_frame, next_track_start


def _should_prepend_interlaced_leading_frame(
    source: FrameSource,
    track_start: int,
    current_blocks: Sequence[DecodedBlock],
    leading_blocks: Sequence[DecodedBlock],
) -> bool:
    if getattr(source, "scan_mode", None) != "i" or track_start <= 0:
        return False

    current_start = _frame_start_block_number(current_blocks)
    if current_start is None or current_start < (_constants.BLOCKS_PER_FRAME // 2):
        return False

    return _frame_start_block_number(leading_blocks) == 0


def _prepend_phase1_decoded_frame(
    decoded_frame: _Phase1DecodedFrame,
    *,
    decoded_blocks: list[DecodedBlock],
    frame_reports: list[_FrameDecodeBlocks],
    track_frame_error_summaries: list[_FrameErrorSummary],
) -> None:
    prepend_count = len(decoded_frame.frame_blocks)
    decoded_blocks[:0] = decoded_frame.frame_blocks
    updated_reports = [
        _FrameDecodeBlocks(
            frame_number=decoded_frame.report.frame_number,
            start_index=0,
            blocks=decoded_frame.report.blocks,
            empty_slot_indices=decoded_frame.report.empty_slot_indices,
            frame_top=decoded_frame.report.frame_top,
            slot_errors=decoded_frame.report.slot_errors,
            tail_probe=decoded_frame.report.tail_probe,
        )
    ]
    updated_reports.extend(
        _FrameDecodeBlocks(
            frame_number=report.frame_number,
            start_index=report.start_index + prepend_count,
            blocks=report.blocks,
            empty_slot_indices=report.empty_slot_indices,
            frame_top=report.frame_top,
            slot_errors=report.slot_errors,
            tail_probe=report.tail_probe,
        )
        for report in frame_reports
    )
    frame_reports[:] = updated_reports
    if decoded_frame.frame_error_summary is not None:
        track_frame_error_summaries.insert(0, decoded_frame.frame_error_summary)


def _maybe_prepend_interlaced_leading_frame(
    track_start: int,
    *,
    prepend_boundary_frame: bool,
    context: _Phase1FrameDecodeContext,
    decoded_blocks: list[DecodedBlock],
    frame_reports: list[_FrameDecodeBlocks],
    track_frame_error_summaries: list[_FrameErrorSummary],
) -> tuple[float, float]:
    if not frame_reports or track_start <= 0:
        return 0.0, 0.0

    first_report = frame_reports[0]
    first_top = first_report.frame_top if first_report.frame_top is not None else context.geometry.top
    leading_frame, _active_top, _override_top, t_load, t_decode = _decode_single_track_frame(
        context,
        track_start - 1,
        active_top=first_top,
        override_top=first_top,
    )
    if leading_frame is None:
        return t_load, t_decode

    if prepend_boundary_frame and first_report.frame_number == track_start and first_report.frame_number % 2 == 1:
        _prepend_phase1_decoded_frame(
            leading_frame,
            decoded_blocks=decoded_blocks,
            frame_reports=frame_reports,
            track_frame_error_summaries=track_frame_error_summaries,
        )
        return t_load, t_decode

    if not _should_prepend_interlaced_leading_frame(
        context.source,
        track_start,
        first_report.blocks,
        leading_frame.report.blocks,
    ):
        return t_load, t_decode

    _prepend_phase1_decoded_frame(
        leading_frame,
        decoded_blocks=decoded_blocks,
        frame_reports=frame_reports,
        track_frame_error_summaries=track_frame_error_summaries,
    )
    return t_load, t_decode


def _phase1_result_is_short(track_result: _TrackDecodeResult, *, track_stride: int) -> bool:
    return len(track_result.frame_reports) < track_stride


def _decode_phase1_track(
    source: FrameSource,
    track_index: int,
    track_start: int,
    *,
    carry_override_top: int | None = None,
    carry_decoded_frame: object | None = None,
    frame_decode_cache: _FrameDecodeCache | None = None,
    gray_frame_cache: MutableMapping[int, np.ndarray] | None = None,
    config: _TrackDecodePhase1Config,
    deps: _TrackDecodePhase1Deps,
) -> tuple[_TrackDecodeResult, int | None, object | None, int | None]:
    """Decode one track through the fast chunk path unless sharp window scan is forced.

    The forced window path can harvest per-block neighbour candidates for damaged
    tracks while keeping the base window's position and handoff. The default
    path keeps normal e2e runs on the cheaper chunk decoder.
    """
    track_stride = _phase1_track_stride(source)
    if not config.force_phase1_window_scan:
        fast_result, fast_override_top, fast_carry_frame, fast_next_track_start = _decode_phase1_track_by_chunks(
            source,
            track_index,
            track_start,
            carry_override_top=carry_override_top,
            config=config,
            deps=deps,
        )

        if fast_next_track_start is None and bool(getattr(source, "supports_time_range", False)):
            fast_next_track_start = track_start + track_stride
        return fast_result, fast_override_top, fast_carry_frame, fast_next_track_start

    gray_frame_cache = {} if gray_frame_cache is None else gray_frame_cache
    resolved_cache: _FrameDecodeCache = {} if frame_decode_cache is None else frame_decode_cache
    base_result, base_override_top, base_carry_frame, base_next_track_start = _decode_phase1_track_window(
        source,
        track_index,
        track_start,
        carry_override_top=carry_override_top,
        carry_decoded_frame=carry_decoded_frame,
        config=config,
        deps=deps,
        frame_decode_cache=resolved_cache,
        gray_frame_cache=gray_frame_cache,
    )

    base_good_track_counts = _track_good_track_counts(
        base_result.blocks,
        block_selection=config.block_selection,
        deps=deps,
    )
    base_detected_track_nr = base_result.detected_track_nr
    base_good_sector_count = (
        base_good_track_counts.get(base_detected_track_nr, 0) if base_detected_track_nr is not None else 0
    )
    base_sectors_ok = _phase1_all_sectors_ok(_phase1_decoded_sectors_for_skip(base_result, deps))
    should_harvest_same_track_extras = base_detected_track_nr is not None and (
        _phase1_result_has_block_damage(base_result)
        or base_good_sector_count < SECTORS_PER_TRACK
        or not base_sectors_ok
    )
    should_scan_neighbours = bool(base_result.frame_reports) and not _phase1_can_skip_window_candidates(
        base_result,
        base_good_track_counts,
        deps=deps,
    )
    if not should_scan_neighbours:
        if base_next_track_start is None:
            base_next_track_start = track_start + track_stride
        return base_result, base_override_top, base_carry_frame, base_next_track_start

    candidate_results: list[tuple[_TrackDecodeResult, int | None, object | None, int | None, Counter[int]]] = [
        (base_result, base_override_top, base_carry_frame, base_next_track_start, base_good_track_counts)
    ]
    has_frame = getattr(source, "has_frame", None)
    reset_top_candidate_starts = (
        (track_start,)
        if carry_override_top is not None
        and (not base_sectors_ok or base_result.present_block_count < BLOCKS_PER_TRACK)
        else ()
    )
    seen_candidate_starts = set() if reset_top_candidate_starts else {track_start}

    for candidate_start in (*reset_top_candidate_starts, *_phase1_candidate_starts(source, track_start, track_stride)):
        if candidate_start < 0 or candidate_start in seen_candidate_starts:
            continue
        if not _phase1_candidate_can_decode_without_backward_load(
            source,
            candidate_start,
            track_start,
            track_stride,
            gray_frame_cache,
        ):
            continue
        if callable(has_frame):
            try:
                if not has_frame(candidate_start):
                    continue
            except NotImplementedError:
                pass
        seen_candidate_starts.add(candidate_start)
        candidate_result, _c_override, _c_frame, _c_next = _decode_phase1_track_window(
            source,
            track_index,
            candidate_start,
            carry_override_top=None,
            carry_decoded_frame=None,
            config=config,
            deps=deps,
            frame_decode_cache=resolved_cache,
            gray_frame_cache=gray_frame_cache,
        )
        candidate_good_track_counts = _track_good_track_counts(
            candidate_result.blocks,
            block_selection=config.block_selection,
            deps=deps,
        )
        candidate_results.append((candidate_result, _c_override, _c_frame, _c_next, candidate_good_track_counts))

    selectable_candidates = [
        candidate
        for candidate in candidate_results
        if candidate[0].detected_track_nr == base_detected_track_nr
        and candidate[0].start_frame >= track_start
        and (
            base_result.present_block_count < BLOCKS_PER_TRACK
            or candidate[0].present_block_count >= base_result.present_block_count
        )
    ]
    best_result, best_override_top, best_carry_frame, best_next_track_start, _best_good_counts = max(
        selectable_candidates or [candidate_results[0]],
        key=lambda item: _phase1_window_score(
            item[0],
            item[4],
            requested_start=track_start,
            avoid_track_nrs=config.avoid_track_nrs,
        ),
    )

    if should_harvest_same_track_extras:
        # Feed ONLY per-block extra candidates for this track_nr; the base window still
        # owns position and the next-track handoff (no drift, no track reassignment).
        best_result.extra_candidate_blocks_by_track_nr = _extra_candidate_blocks_by_track_from_hybrid_candidates(
            candidate_results,
            block_selection=config.block_selection,
            deps=deps,
            allowed_track_nrs={best_result.detected_track_nr},
        )
    best_result.extra_track_candidates = _extra_track_candidates_from_phase1_candidate_results(
        candidate_results,
        selected_result=best_result,
        requested_start=track_start,
        avoid_track_nrs=config.avoid_track_nrs,
    )
    if best_result.start_frame == track_start:
        return best_result, best_override_top, best_carry_frame, best_next_track_start
    return best_result, best_override_top, None, best_result.start_frame + track_stride


def _empty_slot_indices_from_bitplane(
    bitplane: np.ndarray,
    blocks_count: int,
    *,
    row_phase: int,
) -> tuple[int, ...]:
    return empty_slot_indices_from_bitplane(bitplane, blocks_count, row_phase=row_phase)


def _is_non_data_sync_marker(block: DecodedBlock) -> bool:
    return block.normalized_header_sync in {
        _constants.FIRSTBLOCKSYNC,
        _constants.TRACKSYNC,
        _constants.BACKUPSYNC,
        _constants.ERRORSYNC,
    }


def _empty_slot_indices_from_loaded(loaded, blocks_count: int, *, row_phase: int) -> tuple[int, ...]:
    bitplane = getattr(loaded, "bitplane", None)
    empty_slot_indices = _empty_slot_indices_from_bitplane(bitplane, blocks_count, row_phase=row_phase)
    if empty_slot_indices or blocks_count <= 0:
        return empty_slot_indices

    sample_rows = getattr(loaded, "sample_rows", None)
    if not callable(sample_rows):
        return ()

    try:
        sampled_rows = sample_rows(0, _constants.FRAME_HEIGHT, row_phase=row_phase)
    except ValueError:
        return ()
    return _empty_slot_indices_from_bitplane(sampled_rows, blocks_count, row_phase=0)


def _frame_error_summary_from_blocks(
    *,
    frame_number: int,
    blocks: tuple[DecodedBlock, ...],
    empty_slot_indices: tuple[int, ...] = (),
) -> _FrameErrorSummary:
    empty_slots = set(empty_slot_indices)
    unknown_slots = 0
    missing_slots = 0
    bad_checksum_slots = 0
    out_of_range_slots = 0
    non_data_slots = 0
    empty_slots_count = 0
    tracksync_slots = 0
    slot_errors: list[VbsFrameSlotError] = []

    for slot_index, block in enumerate(blocks):
        block_number = block.normalized_block_number
        if slot_index in empty_slots:
            empty_slots_count += 1
            slot_errors.append(VbsFrameSlotError("Empty", slot_index, None))
            continue
        if block.normalized_header_sync == _constants.TRACKSYNC:
            tracksync_slots += 1
            slot_errors.append(VbsFrameSlotError("Tracksync", slot_index, None))
            continue
        if _is_non_data_sync_marker(block):
            non_data_slots += 1
            slot_errors.append(VbsFrameSlotError("Non-data", slot_index, None if block_number < 0 else block_number))
            continue
        if block_number in (BLOCKS_PER_TRACK, BLOCKS_PER_TRACK + 1):
            non_data_slots += 1
            slot_errors.append(VbsFrameSlotError("Non-data", slot_index, None if block_number < 0 else block_number))
            continue
        if not block.normalized_header_is_expected:
            unknown_slots += 1
            slot_errors.append(VbsFrameSlotError("Unknown", slot_index, None))
            continue
        if block_number < 0 or block_number >= BLOCKS_PER_TRACK:
            out_of_range_slots += 1
            slot_errors.append(VbsFrameSlotError("Out of range", slot_index, None))
        if not block.normalized_checksum_matches:
            bad_checksum_slots += 1
            slot_errors.append(
                VbsFrameSlotError(
                    "Bad checksum", slot_index, block_number if 0 <= block_number < BLOCKS_PER_TRACK else None
                )
            )

    return _FrameErrorSummary(
        frame_number=frame_number,
        unknown_slots=unknown_slots,
        missing_slots=missing_slots,
        bad_checksum_slots=bad_checksum_slots,
        out_of_range_slots=out_of_range_slots,
        non_data_slots=non_data_slots,
        empty_slots=empty_slots_count,
        tracksync_slots=tracksync_slots,
        slot_errors=tuple(slot_errors),
    )


_UNKNOWN_HEADER_REPAIR_MAX_AVG_DATA_DISTANCE = 6.0


def _maybe_repair_unexpected_header_block(
    report: _FrameDecodeBlocks,
    report_index: int,
    slot_index: int,
    block: DecodedBlock,
    *,
    expected_block_number_for_frame_slot: Callable[[_FrameDecodeBlocks, int, int], int | None],
    is_non_data_sync_marker: Callable[[DecodedBlock], bool] = _is_non_data_sync_marker,
    repair_block_header: Callable[..., DecodedBlock],
    preferred_repair_checksum: Callable[[DecodedBlock], int],
    repair_blocks: Sequence[str] | None = None,
) -> DecodedBlock | None:
    if is_non_data_sync_marker(block):
        return None

    allowed_repair_blocks = normalize_repair_block_options(repair_blocks)
    allow_sync = REPAIR_BLOCK_SYNC in allowed_repair_blocks
    allow_number = REPAIR_BLOCK_NUMBER in allowed_repair_blocks

    header_is_expected = block.normalized_header_is_expected
    current_block_number = block.normalized_block_number

    if not header_is_expected and 0 <= current_block_number < BLOCKS_PER_TRACK and block.normalized_checksum_matches:
        if not allow_sync:
            return None
        return repair_block_header(
            block,
            header_sync=_constants.HEADERSYNC0,
            repair_actions=("sync",),
        )

    if header_is_expected:
        if 0 <= current_block_number < BLOCKS_PER_TRACK:
            if not allow_number or block.normalized_checksum_matches:
                return None
            inferred_block_number = expected_block_number_for_frame_slot(report, slot_index, report_index)
            if inferred_block_number is None or inferred_block_number == current_block_number:
                return None
            return repair_block_header(
                block,
                block_number=inferred_block_number,
                repair_actions=("block number",),
            )
        inferred_block_number = expected_block_number_for_frame_slot(report, slot_index, report_index)
        if (
            not allow_number
            or inferred_block_number is None
            or block.average_data_distance > _UNKNOWN_HEADER_REPAIR_MAX_AVG_DATA_DISTANCE
        ):
            return None

        return repair_block_header(
            block,
            block_number=inferred_block_number,
            repair_actions=("block number",),
        )

    inferred_block_number = expected_block_number_for_frame_slot(report, slot_index, report_index)
    if (
        not allow_sync
        or inferred_block_number is None
        or block.average_data_distance > _UNKNOWN_HEADER_REPAIR_MAX_AVG_DATA_DISTANCE
    ):
        return None

    repair_actions = ["sync"]
    repair_block_number = current_block_number != inferred_block_number
    if repair_block_number and not allow_number:
        return None
    if repair_block_number:
        repair_actions.append("block number")

    return repair_block_header(
        block,
        header_sync=_constants.HEADERSYNC0,
        block_number=inferred_block_number if repair_block_number else None,
        repair_actions=tuple(repair_actions),
    )


def _repair_track_frame_blocks(
    decoded_blocks: tuple[DecodedBlock, ...],
    frame_reports: tuple[_FrameDecodeBlocks, ...],
    *,
    maybe_repair_unexpected_header_block: Callable[[_FrameDecodeBlocks, int, int, DecodedBlock], DecodedBlock | None],
    frame_error_summary_from_blocks: Callable[..., _FrameErrorSummary] = _frame_error_summary_from_blocks,
) -> tuple[tuple[DecodedBlock, ...], tuple[_FrameDecodeBlocks, ...], tuple[_FrameErrorSummary, ...]]:
    if not frame_reports:
        return decoded_blocks, frame_reports, ()

    repaired_blocks = list(decoded_blocks)
    repaired_reports: list[_FrameDecodeBlocks] = []
    repaired_summaries: list[_FrameErrorSummary] = []

    for report_index, report in enumerate(frame_reports):
        slot_blocks = list(report.blocks)
        for slot_index, block in enumerate(slot_blocks):
            repaired = maybe_repair_unexpected_header_block(report, report_index, slot_index, block)
            if repaired is None:
                continue
            slot_blocks[slot_index] = repaired
            absolute_index = report.start_index + slot_index
            if 0 <= absolute_index < len(repaired_blocks):
                repaired_blocks[absolute_index] = repaired

        updated_blocks = tuple(slot_blocks)
        summary = frame_error_summary_from_blocks(
            frame_number=report.frame_number,
            blocks=updated_blocks,
            empty_slot_indices=report.empty_slot_indices,
        )
        if summary.has_errors():
            repaired_summaries.append(summary)
        repaired_reports.append(
            _FrameDecodeBlocks(
                frame_number=report.frame_number,
                start_index=report.start_index,
                blocks=updated_blocks,
                empty_slot_indices=report.empty_slot_indices,
                frame_top=report.frame_top,
                slot_errors=summary.slot_errors,
                tail_probe=report.tail_probe,
            )
        )

    return tuple(repaired_blocks), tuple(repaired_reports), tuple(repaired_summaries)


def _decode_track_blocks_from_frames(
    source: FrameSource,
    start_frame: int,
    frames: int,
    bbox: tuple[int, int, int, int],
    row_offset: int,
    *,
    options: _TrackBlockDecodeOptions | None = None,
    deps: _TrackBlockDecodeDeps | None = None,
) -> tuple[
    tuple[DecodedBlock, ...],
    tuple[_FrameDecodeBlocks, ...],
    tuple[_FrameErrorSummary, ...],
    float,
    float,
    int | None,
]:
    decode_options = _TrackBlockDecodeOptions() if options is None else options
    decode_deps = deps or _TrackBlockDecodeDeps(
        decode_frame_blocks=decode_frame_blocks,
        refine_bbox_top=refine_bbox_top_to_first_white_row,
        empty_slot_indices_from_loaded=_empty_slot_indices_from_loaded,
        frame_error_summary_from_blocks=_frame_error_summary_from_blocks,
    )
    decoded_blocks = []
    frame_reports: list[_FrameDecodeBlocks] = []
    frame_error_summaries: list[_FrameErrorSummary] = []
    t_load = 0.0
    t_decode = 0.0
    geometry = _TrackBlockDecodeGeometry(*bbox)
    col_shifts = (
        tuple(range(0, decode_options.col_jitter + 1)) + tuple(range(-1, -decode_options.col_jitter - 1, -1))
        if decode_options.col_jitter > 0
        else (0,)
    )
    y0_shifts = (
        tuple(range(0, decode_options.y0_jitter + 1)) + tuple(range(-1, -decode_options.y0_jitter - 1, -1))
        if decode_options.y0_jitter > 0
        else (0,)
    )
    context = _Phase1FrameDecodeContext(
        source=source,
        geometry=geometry,
        row_offset=row_offset,
        decode_options=decode_options,
        decode_deps=decode_deps,
        col_shifts=col_shifts,
        y0_shifts=y0_shifts,
        anchor_xs=getattr(source, "sync_anchor_xs", None),
        is_binary_source=bool(getattr(source, "supports_time_range", False)),
        gray_frame_cache={},
    )
    active_top = geometry.top
    override_top: int | None = decode_options.initial_override_top

    for frame_number in range(start_frame, start_frame + frames):
        decoded_frame, active_top, override_top, frame_load, frame_decode = _decode_single_track_frame(
            context,
            frame_number,
            active_top=active_top,
            override_top=override_top,
        )
        t_load += frame_load
        t_decode += frame_decode
        if decoded_frame is None:
            continue
        if decoded_frame.frame_error_summary is not None:
            frame_error_summaries.append(decoded_frame.frame_error_summary)
        if decode_options.capture_frame_blocks:
            frame_reports.append(
                _FrameDecodeBlocks(
                    frame_number=decoded_frame.report.frame_number,
                    start_index=len(decoded_blocks),
                    blocks=decoded_frame.report.blocks,
                    empty_slot_indices=decoded_frame.report.empty_slot_indices,
                    frame_top=decoded_frame.report.frame_top,
                    slot_errors=decoded_frame.report.slot_errors,
                    tail_probe=decoded_frame.report.tail_probe,
                )
            )
        decoded_blocks.extend(decoded_frame.frame_blocks)

    return tuple(decoded_blocks), tuple(frame_reports), tuple(frame_error_summaries), t_load, t_decode, override_top
