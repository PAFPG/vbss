from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from . import constants
from ._block_repair import frame_header_reference
from ._cancellation import raise_if_cancelled
from ._vbs_file_dump import VbsFileFrameReport, VbsFileSlotSample
from .block_decode import DecodedBlock, decode_frame_blocks
from .floppy_restore import block_candidate_score

if TYPE_CHECKING:
    from .png_input import FrameSource


@dataclass(frozen=True)
class FileSamplingJitter:
    row_jitter: int = 0
    y0_jitter: int = 0
    col_jitter: int = 0

    def __post_init__(self) -> None:
        if min(self.row_jitter, self.y0_jitter, self.col_jitter) < 0:
            raise ValueError("jitter tolerances must be non-negative")

    @property
    def enabled(self) -> bool:
        return bool(self.row_jitter or self.y0_jitter or self.col_jitter)


def _pixel_shifts(radius: int) -> tuple[int, ...]:
    return (*range(radius + 1), *range(-1, -radius - 1, -1))


def _jitter_geometries(frame: VbsFileFrameReport, shape: tuple[int, ...], options: FileSamplingJitter):
    left, top, right, bottom = frame.bbox
    offsets = range(max(0, frame.row_offset - options.row_jitter), min(16, frame.row_offset + options.row_jitter) + 1)
    vertical_radius = min(options.y0_jitter, max(0, top, shape[0] - bottom))
    horizontal_radius = min(options.col_jitter, max(0, left, shape[1] - right))
    for vertical in _pixel_shifts(vertical_radius):
        if top + vertical < 0 or bottom + vertical > shape[0]:
            continue
        for horizontal in _pixel_shifts(horizontal_radius):
            if left + horizontal < 0 or right + horizontal > shape[1]:
                continue
            bbox = (left + horizontal, top + vertical, right + horizontal, bottom + vertical)
            phases = tuple(offset for offset in offsets if bbox != frame.bbox or offset != frame.row_offset)
            if phases:
                yield bbox, horizontal, phases


def _usable_block(block: DecodedBlock, max_block_number: int) -> bool:
    return block.normalized_header_is_expected and 0 <= block.normalized_block_number <= max_block_number


def _jitter_targets(original: tuple[DecodedBlock, ...], max_block_number: int) -> tuple[int, ...]:
    markers = (constants.TRACKSYNC, constants.BACKUPSYNC, constants.ERRORSYNC, constants.FIRSTBLOCKSYNC)
    return tuple(
        slot
        for slot in range(min(len(original) + 1, constants.BLOCKS_PER_FRAME))
        if slot >= len(original)
        or (
            original[slot].normalized_header_sync not in markers
            and not (_usable_block(original[slot], max_block_number) and original[slot].normalized_checksum_matches)
        )
    )


def sample_file_frame_jitter(
    source: FrameSource,
    frame: VbsFileFrameReport,
    gray: np.ndarray,
    options: FileSamplingJitter,
    *,
    max_block_number: int,
) -> tuple[VbsFileSlotSample, ...]:
    if not options.enabled:
        return ()
    original = frame.slot_blocks
    targets = _jitter_targets(original, max_block_number)
    if not targets:
        return ()
    reference = frame_header_reference(
        original,
        slots_per_frame=constants.BLOCKS_PER_FRAME,
        max_block_number=max_block_number,
    )
    best: dict[int, VbsFileSlotSample] = {}
    valid_payloads: dict[int, set[tuple[int, bytes]]] = {slot: set() for slot in targets}
    anchors = getattr(source, "sync_anchor_xs", None)
    for bbox, horizontal, phases in _jitter_geometries(frame, gray.shape, options):
        shifted_anchors = None if anchors is None else tuple(anchor + horizontal for anchor in anchors)
        raise_if_cancelled(stage="file backup jitter", frame_number=frame.frame_number)
        loaded = source.build_loaded_frame(
            frame.frame_number,
            gray,
            bbox,
            anchor_xs=shifted_anchors,
            already_binary=bool(getattr(source, "supports_time_range", False)),
            tbc=bool(getattr(source, "tbc_enabled", False)),
        )
        for phase in phases:
            decoded = decode_frame_blocks(loaded, row_offset=phase, slot_indices=targets)
            for slot, block in zip(targets, decoded, strict=False):
                if not _usable_block(block, max_block_number):
                    continue
                if reference is not None:
                    base, rotation, _sync = reference
                    expected = base + ((slot + rotation) % constants.BLOCKS_PER_FRAME)
                    if block.normalized_block_number != expected:
                        continue
                if block.normalized_checksum_matches:
                    valid_payloads[slot].add((block.normalized_block_number, block.normalized_data))
                previous = best[slot].block if slot in best else (original[slot] if slot < len(original) else None)
                if (
                    previous is None
                    or not _usable_block(previous, max_block_number)
                    or (block_candidate_score(block) > block_candidate_score(previous))
                ):
                    best[slot] = VbsFileSlotSample(slot, block, bbox, phase, shifted_anchors)
    return tuple(sample for slot, sample in sorted(best.items()) if len(valid_payloads[slot]) <= 1)
