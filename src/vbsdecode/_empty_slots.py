from __future__ import annotations

import numpy as np

from .constants import BYTES_PER_LINE

_FORCED_WHITE_COLUMNS = (0, 10, 22, 32)
_EMPTY_SLOT_MAX_WHITE_PIXELS = 12
_EMPTY_SLOT_MAX_ROW_WHITE_PIXELS = 8


def _slot_white_mask(raw_slot: np.ndarray) -> np.ndarray | None:
    if not isinstance(raw_slot, np.ndarray) or raw_slot.ndim != 2:
        return None
    white_mask = raw_slot != 0
    forced_columns = [index for index in _FORCED_WHITE_COLUMNS if index < white_mask.shape[1]]
    if forced_columns:
        white_mask = white_mask.copy()
        white_mask[:, forced_columns] = False
    return white_mask


def is_raw_slot_empty(raw_slot: np.ndarray) -> bool:
    white_mask = _slot_white_mask(raw_slot)
    if white_mask is None or white_mask.size == 0:
        return False

    white_pixels = int(np.count_nonzero(white_mask))
    if white_pixels > _EMPTY_SLOT_MAX_WHITE_PIXELS:
        return False

    row_white_pixels = np.count_nonzero(white_mask, axis=1)
    if row_white_pixels.size == 0:
        return False
    return int(row_white_pixels.max(initial=0)) <= _EMPTY_SLOT_MAX_ROW_WHITE_PIXELS


def empty_slot_indices_from_bitplane(
    bitplane: np.ndarray,
    blocks_count: int,
    *,
    row_phase: int,
) -> tuple[int, ...]:
    if blocks_count <= 0:
        return ()
    if row_phase < 0 or row_phase >= 17:
        return ()
    if not isinstance(bitplane, np.ndarray) or bitplane.ndim != 2 or bitplane.shape[1] != BYTES_PER_LINE:
        return ()

    usable_rows = bitplane.shape[0] - row_phase
    available_slots = usable_rows // 17
    count = min(blocks_count, available_slots)
    if count <= 0:
        return ()

    raw_slots = bitplane[row_phase : row_phase + count * 17].reshape(count, 17, BYTES_PER_LINE)
    return tuple(slot_index for slot_index, raw_slot in enumerate(raw_slots) if is_raw_slot_empty(raw_slot))
