from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from . import constants as _constants
from .block_decode import DecodedBlock, decode_block
from .constants import BACKUPSYNC_LINE, BLOCK_HEIGHT
from .png_input import (
    _gray_to_mask,
    _load_frame_from_gray,
    anchor_xs_to_analysis_bbox,
    find_active_bbox,
    nonzero_bbox,
)
from .sync_scan import (
    derive_analysis_bbox_from_array,
    detect_sync_anchor_xs_from_array,
)

# VBS 2.x+ repeats the header in slots 3, 5, 7 and 9; VBS 1.x writes it to slots 3 and 4.
HEADER_BLOCK_INDICES = (3, 5, 7, 9)
HEADER_ADJACENT_COPY_INDEX = 4
HEADER_BLOCK_LAYOUTS = ((HEADER_BLOCK_INDICES[0], HEADER_ADJACENT_COPY_INDEX), HEADER_BLOCK_INDICES)
AMIGA_EPOCH = datetime(1978, 1, 1)

BACKUP_TYPE_NAMES = {
    0: "Unknown",
    1: "FileSystem Standard",
    2: "AmigaDOS Floppy",
    3: "MS-DOS Floppy",
    4: "Testpattern",
    5: "FileSystem FAST",
    6: "FileSystem FAST Compressed",
}
HEADER_BACKUPSYNC_BLOCK_INDEX = 1
HEADER_BACKUPSYNC_BLOCK_INDICES = (0, 1, 2)
HEADER_TRACKSYNC_X_STEP = 2
HEADER_MARKER_MIN_AVERAGE_MATCHES = 20.0
HEADER_MARKER_MIN_PEAK_MATCHES = 24
HEADER_MARKER_ROW_OFFSET_STEP = 2
HEADER_MARKER_ROW_OFFSET_REFINE_RADIUS = 1
_BACKUPSYNC_PATTERN_ARRAY = np.frombuffer(BACKUPSYNC_LINE, dtype=np.uint8)
PRIMARY_HEADER_SEARCH_RADIUS = 0
PRIMARY_HEADER_ROW_OFFSETS = (0, 1, 2, 3)
SECONDARY_HEADER_SEARCH_RADIUS = 0
SECONDARY_HEADER_ROW_OFFSETS = tuple(range(17))
FALLBACK_HEADER_SEARCH_RADIUS = 4
FALLBACK_HEADER_ROW_OFFSETS = tuple(range(17))
TARGETED_HEADER_OFFSETS = (
    (0, 1),
    (0, -1),
    (0, 2),
    (0, -2),
    (0, 3),
    (0, -3),
    (0, 4),
    (0, -4),
    (1, 0),
    (-1, 0),
)


def _header_tracksync_block_index() -> int:
    return _constants.BLOCKS_PER_FRAME - 4


def _header_tracksync_sample_logical_rows() -> tuple[int, ...]:
    block_index = _header_tracksync_block_index()
    return tuple(range(block_index * BLOCK_HEIGHT, block_index * BLOCK_HEIGHT + 24, 4))


@dataclass(frozen=True)
class HeaderParse:
    type_code: int
    type_name: str
    name: str
    raw_name: bytes
    date_days: int
    date_minutes: int
    date_ticks: int
    date_is_zero: bool
    date_text: str | None


@dataclass(frozen=True)
class HeaderCandidate:
    score: int
    bbox: tuple[int, int, int, int]
    row_offset: int
    block_index: int
    variant: str
    decoded: DecodedBlock
    payload: bytes
    parsed: HeaderParse


@dataclass(frozen=True)
class HeaderFrameDetection:
    sync_frame: int
    header_frame: int
    anchor_xs: tuple[int, int, int, int]
    y0: int
    y1: int
    row_offset: int
    variant: str
    parsed: HeaderParse
    block_indices: tuple[int, ...]
    score: int
    verified_block_count: int = 0

    def to_analysis_bbox(self) -> tuple[int, int, int, int]:
        """Derive a bbox-style tuple from the layout fields for callers not yet migrated."""
        return anchor_xs_to_analysis_bbox(self.anchor_xs, self.y0, self.y1)


@dataclass(frozen=True)
class SyncMarkerAlignment:
    bbox: tuple[int, int, int, int]
    row_offset: int
    block_index: int
    average_matches: float
    peak_matches: int


@dataclass
class _HeaderDetectionSearchRequest:
    frame_nr: int
    sync_frame_nr: int
    source: object
    analysis_bbox: tuple[int, int, int, int]
    gray: np.ndarray
    radius: int
    row_offsets: tuple[int, ...]
    accept: object
    stop_on: object
    preloaded_frames: dict[tuple[int, int, int, int], object] | None
    explicit_anchor_frames: dict[tuple[tuple[int, int, int, int], tuple[int, int, int, int] | None], object]


def _header_detection_sort_key(
    detection: HeaderFrameDetection,
    analysis_bbox: tuple[int, int, int, int],
) -> tuple[int, int, int, int, int]:
    return (
        detection.score,
        detection.verified_block_count,
        len(detection.block_indices),
        -abs(detection.anchor_xs[0] - analysis_bbox[0]),
        -abs(detection.y0 - analysis_bbox[1]),
    )


def _header_detection_is_better(
    candidate: HeaderFrameDetection,
    current: HeaderFrameDetection | None,
    analysis_bbox: tuple[int, int, int, int],
) -> bool:
    if current is None:
        return True
    return _header_detection_sort_key(candidate, analysis_bbox) > _header_detection_sort_key(
        current,
        analysis_bbox,
    )


def _load_explicit_anchor_frame(
    request: _HeaderDetectionSearchRequest,
    bbox: tuple[int, int, int, int],
    anchor_xs: tuple[int, int, int, int] | None,
):
    cache_key = (bbox, anchor_xs)
    if cache_key in request.explicit_anchor_frames:
        return request.explicit_anchor_frames[cache_key]
    loaded = _load_frame_from_source_gray(request.gray, request.source, request.frame_nr, bbox, anchor_xs=anchor_xs)
    request.explicit_anchor_frames[cache_key] = loaded
    if request.preloaded_frames is not None and anchor_xs == getattr(request.source, "sync_anchor_xs", None):
        request.preloaded_frames[bbox] = loaded
    return loaded


def _run_header_detection_search(
    request: _HeaderDetectionSearchRequest,
    anchor_xs: tuple[int, int, int, int] | None,
) -> HeaderFrameDetection | None:
    local_best: HeaderFrameDetection | None = None
    search_bboxes: list[tuple[int, int, int, int]] = []
    ordered_row_offsets = _prioritized_row_offsets(request.row_offsets)
    for bbox in _iter_bboxes_center_first(request.analysis_bbox, request.radius):
        search_bboxes.extend(_candidate_header_bboxes(request.gray, request.source, request.frame_nr, bbox, anchor_xs))

    for bbox in dict.fromkeys(search_bboxes):
        try:
            loaded = _load_explicit_anchor_frame(request, bbox, anchor_xs)
        except ValueError:
            continue
        for row_offset in ordered_row_offsets:
            detections = _detections_for_loaded_header_frame(
                loaded,
                bbox=bbox,
                row_offset=row_offset,
                anchor_xs=anchor_xs,
                sync_frame_nr=request.sync_frame_nr,
                header_frame_nr=request.frame_nr,
            )
            for detection in detections:
                if request.accept is not None and not request.accept(detection):
                    continue
                if (
                    request.accept is not None
                    and detection.verified_block_count >= 1
                    and detection.parsed.type_code != 0
                ):
                    return detection
                if _header_detection_is_better(detection, local_best, request.analysis_bbox):
                    local_best = detection
                if request.stop_on is not None and request.stop_on(detection):
                    return detection
                if request.stop_on is None and _is_strong_header_detection(detection):
                    return detection

    return local_best


def detect_sync_bbox(sync_frame_path: Path) -> tuple[int, int, int, int]:
    return find_active_bbox(sync_frame_path)


def _iter_bboxes(base_bbox: tuple[int, int, int, int], radius: int) -> tuple[tuple[int, int, int, int], ...]:
    left, top, right, bottom = base_bbox
    candidates: list[tuple[int, int, int, int]] = []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            candidates.append((left + dx, top + dy, right + dx, bottom + dy))
    return tuple(candidates)


def _iter_bboxes_center_first(
    base_bbox: tuple[int, int, int, int],
    radius: int,
) -> tuple[tuple[int, int, int, int], ...]:
    left, top, right, bottom = base_bbox
    candidates: list[tuple[int, int, int, int]] = []
    for distance in range(radius + 1):
        ring_offsets: list[tuple[int, int]] = []
        for dy in range(-distance, distance + 1):
            for dx in range(-distance, distance + 1):
                if max(abs(dx), abs(dy)) != distance:
                    continue
                ring_offsets.append((dx, dy))
        ring_offsets.sort(key=lambda item: (abs(item[1]), abs(item[0]), item[1], item[0]))
        for dx, dy in ring_offsets:
            candidates.append((left + dx, top + dy, right + dx, bottom + dy))
    return tuple(candidates)


def _display_bbox_to_field_bbox(bbox: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    left, top, right, bottom = bbox
    return (left, (top + 1) // 2, right, (bottom + 1) // 2)


def _find_active_bbox_from_gray(gray: np.ndarray) -> tuple[int, int, int, int]:
    bbox = nonzero_bbox(_gray_to_mask(gray))
    if bbox is None:
        raise ValueError("frame has no active image area")
    return bbox


def _fit_bbox_to_gray(bbox: tuple[int, int, int, int], gray_shape: tuple[int, int]) -> tuple[int, int, int, int]:
    left, top, right, bottom = bbox
    image_height, image_width = gray_shape
    bbox_width = max(1, right - left)
    bbox_height = max(1, bottom - top)

    if bbox_height > image_height and ((bbox_height + 1) // 2) <= image_height:
        left, top, right, bottom = _display_bbox_to_field_bbox(bbox)
        bbox_width = max(1, right - left)
        bbox_height = max(1, bottom - top)

    bbox_width = min(bbox_width, image_width)
    bbox_height = min(bbox_height, image_height)
    max_left = max(0, image_width - bbox_width)
    max_top = max(0, image_height - bbox_height)
    clamped_left = min(max(left, 0), max_left)
    clamped_top = min(max(top, 0), max_top)
    return (
        clamped_left,
        clamped_top,
        clamped_left + bbox_width,
        clamped_top + bbox_height,
    )


def _loaded_frame_path(source, frame_nr: int) -> Path:
    label = getattr(source, "label", None)
    if callable(label):
        return Path(label(frame_nr))
    return Path(f"frame{frame_nr:04d}")


def _load_frame_from_source_gray(
    gray: np.ndarray,
    source,
    frame_nr: int,
    bbox: tuple[int, int, int, int],
    *,
    anchor_xs: tuple[int, int, int, int] | None,
):
    return _load_frame_from_gray(
        gray,
        _loaded_frame_path(source, frame_nr),
        bbox,
        include_bitplane=False,
        anchor_xs=anchor_xs,
    )


def _find_best_sync_marker_alignment(loaded, pattern: np.ndarray) -> SyncMarkerAlignment | None:
    def _candidate_key(candidate: SyncMarkerAlignment) -> tuple[float, int, int, int]:
        return (
            candidate.average_matches,
            candidate.peak_matches,
            -abs(candidate.block_index - HEADER_BACKUPSYNC_BLOCK_INDEX),
            -candidate.row_offset,
        )

    def _probe(block_index: int, row_offset: int, current: SyncMarkerAlignment | None) -> SyncMarkerAlignment | None:
        try:
            rows = loaded.sample_rows(block_index * BLOCK_HEIGHT, BLOCK_HEIGHT, row_phase=row_offset)
        except ValueError:
            return current
        matches = np.count_nonzero(rows == pattern[None, :], axis=1)
        candidate = SyncMarkerAlignment(
            bbox=loaded.bbox,
            row_offset=row_offset,
            block_index=block_index,
            average_matches=float(matches.mean()),
            peak_matches=int(matches.max()),
        )
        if current is None or _candidate_key(candidate) > _candidate_key(current):
            return candidate
        return current

    best: SyncMarkerAlignment | None = None
    coarse_row_offsets = tuple(range(0, BLOCK_HEIGHT, HEADER_MARKER_ROW_OFFSET_STEP))
    for row_offset in coarse_row_offsets:
        for block_index in HEADER_BACKUPSYNC_BLOCK_INDICES:
            best = _probe(block_index, row_offset, best)

    if best is None:
        return None

    refine_row_offsets = tuple(
        row_offset
        for row_offset in range(
            max(0, best.row_offset - HEADER_MARKER_ROW_OFFSET_REFINE_RADIUS),
            min(BLOCK_HEIGHT, best.row_offset + HEADER_MARKER_ROW_OFFSET_REFINE_RADIUS + 1),
        )
        if row_offset not in coarse_row_offsets
    )
    for row_offset in refine_row_offsets:
        for block_index in HEADER_BACKUPSYNC_BLOCK_INDICES:
            best = _probe(block_index, row_offset, best)
    return best


def _shift_bbox_vertically_by_logical_rows(
    bbox: tuple[int, int, int, int],
    logical_row_shift: int,
    gray_shape: tuple[int, int],
) -> tuple[int, int, int, int]:
    if logical_row_shift == 0:
        return bbox
    left, top, right, bottom = bbox
    bbox_height = bottom - top
    shift_pixels = int(round(float(logical_row_shift) * (float(bbox_height) / float(_constants.FRAME_HEIGHT))))
    image_height, _ = gray_shape
    max_top = max(0, image_height - bbox_height)
    shifted_top = min(max(top + shift_pixels, 0), max_top)
    return (left, shifted_top, right, shifted_top + bbox_height)


def _candidate_header_bboxes(
    gray: np.ndarray,
    source,
    frame_nr: int,
    analysis_bbox: tuple[int, int, int, int],
    anchor_xs: tuple[int, int, int, int] | None,
) -> tuple[tuple[int, int, int, int], ...]:
    fitted_bbox = _fit_bbox_to_gray(analysis_bbox, gray.shape)
    candidates = [fitted_bbox]
    loaded = _load_frame_from_source_gray(gray, source, frame_nr, fitted_bbox, anchor_xs=anchor_xs)
    marker = _find_best_sync_marker_alignment(loaded, _BACKUPSYNC_PATTERN_ARRAY)
    if marker is not None and (
        marker.average_matches >= HEADER_MARKER_MIN_AVERAGE_MATCHES
        and marker.peak_matches >= HEADER_MARKER_MIN_PEAK_MATCHES
    ):
        logical_row_shift = (HEADER_BACKUPSYNC_BLOCK_INDEX - marker.block_index) * BLOCK_HEIGHT - marker.row_offset
        shifted_bbox = _shift_bbox_vertically_by_logical_rows(fitted_bbox, logical_row_shift, gray.shape)
        if shifted_bbox != fitted_bbox:
            candidates.insert(0, shifted_bbox)
    return tuple(dict.fromkeys(candidates))


def header_marker_gate_from_source(
    source,
    frame_nr: int,
    analysis_bbox: tuple[int, int, int, int],
    *,
    anchor_xs: tuple[int, int, int, int] | None = None,
) -> bool:
    preloaded_gray = getattr(source, "_header_search_gray", None)
    if (
        isinstance(preloaded_gray, tuple)
        and len(preloaded_gray) == 2
        and preloaded_gray[0] == frame_nr
        and isinstance(preloaded_gray[1], np.ndarray)
    ):
        gray = preloaded_gray[1]
    else:
        gray = source.load_gray(frame_nr)

    fitted_bbox = _fit_bbox_to_gray(analysis_bbox, gray.shape)
    if _detect_header_frame_anchor_xs_by_scan(gray, fitted_bbox) is None:
        return False
    loaded = _load_frame_from_source_gray(gray, source, frame_nr, fitted_bbox, anchor_xs=anchor_xs)
    marker = _find_best_sync_marker_alignment(loaded, _BACKUPSYNC_PATTERN_ARRAY)
    if not (
        marker is not None
        and marker.average_matches >= HEADER_MARKER_MIN_AVERAGE_MATCHES
        and marker.peak_matches >= HEADER_MARKER_MIN_PEAK_MATCHES
    ):
        return False

    # BACKUPSYNC-like rows alone are too permissive on noisy captures.
    # Require the header frame to also expose the header-slot TRACKSYNC anchors.
    for candidate_bbox in _candidate_header_bboxes(gray, source, frame_nr, fitted_bbox, anchor_xs):
        if _detect_header_frame_anchor_xs(gray, candidate_bbox) is not None:
            return True
        try:
            loaded_candidate = _load_frame_from_source_gray(
                gray,
                source,
                frame_nr,
                candidate_bbox,
                anchor_xs=anchor_xs,
            )
        except ValueError:
            continue
        for row_offset in PRIMARY_HEADER_ROW_OFFSETS:
            detections = _detections_for_loaded_header_frame(
                loaded_candidate,
                bbox=candidate_bbox,
                row_offset=row_offset,
                anchor_xs=anchor_xs,
                sync_frame_nr=frame_nr,
                header_frame_nr=frame_nr,
            )
            if any(header_detection_is_acceptable(detection) for detection in detections):
                return True
    return False


def _detect_header_frame_anchor_xs(
    gray: np.ndarray,
    bbox: tuple[int, int, int, int],
) -> tuple[int, int, int, int] | None:
    _, top, _, bottom = bbox
    y_factor = float(bottom - top) / float(_constants.FRAME_HEIGHT)
    sample_ys = tuple(
        int(np.floor(top + float(logical_row) * y_factor)) for logical_row in _header_tracksync_sample_logical_rows()
    )
    return detect_sync_anchor_xs_from_array(gray, bbox, sample_ys=sample_ys, x_step=HEADER_TRACKSYNC_X_STEP)


def _detect_header_frame_anchor_xs_by_scan(
    gray: np.ndarray,
    bbox: tuple[int, int, int, int],
) -> tuple[int, int, int, int] | None:
    left, top, right, bottom = _fit_bbox_to_gray(bbox, gray.shape)
    sample_step = max(1, int(round(float(bottom - top) / float(_constants.FRAME_HEIGHT) * 4.0)))
    sample_ys = tuple(range(top, bottom, sample_step))
    return detect_sync_anchor_xs_from_array(
        gray,
        (left, top, right, bottom),
        sample_ys=sample_ys,
        x_step=HEADER_TRACKSYNC_X_STEP,
    )


def _prioritized_row_offsets(row_offsets: tuple[int, ...]) -> tuple[int, ...]:
    unique_offsets = tuple(dict.fromkeys(row_offsets))
    preferred = (0, 1, 2, 3, 4, 16, 15, 5, 14)
    ordered = [offset for offset in preferred if offset in unique_offsets]
    ordered.extend(offset for offset in unique_offsets if offset not in ordered)
    return tuple(ordered)


def _is_strong_header_detection(detection: HeaderFrameDetection) -> bool:
    return detection.block_indices in HEADER_BLOCK_LAYOUTS and detection.score >= 800


def header_detection_is_acceptable(detection: HeaderFrameDetection) -> bool:
    return detection.variant != "data-only" and detection.parsed.type_code != 0 and detection.verified_block_count >= 1


def header_detection_is_strong(detection: HeaderFrameDetection) -> bool:
    return detection.variant != "data-only" and detection.parsed.type_code != 0 and detection.verified_block_count >= 2


def _decode_block_at(bitplane, block_index: int, row_offset: int) -> DecodedBlock | None:
    if hasattr(bitplane, "sample_rows"):
        start = block_index * BLOCK_HEIGHT
        try:
            return decode_block(bitplane.sample_rows(start, BLOCK_HEIGHT, row_phase=row_offset))
        except ValueError:
            return None
    start = row_offset + block_index * BLOCK_HEIGHT
    stop = start + BLOCK_HEIGHT
    if start < 0 or stop > bitplane.shape[0]:
        return None
    return decode_block(bitplane[start:stop])


def _parse_name(raw_name: bytes) -> tuple[str, bytes]:
    zero_index = raw_name.find(b"\x00")
    truncated = raw_name if zero_index < 0 else raw_name[:zero_index]
    name = truncated.decode("latin-1", errors="replace")
    return name, truncated


def parse_header_payload(payload: bytes) -> HeaderParse | None:
    if len(payload) != 64:
        return None

    type_code = payload[0]
    raw_name_area = payload[1:52]
    name, raw_name = _parse_name(raw_name_area)

    if type_code not in BACKUP_TYPE_NAMES:
        return None
    if not name:
        return None
    if any(byte < 32 or byte > 126 for byte in raw_name):
        return None

    return HeaderParse(
        type_code=type_code,
        type_name=BACKUP_TYPE_NAMES[type_code],
        name=name,
        raw_name=raw_name,
        date_days=0,
        date_minutes=0,
        date_ticks=0,
        date_is_zero=True,
        date_text=None,
    )


def _parse_header_payload_for_detection(payload: bytes, decoded: DecodedBlock) -> HeaderParse | None:
    parsed = parse_header_payload(payload)
    if parsed is not None:
        return parsed

    if len(payload) != 64:
        return None

    type_code = payload[0]
    if type_code not in BACKUP_TYPE_NAMES or type_code == 0:
        return None

    # For noisy captures, surface verified headers even when the name bytes are
    # corrupted. Keep the metadata explicitly unknown instead of fabricating it.
    if not decoded.normalized_header_is_expected:
        return None
    if not decoded.normalized_checksum_matches:
        return None
    if decoded.normalized_block_number != 0:
        return None

    return HeaderParse(
        type_code=type_code,
        type_name=BACKUP_TYPE_NAMES[type_code],
        name="unknown",
        raw_name=payload[1:52],
        date_days=0,
        date_minutes=0,
        date_ticks=0,
        date_is_zero=True,
        date_text=None,
    )


def _score_candidate(decoded: DecodedBlock, variant: str, parsed: HeaderParse) -> int:
    score = 0
    if decoded.normalized_header_is_expected:
        score += 50
    if decoded.normalized_checksum_matches or decoded.checksum_matches:
        score += 200
    if parsed.name != "unknown":
        score += 10  # prefer candidates with a recovered name over fallback unknown
    return score


def _candidate_has_checksum_match(candidate: HeaderCandidate) -> bool:
    return candidate.decoded.normalized_checksum_matches or candidate.decoded.checksum_matches


def _score_detection_group(group: list[HeaderCandidate]) -> tuple[tuple[int, ...], int, int]:
    block_indices = tuple(sorted({candidate.block_index for candidate in group}))
    verified_block_indices = {candidate.block_index for candidate in group if _candidate_has_checksum_match(candidate)}
    verified_block_count = len(verified_block_indices)

    score = sum(candidate.score for candidate in group)
    score += verified_block_count * 300
    score += len(block_indices) * 25
    return block_indices, verified_block_count, score


def _header_slot_candidates(
    loaded,
    bbox: tuple[int, int, int, int],
    row_offset: int,
    block_index: int,
) -> list[HeaderCandidate]:
    decoded = _decode_block_at(loaded, block_index=block_index, row_offset=row_offset)
    if decoded is None:
        return []
    variants = [("raw", decoded.data)]
    if decoded.normalized_data != decoded.data:
        variants.append(("normalized", decoded.normalized_data))
    candidates: list[HeaderCandidate] = []
    for variant_name, payload in variants:
        parsed = _parse_header_payload_for_detection(payload, decoded)
        if parsed is None:
            continue
        candidates.append(
            HeaderCandidate(
                score=_score_candidate(decoded, variant_name, parsed),
                bbox=bbox,
                row_offset=row_offset,
                block_index=block_index,
                variant=variant_name,
                decoded=decoded,
                payload=payload,
                parsed=parsed,
            )
        )
    return candidates


def _header_candidates_at_row_offset(
    loaded,
    bbox: tuple[int, int, int, int],
    row_offset: int,
) -> list[HeaderCandidate]:
    candidates: list[HeaderCandidate] = []
    for block_index in HEADER_BLOCK_INDICES:
        slot_candidates = _header_slot_candidates(loaded, bbox, row_offset, block_index)
        candidates.extend(slot_candidates)
        # The VBS 1.x copy in slot 4 counts only next to a slot 3 header: alone it would also
        # match the slot 3 copy of a frame aligned one block too high, and probing it costs
        # nothing on alignments where slot 3 is empty.
        if block_index == HEADER_BLOCK_INDICES[0] and slot_candidates:
            candidates.extend(_header_slot_candidates(loaded, bbox, row_offset, HEADER_ADJACENT_COPY_INDEX))
    return candidates


def _extend_header_candidates(
    candidates: list[HeaderCandidate],
    loaded,
    bbox: tuple[int, int, int, int],
    row_offsets: tuple[int, ...],
) -> None:
    for row_offset in row_offsets:
        candidates.extend(_header_candidates_at_row_offset(loaded, bbox, row_offset))


def decode_header_candidates_from_source(
    frame_nr: int,
    sync_frame_nr: int,
    source,
    analysis_bbox: tuple[int, int, int, int],
    radius: int = 0,
    row_offsets: tuple[int, ...] = tuple(range(17)),
) -> tuple[tuple[int, int, int, int], tuple[HeaderCandidate, ...]]:
    """Decode header candidates from a frame source and precomputed analysis bbox."""
    candidates: list[HeaderCandidate] = []
    bbox_candidates = list(dict.fromkeys(_iter_bboxes(analysis_bbox, radius)))

    for bbox in bbox_candidates:
        try:
            loaded = source.load_frame(frame_nr, bbox)
        except ValueError:
            continue
        _extend_header_candidates(candidates, loaded, bbox, row_offsets)

    candidates.sort(key=lambda item: item.score, reverse=True)
    return analysis_bbox, tuple(candidates)


def _detections_for_loaded_header_frame(
    loaded,
    *,
    bbox: tuple[int, int, int, int],
    row_offset: int,
    anchor_xs: tuple[int, int, int, int] | None,
    sync_frame_nr: int,
    header_frame_nr: int,
) -> list[HeaderFrameDetection]:
    grouped: dict[tuple[int, str, tuple[int, int, int, int], int, str, bytes], list[HeaderCandidate]] = {}
    for candidate in _header_candidates_at_row_offset(loaded, bbox, row_offset):
        key = (
            candidate.parsed.type_code,
            candidate.parsed.name,
            candidate.bbox,
            candidate.row_offset,
            candidate.variant,
            candidate.payload,
        )
        grouped.setdefault(key, []).append(candidate)

    detections: list[HeaderFrameDetection] = []
    for group in grouped.values():
        first = group[0]
        block_indices, verified_block_count, score = _score_detection_group(group)
        detection_anchor_xs = anchor_xs
        if detection_anchor_xs is None:
            width = first.bbox[2] - first.bbox[0]
            detection_anchor_xs = (
                first.bbox[0],
                first.bbox[0] + width // 4,
                first.bbox[0] + width // 2,
                first.bbox[0] + 3 * width // 4,
            )
        detections.append(
            HeaderFrameDetection(
                sync_frame=sync_frame_nr,
                header_frame=header_frame_nr,
                anchor_xs=detection_anchor_xs,
                y0=first.bbox[1],
                y1=first.bbox[3],
                row_offset=first.row_offset,
                variant=first.variant,
                parsed=first.parsed,
                block_indices=block_indices,
                score=score,
                verified_block_count=verified_block_count,
            )
        )

    detections.sort(key=lambda item: item.score, reverse=True)
    return detections


def find_best_header_frame_detection_from_source(
    frame_nr: int,
    sync_frame_nr: int,
    source,
    analysis_bbox: tuple[int, int, int, int],
    radius: int = 0,
    row_offsets: tuple[int, ...] = (0, 1, 2, 3),
    accept=None,
    stop_on=None,
    preloaded_frames: dict[tuple[int, int, int, int], object] | None = None,
    resync_header_frame: bool = True,
) -> HeaderFrameDetection | None:
    best_detection: HeaderFrameDetection | None = None
    preloaded_gray = getattr(source, "_header_search_gray", None)
    if (
        isinstance(preloaded_gray, tuple)
        and len(preloaded_gray) == 2
        and preloaded_gray[0] == frame_nr
        and isinstance(preloaded_gray[1], np.ndarray)
    ):
        gray = preloaded_gray[1]
    else:
        gray = source.load_gray(frame_nr)
    explicit_anchor_frames: dict[tuple[tuple[int, int, int, int], tuple[int, int, int, int]], object] = {}
    search_request = _HeaderDetectionSearchRequest(
        frame_nr=frame_nr,
        sync_frame_nr=sync_frame_nr,
        source=source,
        analysis_bbox=analysis_bbox,
        gray=gray,
        radius=radius,
        row_offsets=row_offsets,
        accept=accept,
        stop_on=stop_on,
        preloaded_frames=preloaded_frames,
        explicit_anchor_frames=explicit_anchor_frames,
    )

    # Resolve anchor_xs: prefer source-level anchors (from sync frames), then
    # try to detect them from the header frame itself.
    initial_anchor_xs: tuple[int, int, int, int] | None = getattr(source, "sync_anchor_xs", None)
    if initial_anchor_xs is not None:
        detection = _run_header_detection_search(search_request, initial_anchor_xs)
        if detection is not None and _header_detection_is_better(detection, best_detection, analysis_bbox):
            best_detection = detection

    should_resync_header_frame = resync_header_frame and (
        best_detection is None or best_detection.score < 250 or len(best_detection.block_indices) < 2
    )
    if should_resync_header_frame:
        anchor_bbox = _fit_bbox_to_gray(
            best_detection.to_analysis_bbox() if best_detection is not None else analysis_bbox,
            gray.shape,
        )
        header_anchor_xs = _detect_header_frame_anchor_xs(gray, anchor_bbox)
        effective_anchor_xs = header_anchor_xs if header_anchor_xs is not None else initial_anchor_xs
        if effective_anchor_xs is None or effective_anchor_xs != initial_anchor_xs:
            detection = _run_header_detection_search(search_request, effective_anchor_xs)
            if detection is not None and _header_detection_is_better(detection, best_detection, analysis_bbox):
                best_detection = detection
    elif initial_anchor_xs is None:
        # No source anchor_xs and resync not requested — try detecting from frame
        anchor_bbox = _fit_bbox_to_gray(analysis_bbox, gray.shape)
        header_anchor_xs = _detect_header_frame_anchor_xs(gray, anchor_bbox)
        detection = _run_header_detection_search(search_request, header_anchor_xs)
        if detection is not None and _header_detection_is_better(detection, best_detection, analysis_bbox):
            best_detection = detection

    return best_detection


def find_best_header_frame_detection_for_still_from_source(
    frame_nr: int,
    source,
    row_offsets: tuple[int, ...] = tuple(range(17)),
    accept=None,
    stop_on=None,
) -> HeaderFrameDetection | None:
    def _is_better_still_detection(
        candidate: HeaderFrameDetection,
        current: HeaderFrameDetection | None,
    ) -> bool:
        if current is None:
            return True
        candidate_key = (
            candidate.parsed.type_code != 4,
            candidate.score,
            candidate.verified_block_count,
            len(candidate.block_indices),
        )
        current_key = (
            current.parsed.type_code != 4,
            current.score,
            current.verified_block_count,
            len(current.block_indices),
        )
        return candidate_key > current_key

    gray = source.load_gray(frame_nr)
    active_bbox = _find_active_bbox_from_gray(gray)
    candidate_bboxes: list[tuple[int, int, int, int]] = []

    full_bbox = (0, 0, gray.shape[1], gray.shape[0])
    full_frame_anchor_xs = _detect_header_frame_anchor_xs_by_scan(gray, full_bbox)
    if full_frame_anchor_xs is not None:
        had_sync_anchor_xs = hasattr(source, "sync_anchor_xs")
        previous_sync_anchor_xs = getattr(source, "sync_anchor_xs", None)
        try:
            source.sync_anchor_xs = full_frame_anchor_xs
            quick_detection = find_best_header_frame_detection_from_source(
                frame_nr=frame_nr,
                sync_frame_nr=frame_nr,
                source=source,
                analysis_bbox=full_bbox,
                radius=0,
                row_offsets=SECONDARY_HEADER_ROW_OFFSETS,
                accept=accept,
                stop_on=stop_on,
                resync_header_frame=False,
            )
        finally:
            if had_sync_anchor_xs:
                source.sync_anchor_xs = previous_sync_anchor_xs
            else:
                delattr(source, "sync_anchor_xs")
        if quick_detection is not None and header_detection_is_acceptable(quick_detection):
            return quick_detection
        if active_bbox == full_bbox and gray.shape[1] != 720:
            candidate_bboxes.append(full_bbox)

    fitted_active_bbox = _fit_bbox_to_gray(active_bbox, gray.shape)
    if gray.shape[0] <= _constants.FRAME_HEIGHT + 16:
        candidate_bboxes.append(fitted_active_bbox)
    else:
        with suppress(ValueError):
            candidate_bboxes.append(derive_analysis_bbox_from_array(gray, sync_bbox=active_bbox))
        candidate_bboxes.append(fitted_active_bbox)

    best_detection: HeaderFrameDetection | None = None
    for analysis_bbox in dict.fromkeys(candidate_bboxes):
        detection = find_header_detection_near_bbox_from_source(
            source=source,
            frame_nr=frame_nr,
            sync_frame_nr=frame_nr,
            analysis_bbox=analysis_bbox,
            accept=accept,
            stop_on=stop_on,
        )
        if detection is None:
            continue
        if _is_better_still_detection(detection, best_detection):
            best_detection = detection
        if detection.parsed.type_code != 4 and header_detection_is_acceptable(detection):
            return detection

    return best_detection


def find_header_detection_near_bbox_from_source(
    source,
    frame_nr: int,
    sync_frame_nr: int,
    analysis_bbox: tuple[int, int, int, int],
    *,
    accept=None,
    stop_on=None,
) -> HeaderFrameDetection | None:
    _preloaded_frames: dict[tuple[int, int, int, int], object] = {}

    resolved_accept = header_detection_is_acceptable if accept is None else accept
    resolved_stop_on = header_detection_is_strong if stop_on is None else stop_on

    def _call(*, analysis_bbox, radius, row_offsets, resync_header_frame=True):
        return find_best_header_frame_detection_from_source(
            frame_nr=frame_nr,
            sync_frame_nr=sync_frame_nr,
            source=source,
            analysis_bbox=analysis_bbox,
            radius=radius,
            row_offsets=row_offsets,
            accept=resolved_accept,
            stop_on=resolved_stop_on,
            preloaded_frames=_preloaded_frames,
            resync_header_frame=resync_header_frame,
        )

    def _shift_bbox(bbox: tuple[int, int, int, int], dx: int, dy: int) -> tuple[int, int, int, int]:
        left, top, right, bottom = bbox
        return (left + dx, top + dy, right + dx, bottom + dy)

    search_plans = (
        (PRIMARY_HEADER_SEARCH_RADIUS, PRIMARY_HEADER_ROW_OFFSETS),
        (SECONDARY_HEADER_SEARCH_RADIUS, SECONDARY_HEADER_ROW_OFFSETS),
    )

    best_detection: HeaderFrameDetection | None = None

    for index, (radius, row_offsets) in enumerate(search_plans):
        detection = _call(
            analysis_bbox=analysis_bbox,
            radius=radius,
            row_offsets=row_offsets,
        )
        if detection is None:
            continue
        if best_detection is None or detection.score > best_detection.score:
            best_detection = detection
        if index == 0 and resolved_accept(detection):
            return detection
        if resolved_stop_on(detection):
            return detection

    for dx, dy in TARGETED_HEADER_OFFSETS:
        shifted_bbox = _shift_bbox(analysis_bbox, dx=dx, dy=dy)
        detection = _call(
            analysis_bbox=shifted_bbox,
            radius=0,
            row_offsets=FALLBACK_HEADER_ROW_OFFSETS,
        )
        if detection is None:
            continue
        if best_detection is None or detection.score > best_detection.score:
            best_detection = detection
        if resolved_accept(detection):
            return detection
        if resolved_stop_on(detection):
            return detection

    detection = _call(
        analysis_bbox=analysis_bbox,
        radius=FALLBACK_HEADER_SEARCH_RADIUS,
        row_offsets=FALLBACK_HEADER_ROW_OFFSETS,
    )
    if detection is not None and (best_detection is None or detection.score > best_detection.score):
        best_detection = detection
    return best_detection
