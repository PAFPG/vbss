from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import constants as _constants
from .block_decode import DecodedBlock, decode_frame_blocks
from .constants import BLOCKS_PER_TRACK, SECTORS_PER_TRACK, TRACK_REPEAT_COUNT
from .floppy_restore import assemble_track_from_blocks, block_candidate_score, decode_track_sectors
from .frame_classifier import FrameKind, classify_grid_sample, make_classifier_grid, sample_binary_frame
from .header_decode import (
    HeaderFrameDetection,
    find_header_detection_near_bbox_from_source,
    header_detection_is_acceptable,
    header_detection_is_strong,
)
from .png_input import (
    FrameSource,
    anchor_xs_to_analysis_bbox,
    detect_vbs_top_white_marker_shift,
    nonzero_bbox,
    refine_bbox_top_to_first_white_row,
)
from .sync_scan import (
    detect_data_band_anchor_xs_from_array,
    detect_fast_sync_from_array,
    detect_fast_sync_from_mask,
    detect_sync_anchor_xs_from_array,
)

DATA_FRAME_CLASSIFY_ROW_OFFSETS = tuple(range(17))
DATA_FRAME_MIN_CHECKSUM_BLOCKS = 2
FAST_FILESYSTEM_TYPE_CODES = frozenset((5, 6))
STANDARD_FILESYSTEM_TYPE_CODE = 1


def _data_frame_min_present_blocks() -> int:
    return max(6, _constants.BLOCKS_PER_FRAME // 2)


@dataclass(frozen=True)
class SequenceAnalysisResult:
    video_dir: Path
    sync_frames: tuple[int, ...]
    anchor_xs: tuple[int, int, int, int]
    approx_y0: int
    approx_y1: int
    header_frame: int
    header: HeaderFrameDetection
    data_sync_frames: tuple[int, ...]
    first_data_frame: int | None
    data_decode: DataDecodeAlignment | None
    top_white_marker_shift: int = 0
    interrupted: bool = False
    interrupted_frame: int | None = None

    def to_analysis_bbox(self) -> tuple[int, int, int, int]:
        return anchor_xs_to_analysis_bbox(self.anchor_xs, self.approx_y0, self.approx_y1)


@dataclass(frozen=True)
class DataDecodeAlignment:
    start_frame: int
    anchor_xs: tuple[int, int, int, int]
    y0: int
    y1: int
    row_offset: int
    frames: int
    present_blocks: tuple[int, ...]
    missing_blocks: tuple[int, ...]
    checksum_blocks: int
    bbox: tuple[int, int, int, int] | None = None

    def to_analysis_bbox(self) -> tuple[int, int, int, int]:
        if self.bbox is not None:
            return self.bbox
        return anchor_xs_to_analysis_bbox(self.anchor_xs, self.y0, self.y1)


@dataclass(frozen=True)
class FrameClassification:
    kind: str
    row_offset: int | None = None
    present_blocks: int = 0
    checksum_blocks: int = 0


def _content_bbox_from_gray(gray: np.ndarray) -> tuple[int, int, int, int] | None:
    return nonzero_bbox(gray > 0)


def _fast_header_frame_kind(gray: np.ndarray, analysis_bbox: tuple[int, int, int, int]) -> FrameKind:
    sample = sample_binary_frame(gray > 0, make_classifier_grid(analysis_bbox))
    return classify_grid_sample(sample, make_classifier_grid(analysis_bbox)).kind


def resolve_sync_anchor_xs_from_source(
    source: FrameSource,
    frame_numbers: tuple[int, ...],
    analysis_bbox: tuple[int, int, int, int],
) -> tuple[int, int, int, int] | None:
    anchor_samples: list[tuple[int, int, int, int]] = []
    for frame_nr in frame_numbers:
        anchors = detect_sync_anchor_xs_from_array(source.load_gray(frame_nr), analysis_bbox)
        if anchors is not None:
            anchor_samples.append(anchors)
    if not anchor_samples:
        # Detection failed — preserve any existing anchor_xs on the source rather than
        # discarding it.  This prevents successfully-latched anchors (from an earlier
        # sync/header phase) from being overwritten with None when data-sync frames
        # cannot be analysed (e.g. when the leftmost carrier column is cut off).
        return getattr(source, "sync_anchor_xs", None)
    averaged = np.rint(np.mean(np.array(anchor_samples, dtype=np.float64), axis=0)).astype(int)
    return tuple(int(value) for value in averaged)


def refine_analysis_bbox_from_source(
    source: FrameSource,
    frame_nr: int,
    *,
    gray: np.ndarray,
    analysis_bbox: tuple[int, int, int, int],
    x_shifts: tuple[int, ...] = (0,),
    y_shifts: tuple[int, ...] = (0, 1, -1),
) -> tuple[int, int, int, int]:
    is_video_source = bool(getattr(source, "supports_time_range", False))

    def _shift_and_clamp_bbox(bbox: tuple[int, int, int, int], dx: int, dy: int) -> tuple[int, int, int, int]:
        left, top, right, bottom = bbox
        height, width = gray.shape
        bbox_width = right - left
        bbox_height = bottom - top
        max_left = max(0, width - bbox_width)
        max_top = max(0, height - bbox_height)
        shifted_left = min(max(left + dx, 0), max_left)
        shifted_top = min(max(top + dy, 0), max_top)
        return (
            shifted_left,
            shifted_top,
            shifted_left + bbox_width,
            shifted_top + bbox_height,
        )

    scanned_bbox = refine_bbox_top_to_first_white_row(gray, analysis_bbox, already_binary=is_video_source)
    best_bbox = scanned_bbox
    best_key: tuple[int, int, int, int, int] | None = None
    for dx in x_shifts:
        for dy in y_shifts:
            shifted_bbox = _shift_and_clamp_bbox(scanned_bbox, dx, dy)
            classification = _classify_frame_type(
                source,
                frame_nr,
                gray=gray,
                analysis_bbox=shifted_bbox,
            )
            candidate_key = (
                1 if classification.kind == "data" else 0,
                classification.checksum_blocks,
                classification.present_blocks,
                -abs(dy),
                -abs(dx),
            )
            if best_key is None or candidate_key > best_key:
                best_key = candidate_key
                best_bbox = shifted_bbox
    return best_bbox


def _analysis_bbox_from_content_bbox(
    content_bbox: tuple[int, int, int, int],
    gray_shape: tuple[int, int],
) -> tuple[int, int, int, int]:
    left, top, _, _ = content_bbox
    image_height, image_width = gray_shape
    target_width = _constants.CENTER_CROP_2X_WIDTH
    max_left = max(0, image_width - target_width)
    max_top = max(0, image_height - _constants.CENTER_CROP_2X_HEIGHT)
    clamped_left = min(max(left, 0), max_left)
    clamped_top = min(max(top, 0), max_top)
    return (
        clamped_left,
        clamped_top,
        clamped_left + target_width,
        clamped_top + _constants.CENTER_CROP_2X_HEIGHT,
    )


def _adjust_bbox_for_vbs_top_white_marker(
    source: FrameSource,
    gray: np.ndarray,
    bbox: tuple[int, int, int, int],
    *,
    frame_nr: int,
    apply_shift: bool,
    emit_event,
) -> tuple[tuple[int, int, int, int], int]:
    is_video_source = bool(getattr(source, "supports_time_range", False))
    marker_shift = detect_vbs_top_white_marker_shift(gray, bbox, already_binary=is_video_source)
    if marker_shift <= 0:
        return bbox, 0
    if not apply_shift:
        return bbox, marker_shift
    left, top, right, bottom = bbox
    height = bottom - top
    max_top = max(0, gray.shape[0] - height)
    shifted_top = min(top + marker_shift, max_top)
    adjusted_bbox = bbox if shifted_top == top else (left, shifted_top, right, shifted_top + height)
    applied_shift = adjusted_bbox[1] - bbox[1]
    if applied_shift > 0:
        emit_event(frame_nr, f"Detected VBS top white marker: shifting y0 by +{applied_shift} px")
    return adjusted_bbox, applied_shift


def _decode_track_quality(
    source: FrameSource,
    start_frame: int,
    alignment: DataDecodeAlignment,
    frame_count: int | None = None,
) -> tuple[int, tuple[int, ...]]:
    if frame_count is None:
        frame_count = _constants.FRAMES_PER_TRACK * TRACK_REPEAT_COUNT
    decoded_blocks = []
    is_video_source = bool(getattr(source, "supports_time_range", False))
    for frame_number in range(start_frame, start_frame + frame_count):
        gray = source.load_gray(frame_number)
        bbox = refine_bbox_top_to_first_white_row(gray, alignment.to_analysis_bbox(), already_binary=is_video_source)
        loaded = source.build_loaded_frame(
            frame_number,
            gray,
            bbox,
            anchor_xs=alignment.anchor_xs,
            already_binary=is_video_source,
        )
        decoded_blocks.extend(decode_frame_blocks(loaded, row_offset=alignment.row_offset))

    # Alignment scoring should measure the raw decode quality only.
    # Running repair here is both expensive and can hide the true quality signal.
    assembled = assemble_track_from_blocks(tuple(decoded_blocks), repair=False)
    sectors = decode_track_sectors(assembled.raw_track)
    good_sectors = sum(1 for sector in sectors if sector.checksum_ok)
    track_numbers = tuple(sorted({sector.track_nr for sector in sectors if 0 <= sector.track_nr < 160}))
    return good_sectors, track_numbers


def _refine_floppy_first_data_frame(
    source: FrameSource,
    *,
    first_data_frame: int,
    analysis_bbox: tuple[int, int, int, int],
    preferred_row_offset: int,
    max_frame_number: int,
    emit_event,
) -> tuple[int, DataDecodeAlignment]:
    stride = _constants.FRAMES_PER_TRACK * TRACK_REPEAT_COUNT
    candidate_starts = [first_data_frame]
    for stride_count in (1, 2):
        candidate_start = first_data_frame + stride * stride_count
        if candidate_start + stride - 1 > max_frame_number:
            break
        candidate_starts.append(candidate_start)

    candidates: list[tuple[int, DataDecodeAlignment, int, tuple[int, ...]]] = []

    def expected_next_track(track_nr: int) -> int | None:
        if track_nr < 0 or track_nr >= 160:
            return None
        if track_nr % 2:
            return track_nr - 1
        next_track = track_nr + 3
        return next_track if next_track < 160 else None

    for candidate_start in candidate_starts:
        alignment = find_data_decode_alignment(
            source=source,
            start_frame=candidate_start,
            analysis_bbox=analysis_bbox,
            max_top_shift=2,
            max_x_shift=16,
            row_offsets=(preferred_row_offset,),
            preferred_row_offset=preferred_row_offset,
        )
        good_sectors, track_numbers = _decode_track_quality(
            source=source,
            start_frame=candidate_start,
            alignment=alignment,
        )
        emit_event(
            candidate_start,
            f"First-data candidate: blocks={len(alignment.present_blocks)}/{BLOCKS_PER_TRACK} "
            f"checksum={alignment.checksum_blocks}/{BLOCKS_PER_TRACK} sectors={good_sectors}/{SECTORS_PER_TRACK} "
            f"tracks={track_numbers or ('none',)}",
        )

        candidates.append((candidate_start, alignment, good_sectors, track_numbers))

    best_start: int | None = None
    best_alignment: DataDecodeAlignment | None = None
    best_score: tuple[int, ...] | None = None

    for candidate_index, (candidate_start, alignment, good_sectors, track_numbers) in enumerate(candidates):
        single_track = len(track_numbers) == 1
        next_good_sequence = 0
        expected_next_sequence = 0
        # The track numbers of two consecutive candidates follow the recording order even when the
        # single raw decode pass misses sectors, so the earliest such candidate starts a real track.
        expected_track_order = 0
        if candidate_index + 1 < len(candidates):
            _next_start, next_alignment, next_good_sectors, next_track_numbers = candidates[candidate_index + 1]
            if (
                single_track
                and len(next_track_numbers) == 1
                and expected_next_track(track_numbers[0]) == next_track_numbers[0]
            ):
                expected_track_order = 1
            if (
                good_sectors == SECTORS_PER_TRACK
                and next_good_sectors == SECTORS_PER_TRACK
                and single_track
                and len(next_track_numbers) == 1
                and next_track_numbers[0] != track_numbers[0]
            ):
                next_good_sequence = 1
                if expected_next_track(track_numbers[0]) == next_track_numbers[0]:
                    expected_next_sequence = 1
        candidate_score = (
            expected_track_order,
            -candidate_index if expected_track_order else 0,
            expected_next_sequence,
            next_good_sequence,
            good_sectors,
            -candidate_index,
            alignment.checksum_blocks,
            len(alignment.present_blocks),
        )
        if best_score is None or candidate_score > best_score:
            best_start = candidate_start
            best_alignment = alignment
            best_score = candidate_score

    if best_start is None or best_alignment is None:
        raise ValueError(f"could not determine data decode alignment for {source.video_dir}")
    if best_start != first_data_frame:
        emit_event(best_start, f"Adjusted first data frame: {first_data_frame} -> {best_start}")
    return best_start, best_alignment


def _resolve_data_decode_anchor_xs(
    source: FrameSource,
    *,
    gray: np.ndarray,
    analysis_bbox: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    source_anchor_xs: tuple[int, int, int, int] | None = getattr(source, "sync_anchor_xs", None)
    if source_anchor_xs is None:
        source_anchor_xs = detect_sync_anchor_xs_from_array(gray, analysis_bbox)
    if source_anchor_xs is None:
        source_anchor_xs = detect_data_band_anchor_xs_from_array(gray, analysis_bbox)
    if source_anchor_xs is None:
        raise ValueError(f"could not detect anchor_xs for data decode alignment in {source.video_dir}")
    return source_anchor_xs


def _build_alignment_candidate(
    *,
    start_frame: int,
    anchor_xs: tuple[int, int, int, int],
    candidate_bbox: tuple[int, int, int, int],
    row_offset: int,
    loaded_frames: list,
) -> tuple[DataDecodeAlignment, tuple[int, int, int, float]]:
    best_blocks: dict[int, tuple[tuple[int, int, int, float, float], DecodedBlock]] = {}
    frames_used = len(loaded_frames)
    for loaded_index, loaded in enumerate(loaded_frames, start=1):
        for block in decode_frame_blocks(loaded, row_offset=row_offset):
            block_number = block.normalized_block_number
            if not block.normalized_header_is_expected:
                continue
            if block_number < 0 or block_number >= BLOCKS_PER_TRACK:
                continue
            score = block_candidate_score(block)
            current = best_blocks.get(block_number)
            if current is None or score > current[0]:
                best_blocks[block_number] = (score, block)
        if len(best_blocks) == BLOCKS_PER_TRACK:
            frames_used = loaded_index
            break

    present_blocks = tuple(sorted(best_blocks))
    missing_blocks = tuple(index for index in range(BLOCKS_PER_TRACK) if index not in best_blocks)
    checksum_blocks = sum(1 for score, _ in best_blocks.values() if score[0])
    plausibility_sum = sum(score[4] for score, _ in best_blocks.values())
    return (
        DataDecodeAlignment(
            start_frame=start_frame,
            anchor_xs=anchor_xs,
            y0=candidate_bbox[1],
            y1=candidate_bbox[3],
            row_offset=row_offset,
            frames=frames_used,
            present_blocks=present_blocks,
            missing_blocks=missing_blocks,
            checksum_blocks=checksum_blocks,
            bbox=candidate_bbox,
        ),
        (len(present_blocks), checksum_blocks, -frames_used, plausibility_sum),
    )


def _find_best_alignment_for_bbox(
    *,
    source: FrameSource,
    start_frame: int,
    frame_numbers: tuple[int, ...],
    gray_frames: dict[int, np.ndarray],
    bbox: tuple[int, int, int, int],
    anchor_xs: tuple[int, int, int, int],
    is_video_source: bool,
    candidate_row_offsets: tuple[int, ...],
) -> tuple[DataDecodeAlignment | None, tuple[int, int, int, float] | None]:
    per_frame_bboxes = [
        refine_bbox_top_to_first_white_row(gray_frames[frame_number], bbox, already_binary=is_video_source)
        for frame_number in frame_numbers
    ]
    loaded_frames = [
        source.build_loaded_frame(
            frame_number,
            gray_frames[frame_number],
            per_frame_bboxes[index],
            anchor_xs=anchor_xs,
            already_binary=is_video_source,
        )
        for index, frame_number in enumerate(frame_numbers)
    ]
    candidate_bbox = per_frame_bboxes[0]
    best_alignment: DataDecodeAlignment | None = None
    best_score: tuple[int, int, int, float] | None = None
    for row_offset in candidate_row_offsets:
        candidate, candidate_score = _build_alignment_candidate(
            start_frame=start_frame,
            anchor_xs=anchor_xs,
            candidate_bbox=candidate_bbox,
            row_offset=row_offset,
            loaded_frames=loaded_frames,
        )
        if best_score is None or candidate_score > best_score:
            best_score = candidate_score
            best_alignment = candidate
    return best_alignment, best_score


def _find_best_fixed_y0_alignment(
    *,
    source: FrameSource,
    start_frame: int,
    frame_numbers: tuple[int, ...],
    gray_frames: dict[int, np.ndarray],
    analysis_bbox: tuple[int, int, int, int],
    anchor_xs: tuple[int, int, int, int],
    is_video_source: bool,
    row_offset: int,
    best_alignment: DataDecodeAlignment | None,
    best_score: tuple[int, int, int, float] | None,
) -> tuple[DataDecodeAlignment | None, tuple[int, int, int, float] | None]:
    gray_shape = gray_frames[frame_numbers[0]].shape
    left, base_top, right, base_bottom = analysis_bbox
    bbox_height = base_bottom - base_top
    image_height = gray_shape[0]
    slot_height = max(8, int(round(17.0 * image_height / 272.0)))
    for direction in (-1, 1):
        previous_count = 0
        start_step = 0 if direction == -1 else 1
        for step in range(start_step, slot_height + 1):
            y0_try = base_top + direction * step
            if y0_try < 0 or y0_try + bbox_height > image_height:
                break
            fixed_bbox = _clamp_bbox_to_image_bounds((left, y0_try, right, y0_try + bbox_height), gray_shape)
            loaded_frames = [
                source.build_loaded_frame(
                    frame_number,
                    gray_frames[frame_number],
                    fixed_bbox,
                    anchor_xs=anchor_xs,
                    already_binary=is_video_source,
                )
                for frame_number in frame_numbers
            ]
            candidate, candidate_score = _build_alignment_candidate(
                start_frame=start_frame,
                anchor_xs=anchor_xs,
                candidate_bbox=fixed_bbox,
                row_offset=row_offset,
                loaded_frames=loaded_frames,
            )
            if best_score is None or candidate_score > best_score:
                best_score = candidate_score
                best_alignment = candidate
            present_count = len(candidate.present_blocks)
            if previous_count > 0 and present_count < previous_count:
                break
            previous_count = present_count
            if best_score is not None and best_score[0] == BLOCKS_PER_TRACK:
                return best_alignment, best_score
    return best_alignment, best_score


def _retune_data_only_first_data_frame(
    source: FrameSource,
    *,
    first_data_frame: int,
    analysis_bbox: tuple[int, int, int, int],
    preferred_row_offset: int,
    min_frame_number: int,
    max_frame_number: int,
    emit_event,
) -> tuple[int, DataDecodeAlignment]:
    stride = _constants.FRAMES_PER_TRACK * TRACK_REPEAT_COUNT
    window_start = max(min_frame_number, first_data_frame - 2 * stride)
    window_end = min(max_frame_number, first_data_frame + stride - 1)

    def expected_next_track(track_nr: int) -> int | None:
        if track_nr < 0 or track_nr >= 160:
            return None
        if track_nr % 2:
            return track_nr - 1
        next_track = track_nr + 3
        return next_track if next_track < 160 else None

    probe_results: dict[int, tuple[DataDecodeAlignment, int, tuple[int, ...]]] = {}
    for candidate_start in range(window_start, window_end + 1):
        try:
            alignment = find_data_decode_alignment(
                source=source,
                start_frame=candidate_start,
                analysis_bbox=analysis_bbox,
                max_frames=1,
                # The retune probe only needs to compare stride phase. Re-searching
                # the full x/y geometry for every nearby frame is what makes the
                # "Analyzing frames" phase expensive on compressed video.
                max_top_shift=0,
                max_x_shift=0,
                row_offsets=(preferred_row_offset,),
                preferred_row_offset=preferred_row_offset,
            )
        except ValueError:
            continue

        good_sectors, track_numbers = _decode_track_quality(
            source=source,
            start_frame=candidate_start,
            alignment=alignment,
            frame_count=1,
        )
        probe_results[candidate_start] = (alignment, good_sectors, track_numbers)

    if not probe_results:
        raise ValueError(f"could not determine data decode alignment for {source.video_dir}")

    best_start: int | None = None
    best_score: tuple[int, int, int, int, int, int, int] | None = None

    for candidate_start, (alignment, good_sectors, track_numbers) in probe_results.items():
        single_track = len(track_numbers) == 1
        next_good_sequence = 0
        expected_next_sequence = 0
        next_result = probe_results.get(candidate_start + stride)
        if next_result is not None and good_sectors == SECTORS_PER_TRACK and single_track:
            _next_alignment, next_good_sectors, next_track_numbers = next_result
            if (
                next_good_sectors == SECTORS_PER_TRACK
                and len(next_track_numbers) == 1
                and next_track_numbers[0] != track_numbers[0]
            ):
                next_good_sequence = 1
                if expected_next_track(track_numbers[0]) == next_track_numbers[0]:
                    expected_next_sequence = 1

        candidate_score = (
            expected_next_sequence,
            next_good_sequence,
            good_sectors,
            int(single_track),
            alignment.checksum_blocks,
            len(alignment.present_blocks),
            -candidate_start,
        )
        if best_score is None or candidate_score > best_score:
            best_start = candidate_start
            best_score = candidate_score

    assert best_start is not None
    best_alignment = find_data_decode_alignment(
        source=source,
        start_frame=best_start,
        analysis_bbox=analysis_bbox,
        max_top_shift=2,
        max_x_shift=16,
        row_offsets=(preferred_row_offset,),
        preferred_row_offset=preferred_row_offset,
    )
    if best_start != first_data_frame:
        emit_event(best_start, f"Adjusted first data frame: {first_data_frame} -> {best_start}")
    return best_start, best_alignment


def _is_fast_filesystem_header(detection: HeaderFrameDetection) -> bool:
    return detection.parsed.type_code in FAST_FILESYSTEM_TYPE_CODES


def _is_standard_filesystem_header(detection: HeaderFrameDetection) -> bool:
    return detection.parsed.type_code == STANDARD_FILESYSTEM_TYPE_CODE


def _fast_filesystem_data_decode(
    *,
    first_data_frame: int,
    anchor_xs: tuple[int, int, int, int],
    analysis_bbox: tuple[int, int, int, int],
    row_offset: int,
    frames: int,
) -> DataDecodeAlignment:
    return DataDecodeAlignment(
        start_frame=first_data_frame,
        anchor_xs=anchor_xs,
        y0=analysis_bbox[1],
        y1=analysis_bbox[3],
        row_offset=row_offset,
        frames=frames,
        present_blocks=(),
        missing_blocks=(),
        checksum_blocks=0,
        bbox=analysis_bbox,
    )


def _classify_frame_type(
    source: FrameSource,
    frame_nr: int,
    *,
    gray: np.ndarray,
    analysis_bbox: tuple[int, int, int, int] | None = None,
) -> FrameClassification:
    is_video_source = bool(getattr(source, "supports_time_range", False))
    sync_detection = detect_fast_sync_from_mask(gray > 0) if is_video_source else detect_fast_sync_from_array(gray)
    if sync_detection is not None:
        return FrameClassification(kind="sync")

    if analysis_bbox is None:
        return FrameClassification(kind="other")

    label_getter = getattr(source, "label", None)
    load_frame_fn = getattr(source, "load_frame", None)
    if not callable(load_frame_fn):
        return FrameClassification(kind="other")

    refined_bbox = refine_bbox_top_to_first_white_row(gray, analysis_bbox, already_binary=is_video_source)
    if callable(label_getter):
        loaded = source.build_loaded_frame(
            frame_nr,
            gray,
            refined_bbox,
            anchor_xs=getattr(source, "sync_anchor_xs", None),
            already_binary=is_video_source,
        )
    else:
        loaded = load_frame_fn(frame_nr, refined_bbox)
    best_row_offset: int | None = None
    best_score: tuple[int, int, float] | None = None

    for row_offset in DATA_FRAME_CLASSIFY_ROW_OFFSETS:
        present_blocks: set[int] = set()
        checksum_blocks = 0
        plausibility_sum = 0.0

        for block in decode_frame_blocks(loaded, row_offset=row_offset):
            block_number = block.normalized_block_number
            if not block.normalized_header_is_expected:
                continue
            if block_number < 0 or block_number >= BLOCKS_PER_TRACK:
                continue
            present_blocks.add(block_number)
            if block.normalized_checksum_matches:
                checksum_blocks += 1
            plausibility_sum += block.plausibility_score

        candidate_score = (len(present_blocks), checksum_blocks, plausibility_sum)
        if best_score is None or candidate_score > best_score:
            best_score = candidate_score
            best_row_offset = row_offset

    if best_score is None:
        return FrameClassification(kind="other")

    present_count, checksum_count, _ = best_score
    if present_count >= _data_frame_min_present_blocks() and checksum_count >= DATA_FRAME_MIN_CHECKSUM_BLOCKS:
        return FrameClassification(
            kind="data",
            row_offset=best_row_offset,
            present_blocks=present_count,
            checksum_blocks=checksum_count,
        )

    return FrameClassification(
        kind="other",
        row_offset=best_row_offset,
        present_blocks=present_count,
        checksum_blocks=checksum_count,
    )


def _find_header_detection_from_source(
    source: FrameSource,
    frame_nr: int,
    sync_frame_nr: int,
    analysis_bbox: tuple[int, int, int, int],
) -> HeaderFrameDetection | None:
    return find_header_detection_near_bbox_from_source(
        source=source,
        frame_nr=frame_nr,
        sync_frame_nr=sync_frame_nr,
        analysis_bbox=analysis_bbox,
        accept=header_detection_is_acceptable,
        stop_on=header_detection_is_strong,
    )


def _clamp_bbox_to_image_bounds(
    bbox: tuple[int, int, int, int],
    gray_shape: tuple[int, int],
) -> tuple[int, int, int, int]:
    left, top, right, bottom = bbox
    image_height, image_width = gray_shape
    width = right - left
    height = bottom - top
    if width > image_width or height > image_height:
        raise ValueError(f"bbox size {(width, height)} exceeds image bounds {(image_width, image_height)}")
    max_left = image_width - width
    max_top = image_height - height
    clamped_left = min(max(left, 0), max_left)
    clamped_top = min(max(top, 0), max_top)
    return (clamped_left, clamped_top, clamped_left + width, clamped_top + height)


def _iter_data_decode_bboxes(
    base_bbox: tuple[int, int, int, int],
    max_top_shift: int = 8,
    max_x_shift: int = 0,
    gray_shape: tuple[int, int] | None = None,
):
    left, top, right, bottom = base_bbox
    height = bottom - top
    width = right - left
    x_shifts = list(range(0, max_x_shift + 1)) + list(range(-1, -max_x_shift - 1, -1))
    seen: set[tuple[int, int, int, int]] = set()
    for top_shift in range(0, max_top_shift + 1):
        shifted_top = top + top_shift
        for x_shift in x_shifts:
            shifted_left = left + x_shift
            bbox = (shifted_left, shifted_top, shifted_left + width, shifted_top + height)
            if gray_shape is not None:
                bbox = _clamp_bbox_to_image_bounds(bbox, gray_shape)
            if bbox in seen:
                continue
            seen.add(bbox)
            yield bbox


def find_data_decode_alignment(
    source: FrameSource,
    start_frame: int,
    analysis_bbox: tuple[int, int, int, int],
    max_frames: int | None = None,
    max_top_shift: int = 8,
    max_x_shift: int = 0,
    row_offsets: tuple[int, ...] | None = None,
    preferred_row_offset: int | None = None,
) -> DataDecodeAlignment:
    if max_frames is None:
        max_frames = _constants.FRAMES_PER_TRACK * TRACK_REPEAT_COUNT
    frame_numbers = tuple(range(start_frame, start_frame + max_frames))
    is_video_source = bool(getattr(source, "supports_time_range", False))
    gray_frames = {frame_number: source.load_gray(frame_number) for frame_number in frame_numbers}
    gray_shape = gray_frames[start_frame].shape
    source_anchor_xs = _resolve_data_decode_anchor_xs(
        source,
        gray=gray_frames[start_frame],
        analysis_bbox=analysis_bbox,
    )

    candidate_row_offsets = tuple(range(17)) if row_offsets is None else row_offsets
    best_alignment: DataDecodeAlignment | None = None
    best_score: tuple[int, int, int, float] | None = None

    for bbox in _iter_data_decode_bboxes(
        analysis_bbox,
        max_top_shift=max_top_shift,
        max_x_shift=max_x_shift,
        gray_shape=gray_shape,
    ):
        first_refined_top = refine_bbox_top_to_first_white_row(
            gray_frames[frame_numbers[0]],
            bbox,
            already_binary=is_video_source,
        )[1]
        if first_refined_top - bbox[1] > 5:
            break
        candidate_alignment, candidate_score = _find_best_alignment_for_bbox(
            source=source,
            start_frame=start_frame,
            frame_numbers=frame_numbers,
            gray_frames=gray_frames,
            bbox=bbox,
            anchor_xs=source_anchor_xs,
            is_video_source=is_video_source,
            candidate_row_offsets=candidate_row_offsets,
        )
        if candidate_score is not None and (best_score is None or candidate_score > best_score):
            best_score = candidate_score
            best_alignment = candidate_alignment

        if best_score is not None and best_score[0] == BLOCKS_PER_TRACK:
            break

    if best_score is None or best_score[0] == 0:
        best_alignment, best_score = _find_best_fixed_y0_alignment(
            source=source,
            start_frame=start_frame,
            frame_numbers=frame_numbers,
            gray_frames=gray_frames,
            analysis_bbox=analysis_bbox,
            anchor_xs=source_anchor_xs,
            is_video_source=is_video_source,
            row_offset=candidate_row_offsets[0],
            best_alignment=best_alignment,
            best_score=best_score,
        )

    if best_alignment is None:
        raise ValueError(f"could not determine data decode alignment for {source.video_dir}")
    return best_alignment
