from __future__ import annotations

import math
import sys
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from . import constants as _constants
from ._block_repair import BlockRepairOptions, repair_block_candidates, repair_frame_headers
from ._cancellation import DecodeCancelled, raise_if_cancelled
from ._file_sampling import FileSamplingJitter, sample_file_frame_jitter
from ._fs_tree import (  # noqa: F401
    DIR_RECORD_SIZE,
    ERRF_COMMENT,
    FILE_RECORD_SIZE,
    FileBackupDirectory,
    FileBackupFile,
    _collect_file_recovery_stats,
    _count_recovered_tree,
    _count_tree,
    _covered_prefix_length,
    _fmt_frame_prefix,
    _fmt_frame_span,
    _format_tree_metadata_lines,
    _print_interrupted_backup_notice,
    _print_restore_table,
    _report_decoded_tree,
    _should_log_restore_details,
    _write_tree_contents,
    parse_tree_chunks,
)
from ._sequence_reporters import _FastChunkProgressDisplay
from ._summary_formatting import _score_basis_points
from ._vbs_file_dump import (
    FILE_SECTION_PAYLOAD,
    FILE_SECTION_TREE,
    VbsFileBlockRepair,
    VbsFileChunkReport,
    VbsFileFrameReport,
    file_frame_effective_blocks,
)
from .block_decode import DecodedBlock, decode_frame_blocks
from .console_colors import _fmt_elapsed, _fmt_time_taken, _paint, _progress_message
from .floppy_restore import block_candidate_score
from .png_input import carrier_column_geometry, refine_bbox_top_to_first_white_row
from .reed_solomon import RS_K, RS_N, RS_NUMCW, rs_correct_chunk
from .sync_scan import detect_fast_data_anchor_xs_from_array

if TYPE_CHECKING:
    from .png_input import FrameSource
    from .sequence_analysis import SequenceAnalysisResult


MAX_BLOCK_NUMBER = 4095
MIN_CHUNK_PREFIX_BLOCKS = 16
DEFAULT_ALIGNMENT_SEARCH_FRAMES = 300
FAST_DATA_BASE_OFFSET = 4_000_000
RS_CHUNK_HEADER_BYTES = b"\x81\x85\x89\x91\xa1\xb7\x33\xaa\xaa"
RS_EMPTY_LINE = b"\xff\xff\xff"


class _ChunkDecodeProgressDisplay:
    def __init__(
        self,
        source: FrameSource,
        *,
        label: str,
        show_timestamps: bool,
        show_wall_time: bool,
        start_time: float,
        stream=None,
    ) -> None:
        self._source = source
        self._label = label
        self._show_timestamps = show_timestamps
        self._show_wall_time = show_wall_time
        self._start_time = start_time
        self._stream = sys.stdout if stream is None else stream
        self._interactive = bool(getattr(self._stream, "isatty", lambda: False)())
        self._line_length = 0
        self._last_percent = -1

    def _frame_prefix(self, frame_number: int) -> str:
        return _fmt_source_frame_prefix(
            self._source,
            frame_number,
            show_timestamps=self._show_timestamps,
            show_wall_time=self._show_wall_time,
            wall_elapsed=time.perf_counter() - self._start_time,
        )

    def update(self, frame_number: int, current_index: int, total_frames: int) -> None:
        if not self._interactive or total_frames <= 0:
            return
        percent_done = current_index * 100 // total_frames
        if percent_done == self._last_percent and current_index != total_frames:
            return
        prefix = self._frame_prefix(frame_number)
        message = _paint(
            _progress_message(self._label, current_index, total_frames, stream=self._stream),
            "progress",
            stream=self._stream,
        )
        if prefix:
            message = f"{prefix} {message}"
        padded = message.ljust(self._line_length)
        self._stream.write(f"\r{padded}")
        self._stream.flush()
        self._line_length = max(self._line_length, len(message))
        self._last_percent = percent_done

    def close(self) -> None:
        if self._interactive and self._line_length:
            self._stream.write("\r" + " " * self._line_length + "\r")
            self._stream.flush()
        self._line_length = 0
        self._last_percent = -1


def _fmt_source_frame_prefix(
    source: FrameSource | None,
    frame_number: int | None,
    *,
    show_timestamps: bool,
    show_wall_time: bool = False,
    wall_elapsed: float = 0.0,
) -> str:
    if frame_number is None:
        return ""
    frame_id = (
        source.display_frame_id(frame_number)
        if (source is not None and hasattr(source, "display_frame_id"))
        else str(frame_number)
    )
    wall_text = f", +{_fmt_elapsed(wall_elapsed)} wall" if show_wall_time else ""
    if show_timestamps:
        video_time_seconds = getattr(source, "video_time_seconds", None) if source is not None else None
        vt = video_time_seconds(frame_number) if callable(video_time_seconds) else None
        if vt is not None:
            return _paint(f"[{frame_id}, {_fmt_elapsed(vt)}{wall_text}]", "timestamp")
        return ""
    if show_wall_time:
        return _paint(f"[{frame_id}, +{_fmt_elapsed(wall_elapsed)} wall]", "timestamp")
    return _paint(f"[{frame_id}]", "timestamp")


def _prefixed_status_line(prefix: str, message: str) -> str:
    return f"{prefix} {message}" if prefix else message


RS_TRAILER_LINE = b"\x44\x44\x44"
RS_HEADER_MASKS = (0xDB, 0x0F, 0xF0, 0xAA, 0x33, 0x00)
RS_RAW_CHUNK_SIZE = RS_N * RS_NUMCW
RS_CORRECTED_CHUNK_SIZE = RS_K * RS_NUMCW
RS_CHUNK_HEADER_ROW = 7
# The chunk-header preamble repeats the marker every 8 logical rows, down the whole frame.
RS_CHUNK_HEADER_CYCLE_ROWS = 8
FAST_REPEAT_COLUMN_COUNT = 11
FAST_WIDE_ANCHOR_PREFIX_COLUMNS = 8
FAST_SEGMENT_SYNC_PROBE_STEP = 8
FAST_SEGMENT_EXACT_SPLIT_THRESHOLD = 512


@dataclass(frozen=True)
class _FastRsLayout:
    frame_height: int
    block_data_rows: int
    block_data_bytes: int
    block_count: int
    top_data_start_row: int
    top_data_end_row: int
    top_trailer_row: int
    mid_header_row: int
    mid_data_start_row: int
    mid_data_end_row: int
    mid_trailer_row: int
    bottom_header_row: int
    bottom_data_start_row: int
    bottom_data_end_row: int
    alignment_row_indices: np.ndarray


@lru_cache(maxsize=2)
def _build_fast_rs_layout(frame_height: int) -> _FastRsLayout:
    block_data_rows, remainder = divmod(frame_height - 14, 3)
    if remainder != 0:
        raise ValueError(f"FAST RS frame height must satisfy 3n+14, got {frame_height}")

    top_data_start_row = 2
    top_data_end_row = top_data_start_row + block_data_rows
    top_trailer_row = top_data_end_row
    mid_header_row = top_trailer_row + 3
    mid_data_start_row = mid_header_row + 2
    mid_data_end_row = mid_data_start_row + block_data_rows
    mid_trailer_row = mid_data_end_row
    bottom_header_row = mid_trailer_row + 3
    bottom_data_start_row = bottom_header_row + 2
    bottom_data_end_row = bottom_data_start_row + block_data_rows

    alignment_row_indices = np.array(
        (
            top_trailer_row,
            top_trailer_row + 1,
            top_trailer_row + 2,
            mid_header_row,
            mid_header_row + 1,
            mid_trailer_row,
            mid_trailer_row + 1,
            mid_trailer_row + 2,
            bottom_header_row,
            bottom_header_row + 1,
        ),
        dtype=np.int32,
    )

    block_data_bytes = block_data_rows * 3
    return _FastRsLayout(
        frame_height=frame_height,
        block_data_rows=block_data_rows,
        block_data_bytes=block_data_bytes,
        block_count=math.ceil(RS_RAW_CHUNK_SIZE / block_data_bytes),
        top_data_start_row=top_data_start_row,
        top_data_end_row=top_data_end_row,
        top_trailer_row=top_trailer_row,
        mid_header_row=mid_header_row,
        mid_data_start_row=mid_data_start_row,
        mid_data_end_row=mid_data_end_row,
        mid_trailer_row=mid_trailer_row,
        bottom_header_row=bottom_header_row,
        bottom_data_start_row=bottom_data_start_row,
        bottom_data_end_row=bottom_data_end_row,
        alignment_row_indices=alignment_row_indices,
    )


def _fast_rs_layout() -> _FastRsLayout:
    return _build_fast_rs_layout(_constants.FRAME_HEIGHT)


def _rs_frame_height() -> int:
    return _fast_rs_layout().frame_height


def _fast_rs_repeat_anchor_xs_from_data_anchor_xs(
    anchor_xs: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    a0, _a1, _a2, a3 = anchor_xs
    repeat_width = (a3 - a0) / 3.0
    repeat_start_shift = int(round(repeat_width * (FAST_WIDE_ANCHOR_PREFIX_COLUMNS / FAST_REPEAT_COLUMN_COUNT)))
    return tuple(int(anchor - repeat_start_shift) for anchor in anchor_xs)


def _resolve_fast_rs_anchor_xs(
    source: FrameSource,
    bbox: tuple[int, int, int, int],
    *,
    gray: np.ndarray | None = None,
) -> tuple[int, int, int, int] | None:
    anchor_xs = getattr(source, "sync_anchor_xs", None)
    if anchor_xs is not None:
        return anchor_xs

    if gray is None:
        return None

    data_anchor_xs = detect_fast_data_anchor_xs_from_array(gray, bbox)
    if data_anchor_xs is None:
        return None
    return _fast_rs_repeat_anchor_xs_from_data_anchor_xs(data_anchor_xs)


@lru_cache(maxsize=64)
def _fast_rs_source_sample_indices(
    bbox: tuple[int, int, int, int],
    anchor_xs: tuple[int, int, int, int] | None,
) -> tuple[np.ndarray, np.ndarray]:
    left, top, right, bottom = bbox
    width = right - left
    height = bottom - top
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid FAST RS bbox {bbox}")
    if width % 2 != 0 or height % 2 != 0:
        raise ValueError(f"FAST RS bbox must have even width/height, got {bbox}")
    rs_frame_height = _rs_frame_height()
    if height // 2 != rs_frame_height:
        raise ValueError(f"FAST RS bbox height must map to {rs_frame_height} rows, got {bbox}")

    if anchor_xs is None:
        x_indices = left + 1 + 2 * np.arange(width // 2, dtype=np.int32)
    else:
        column_lefts, column_rights, _ = carrier_column_geometry(left, right, anchor_xs)
        column_widths = column_rights - column_lefts
        bit_fractions = np.array([(1 + 2 * index) / 16.0 for index in range(8)], dtype=np.float64)
        x_indices = (
            np.floor(column_lefts[:, None] + column_widths[:, None] * bit_fractions[None, :])
            .astype(np.int32)
            .reshape(-1)
        )
    y_base = top + 1 + 2 * np.arange(rs_frame_height, dtype=np.int32)
    return x_indices, y_base


@dataclass(frozen=True)
class StandardRestoreOptions:
    repair_options: BlockRepairOptions = BlockRepairOptions()
    jitter_options: FileSamplingJitter = FileSamplingJitter()


@dataclass(frozen=True)
class MemoryChunkAlignment:
    bbox: tuple[int, int, int, int]
    row_offset: int
    prefix_blocks: int
    present_blocks: int
    checksum_blocks: int


@dataclass(frozen=True)
class DecodedMemoryChunk:
    start_frame: int
    end_frame: int
    bbox: tuple[int, int, int, int]
    row_offset: int
    prefix_blocks: int
    present_blocks: int
    checksum_blocks: int
    data: bytes
    frame_reports: tuple[VbsFileFrameReport, ...] = ()
    bad_block_numbers: tuple[int, ...] = ()
    repairs: tuple[VbsFileBlockRepair, ...] = ()


@dataclass(frozen=True)
class FileBackupDecodeSummary:
    output_path: Path
    label: str
    first_data_frame: int
    last_frame: int
    resume_frame: int | None
    directory_count: int
    file_count: int
    total_bytes: int
    error_count: int
    total_time: float
    write_output_time: float
    expected_total_bytes: int | None = None
    interrupted: bool = False
    interrupted_frame: int | None = None
    cancelled_by_user: bool = False
    quality_score_bp: int = 10000
    recovery_score_bp: int = 10000
    dump_chunks: tuple[VbsFileChunkReport, ...] = ()
    dump_frames: tuple[VbsFileFrameReport, ...] = ()
    # Fully restored directories/files; directory_count and file_count are the totals of the decoded tree.
    recovered_directory_count: int = 0
    recovered_file_count: int = 0
    uncorrected_errors: int = 0
    damaged_files: tuple[str, ...] = ()
    tracksync_frames: tuple[int, ...] = ()


@dataclass(frozen=True)
class FileBackupResumeSignal(Exception):
    label: str
    resume_frame: int | None
    last_frame: int
    reason: str

    def __str__(self) -> str:
        return self.reason


@dataclass(frozen=True)
class FastChunkHeader:
    frame_number: int
    offset: int
    length: int
    row_offset: int


@dataclass(frozen=True)
class FastChunkDecodeResult:
    header: FastChunkHeader
    data_start_frame: int
    end_frame: int
    corrected_errors: int
    payload: bytes
    bbox: tuple[int, int, int, int] | None = None
    frame_reports: tuple[VbsFileFrameReport, ...] = ()
    rs_budget_used: tuple[int, ...] = ()


@lru_cache(maxsize=1)
def _build_rs_line_patterns() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    patterns: list[bytes] = []
    for value in range(256):
        line = bytearray(16)
        line[0:4] = b"\xff\xf0\x00\x00"
        pos = 1
        bits = value
        for _ in range(4):
            # Each decoded byte is packed into alternating low/high nibbles across the FAST RS
            # row layout. 0x0F marks a white low nibble, 0xF0 marks a white high nibble and
            # 0xFF fills a whole byte-wide white carrier cell.
            if (bits & 0x01) == 0:
                line[pos] |= 0x0F
                line[pos + 1] = 0xFF
            bits >>= 1
            pos += 2
            if (bits & 0x01) == 0:
                line[pos] = 0xFF
                line[pos + 1] |= 0xF0
            bits >>= 1
            pos += 1
        patterns.append(bytes(line))

    first_two = np.frombuffer(b"".join(pattern[:14] + b"\x00" for pattern in patterns), dtype=np.uint8).reshape(256, 15)
    third = np.frombuffer(b"".join(pattern[:14] for pattern in patterns), dtype=np.uint8).reshape(256, 14)
    popcount = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    return first_two, third, popcount


def _decode_rs_line(line: np.ndarray) -> bytes:
    return bytes(_decode_rs_rows(line[np.newaxis, :])[0])


def _decode_rs_rows_hamming(lines: np.ndarray) -> np.ndarray:
    first_two, third, popcount = _build_rs_line_patterns()
    if lines.size == 0:
        return np.empty((0, 3), dtype=np.uint8)

    left_scores = popcount[np.bitwise_xor(lines[:, None, :15], first_two[None, :, :])].sum(axis=2, dtype=np.uint16)
    middle_scores = popcount[np.bitwise_xor(lines[:, None, 15:30], first_two[None, :, :])].sum(axis=2, dtype=np.uint16)
    right_scores = popcount[np.bitwise_xor(lines[:, None, 30:44], third[None, :, :])].sum(axis=2, dtype=np.uint16)

    return np.stack(
        (
            np.argmin(left_scores, axis=1).astype(np.uint8),
            np.argmin(middle_scores, axis=1).astype(np.uint8),
            np.argmin(right_scores, axis=1).astype(np.uint8),
        ),
        axis=1,
    )


def _decode_rs_segment_direct(lines: np.ndarray, popcount: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    row_count = lines.shape[0]
    values = np.zeros((row_count,), dtype=np.uint8)
    ambiguous = np.zeros((row_count,), dtype=bool)

    specs = (
        (0, 1, 0x0F, 2, 0xFF),
        (1, 3, 0xFF, 4, 0xF0),
        (2, 4, 0x0F, 5, 0xFF),
        (3, 6, 0xFF, 7, 0xF0),
        (4, 7, 0x0F, 8, 0xFF),
        (5, 9, 0xFF, 10, 0xF0),
        (6, 10, 0x0F, 11, 0xFF),
        (7, 12, 0xFF, 13, 0xF0),
    )
    for bit_index, left_index, left_mask, right_index, right_mask in specs:
        score = popcount[np.bitwise_and(lines[:, left_index], left_mask)].astype(np.uint16)
        score += popcount[np.bitwise_and(lines[:, right_index], right_mask)].astype(np.uint16)
        ambiguous |= (score != 0) & (score != 8) & (score != 12)
        values |= (score < 6).astype(np.uint8) << bit_index

    return values, ambiguous


def _decode_rs_rows(lines: np.ndarray) -> np.ndarray:
    _first_two, _third, popcount = _build_rs_line_patterns()
    if lines.size == 0:
        return np.empty((0, 3), dtype=np.uint8)

    decoded = np.empty((lines.shape[0], 3), dtype=np.uint8)
    ambiguous = np.zeros((lines.shape[0],), dtype=bool)

    decoded[:, 0], segment_ambiguous = _decode_rs_segment_direct(lines[:, :15], popcount)
    ambiguous |= segment_ambiguous
    decoded[:, 1], segment_ambiguous = _decode_rs_segment_direct(lines[:, 15:30], popcount)
    ambiguous |= segment_ambiguous
    decoded[:, 2], segment_ambiguous = _decode_rs_segment_direct(lines[:, 30:44], popcount)
    ambiguous |= segment_ambiguous

    if np.any(ambiguous):
        decoded[ambiguous] = _decode_rs_rows_hamming(lines[ambiguous])
    return decoded


def _expected_rs_header_rows(block_number: int) -> tuple[bytes, bytes]:
    values = bytes(block_number ^ mask for mask in RS_HEADER_MASKS)
    return values[:3], values[3:]


def _parse_rs_block_number(first_row: bytes, second_row: bytes) -> int | None:
    header = first_row + second_row
    if len(header) != len(RS_HEADER_MASKS):
        return None
    decoded = tuple(value ^ mask for value, mask in zip(header, RS_HEADER_MASKS, strict=True))
    pairs = [decoded[index] for index in (0, 2, 4) if decoded[index] == decoded[index + 1]]
    for value in pairs:
        if pairs.count(value) >= 2:
            return value
    return None


def _load_rs_frame_bitplane(
    source: FrameSource,
    frame_number: int,
    bbox: tuple[int, int, int, int],
    *,
    gray: np.ndarray | None = None,
    top_shift: int = 0,
) -> np.ndarray:
    """Sample the FAST RS logical grid directly from the source frame.

    This preserves the legacy 44-byte row representation while avoiding the
    intermediate crop-and-decimate image. Source sample coordinates are derived
    once per bbox and then reused across frames.
    """
    if gray is None:
        gray = source.load_gray(frame_number)

    left, top, right, bottom = bbox
    image_height, image_width = gray.shape
    if left < 0 or top < 0 or right > image_width or bottom > image_height or left >= right or top >= bottom:
        raise ValueError(f"bbox {bbox} is outside image bounds {(image_width, image_height)}")

    sampled_top = top + top_shift
    sampled_bottom = bottom + top_shift
    if sampled_top < 0 or sampled_bottom > image_height:
        raise ValueError(
            f"FAST RS top_shift={top_shift} moves bbox "
            f"{(left, top, right, bottom)} outside image bounds "
            f"{(image_width, image_height)}"
        )

    anchor_xs = _resolve_fast_rs_anchor_xs(source, bbox, gray=gray)
    x_indices, y_base = _fast_rs_source_sample_indices(bbox, anchor_xs)
    x_indices = np.clip(x_indices, 0, image_width - 1)
    y_indices = y_base + top_shift
    sampled = gray[np.ix_(y_indices, x_indices)] > 127
    return np.packbits(sampled, axis=1)


def _prepare_fast_rs_sample_indices(
    source: FrameSource,
    bbox: tuple[int, int, int, int],
    gray: np.ndarray,
    *,
    top_shift: int = 0,
) -> tuple[np.ndarray, np.ndarray] | None:
    anchor_xs = getattr(source, "sync_anchor_xs", None)
    if anchor_xs is None:
        return None

    image_height, image_width = gray.shape
    x_indices, y_base = _fast_rs_source_sample_indices(bbox, anchor_xs)
    x_indices = np.clip(x_indices, 0, image_width - 1)
    y_indices = y_base + top_shift
    if y_indices.size == 0:
        return None
    if int(y_indices[0]) < 0 or int(y_indices[-1]) >= image_height:
        raise ValueError(
            f"FAST RS top_shift={top_shift} moves bbox {bbox} outside image bounds {(image_width, image_height)}"
        )
    return x_indices, y_indices


def _sample_fast_rs_frame_bitplane_from_gray(
    source: FrameSource,
    frame_number: int,
    gray: np.ndarray,
    x_indices: np.ndarray,
    y_indices: np.ndarray,
) -> np.ndarray:
    sampled = gray[np.ix_(y_indices, x_indices)] > 127
    return np.packbits(sampled, axis=1)


def _decode_rs_frame_rows(
    source: FrameSource,
    frame_number: int,
    bbox: tuple[int, int, int, int],
    *,
    gray: np.ndarray | None = None,
    top_shift: int = 0,
) -> tuple[bytes, ...]:
    bitplane = _load_rs_frame_bitplane(source, frame_number, bbox, gray=gray, top_shift=top_shift)
    return tuple(bytes(row) for row in _decode_rs_rows(bitplane))


def _fast_alignment_score_from_bitplane(bitplane: np.ndarray) -> tuple[int, int, int, int] | None:
    layout = _fast_rs_layout()
    rows = _decode_rs_rows(bitplane[layout.alignment_row_indices])
    mid_block = _parse_rs_block_number(bytes(rows[3]), bytes(rows[4]))
    bottom_block = _parse_rs_block_number(bytes(rows[8]), bytes(rows[9]))
    if mid_block is None or bottom_block is None:
        return None
    if bottom_block != ((mid_block + 1) & 0xFF):
        return None

    trailer_score = int(bytes(rows[0]) == RS_TRAILER_LINE) + int(bytes(rows[5]) == RS_TRAILER_LINE)
    blank_score = sum(1 for index in (1, 2, 6, 7) if bytes(rows[index]) == RS_EMPTY_LINE)
    return (trailer_score, blank_score, -mid_block, -bottom_block)


def _find_fast_chunk_header(
    source: FrameSource,
    segment_start: int,
    segment_end: int,
    bbox: tuple[int, int, int, int],
) -> FastChunkHeader:
    # Scan the first few frames of the segment for the 9-byte chunk-header marker.
    # FAST RS uses the direct source-space sampler so chunk-header detection stays
    # in the same geometry as the actual payload decode.
    header_limit = min(segment_end, segment_start + 12)
    fallback: FastChunkHeader | None = None
    for frame_number in range(segment_start, header_limit + 1):
        gray = source.load_gray(frame_number)
        rows = _decode_rs_frame_rows(source, frame_number, bbox, gray=gray)
        for row_index in range(0, len(rows) - 5):
            if b"".join(rows[row_index : row_index + 3]) != RS_CHUNK_HEADER_BYTES:
                continue

            metadata = b"".join(rows[row_index + 3 : row_index + 6])
            checksum = sum(metadata[:8]) & 0xFF
            if metadata[8] != checksum:
                continue

            candidate = FastChunkHeader(
                frame_number=frame_number,
                offset=int.from_bytes(metadata[:4], "big", signed=False),
                length=int.from_bytes(metadata[4:8], "big", signed=False),
                row_offset=row_index,
            )
            if candidate.offset == 0x45454545 and candidate.length == 0x45454545:
                fallback = candidate
                continue
            return candidate

    if fallback is not None:
        return fallback
    raise ValueError(f"could not find FAST chunk header in frames {segment_start}-{header_limit}")


def _fast_alignment_score(rows: tuple[bytes, ...]) -> tuple[int, int, int, int] | None:
    layout = _fast_rs_layout()
    mid_block = _parse_rs_block_number(rows[layout.mid_header_row], rows[layout.mid_header_row + 1])
    bottom_block = _parse_rs_block_number(rows[layout.bottom_header_row], rows[layout.bottom_header_row + 1])
    if mid_block is None or bottom_block is None:
        return None
    if bottom_block != ((mid_block + 1) & 0xFF):
        return None

    trailer_score = sum(
        1 for index in (layout.top_trailer_row, layout.mid_trailer_row) if rows[index] == RS_TRAILER_LINE
    )
    blank_score = sum(
        1
        for index in (
            layout.top_trailer_row + 1,
            layout.top_trailer_row + 2,
            layout.mid_trailer_row + 1,
            layout.mid_trailer_row + 2,
        )
        if rows[index] == RS_EMPTY_LINE
    )
    return (trailer_score, blank_score, -mid_block, -bottom_block)


def _find_fast_data_start(
    source: FrameSource,
    segment_start: int,
    segment_end: int,
    bbox: tuple[int, int, int, int],
    gray_cache: dict[int, np.ndarray] | None = None,
    top_shift: int = 0,
) -> int:
    frame_limit = min(segment_end, segment_start + 24)
    best: tuple[tuple[int, int, int, int], int] | None = None

    if gray_cache is None:
        gray_cache = {}
    for n in range(segment_start, frame_limit + 1):
        if n not in gray_cache:
            gray_cache[n] = source.load_gray(n)

    prepared_indices = _prepare_fast_rs_sample_indices(
        source,
        bbox,
        gray_cache[segment_start],
        top_shift=top_shift,
    )

    for frame_number in range(segment_start, frame_limit + 1):
        if prepared_indices is None:
            bitplane = _load_rs_frame_bitplane(
                source, frame_number, bbox, gray=gray_cache[frame_number], top_shift=top_shift
            )
        else:
            x_indices, y_indices = prepared_indices
            bitplane = _sample_fast_rs_frame_bitplane_from_gray(
                source,
                frame_number,
                gray_cache[frame_number],
                x_indices,
                y_indices,
            )
        score = _fast_alignment_score_from_bitplane(bitplane)
        if score is None:
            continue
        candidate = (score, frame_number)
        if best is None or candidate > best:
            best = candidate
        if score[:2] == (2, 4):
            break

    if best is None:
        raise ValueError(f"could not find FAST RS data start in frames {segment_start}-{frame_limit}")

    _, frame_number = best
    return frame_number


def _resolve_absolute_block_index(block_number: int, minimum_absolute: int) -> int:
    remainder = minimum_absolute & 0xFF
    absolute = minimum_absolute - remainder + block_number
    if absolute < minimum_absolute:
        absolute += 0x100
    return absolute


def _extract_fast_frame_blocks(
    rows: tuple[bytes, ...],
) -> tuple[tuple[int, bytes], tuple[int, bytes], tuple[int, bytes]]:
    layout = _fast_rs_layout()
    block_numbers = _fast_frame_block_numbers_from_rows(rows)
    if block_numbers is None:
        raise ValueError("FAST frame has invalid RS block headers or trailers")
    top_block, mid_block, bottom_block = block_numbers
    top_payload = b"".join(rows[index] for index in range(layout.top_data_start_row, layout.top_data_end_row))
    mid_payload = b"".join(rows[index] for index in range(layout.mid_data_start_row, layout.mid_data_end_row))
    bottom_payload = b"".join(rows[index] for index in range(layout.bottom_data_start_row, layout.bottom_data_end_row))
    if (
        len(top_payload) != layout.block_data_bytes
        or len(mid_payload) != layout.block_data_bytes
        or len(bottom_payload) != layout.block_data_bytes
    ):
        raise ValueError("FAST frame did not yield complete RS block payloads")

    return (
        (top_block, top_payload),
        (mid_block, mid_payload),
        (bottom_block, bottom_payload),
    )


def _fast_frame_block_numbers_from_rows(rows: np.ndarray | tuple[bytes, ...]) -> tuple[int, int, int] | None:
    layout = _fast_rs_layout()
    mid_block = _parse_rs_block_number(bytes(rows[layout.mid_header_row]), bytes(rows[layout.mid_header_row + 1]))
    bottom_block = _parse_rs_block_number(
        bytes(rows[layout.bottom_header_row]), bytes(rows[layout.bottom_header_row + 1])
    )
    both_headers_valid = mid_block is not None and bottom_block is not None
    if mid_block is None and bottom_block is None:
        return None
    if mid_block is None:
        mid_block = (bottom_block - 1) & 0xFF
    elif bottom_block is None:
        bottom_block = (mid_block + 1) & 0xFF
    elif bottom_block != ((mid_block + 1) & 0xFF):
        return None
    if (
        not both_headers_valid
        and bytes(rows[layout.top_trailer_row]) != RS_TRAILER_LINE
        and bytes(rows[layout.mid_trailer_row]) != RS_TRAILER_LINE
    ):
        return None
    return ((mid_block - 1) & 0xFF, mid_block, bottom_block)


def _retry_fast_field_alignment(
    source: FrameSource,
    frame_number: int,
    bbox: tuple[int, int, int, int],
    gray: np.ndarray,
    *,
    top_shift: int,
    prepared_indices: tuple[np.ndarray, np.ndarray] | None,
) -> tuple[np.ndarray, tuple[int, int, int], int] | None:
    """Retry a rejected field one source line away, requiring both sequential headers."""
    for shift in (2, -2):
        if prepared_indices is None:
            try:
                bitplane = _load_rs_frame_bitplane(source, frame_number, bbox, gray=gray, top_shift=top_shift + shift)
            except ValueError:
                continue
        else:
            x_indices, y_indices = prepared_indices
            shifted_y = y_indices + shift
            if int(shifted_y[0]) < 0 or int(shifted_y[-1]) >= gray.shape[0]:
                continue
            bitplane = _sample_fast_rs_frame_bitplane_from_gray(source, frame_number, gray, x_indices, shifted_y)
        if _fast_alignment_score_from_bitplane(bitplane) is None:
            continue
        rows = _decode_rs_rows(bitplane)
        numbers = _fast_frame_block_numbers_from_rows(rows)
        if numbers is not None:
            return rows, numbers, shift
    return None


def _read_fast_field(source, frame_number, bbox, gray, top_shift, prepared_indices):
    if prepared_indices is None:
        bitplane = _load_rs_frame_bitplane(source, frame_number, bbox, gray=gray, top_shift=top_shift)
    else:
        x_indices, y_indices = prepared_indices
        bitplane = _sample_fast_rs_frame_bitplane_from_gray(source, frame_number, gray, x_indices, y_indices)
    rows = _decode_rs_rows(bitplane)
    numbers = _fast_frame_block_numbers_from_rows(rows)
    if numbers is not None:
        return rows, numbers, 0
    return _retry_fast_field_alignment(
        source, frame_number, bbox, gray, top_shift=top_shift, prepared_indices=prepared_indices
    )


def _decode_fast_rs_chunk(
    source: FrameSource,
    start_frame: int,
    end_frame: int,
    bbox: tuple[int, int, int, int],
    *,
    gray_cache: dict[int, np.ndarray] | None = None,
    top_shift: int = 0,
    _on_collecting=None,
    frame_log: list[VbsFileFrameReport] | None = None,
    missing_blocks: list[int] | None = None,
) -> bytes:
    if gray_cache is None:
        gray_cache = {}
    layout = _fast_rs_layout()
    left, top, right, bottom = bbox
    sampled_bbox = (left, top + top_shift, right, bottom + top_shift)
    payload_blocks: dict[int, bytes] = {}
    previous_mid_absolute: int | None = None

    if start_frame not in gray_cache:
        gray_cache[start_frame] = source.load_gray(start_frame)
    prepared_indices = _prepare_fast_rs_sample_indices(
        source,
        bbox,
        gray_cache[start_frame],
        top_shift=top_shift,
    )

    for frame_number in range(start_frame, end_frame + 1):
        if frame_number not in gray_cache:
            gray_cache[frame_number] = source.load_gray(frame_number)
        field = _read_fast_field(source, frame_number, bbox, gray_cache[frame_number], top_shift, prepared_indices)
        if field is None:
            if frame_log is not None:
                frame_log.append(_fast_frame_report(frame_number, sampled_bbox, None, 0))
            continue
        rows_array, block_numbers, shift = field
        frame_bbox = (left, top + top_shift + shift, right, bottom + top_shift + shift)

        _top_block_nr, mid_block_nr, _bottom_block_nr = block_numbers
        minimum_absolute = 1 if previous_mid_absolute is None else previous_mid_absolute
        mid_absolute = _resolve_absolute_block_index(mid_block_nr, minimum_absolute)
        if previous_mid_absolute is not None and mid_absolute == previous_mid_absolute:
            if frame_log is not None:
                repeated = (mid_absolute - 1, mid_absolute, mid_absolute + 1)
                frame_log.append(_fast_frame_report(frame_number, frame_bbox, repeated, 0))
            continue

        rows = tuple(bytes(row) for row in rows_array)
        new_blocks = _store_fast_frame_payloads(payload_blocks, _extract_fast_frame_blocks(rows), mid_absolute)
        if frame_log is not None:
            frame_numbers = (mid_absolute - 1, mid_absolute, mid_absolute + 1)
            frame_log.append(_fast_frame_report(frame_number, frame_bbox, frame_numbers, new_blocks))
        previous_mid_absolute = mid_absolute
        if _on_collecting is not None:
            _on_collecting(len(payload_blocks), layout.block_count)

        if len(payload_blocks) >= layout.block_count:
            break

    raw_chunk = bytearray()
    zero_block = bytes(layout.block_data_bytes)
    for index in range(layout.block_count):
        if missing_blocks is not None and index not in payload_blocks:
            missing_blocks.append(index)
        raw_chunk.extend(payload_blocks.get(index, zero_block))
    return bytes(raw_chunk[:RS_RAW_CHUNK_SIZE])


def _store_fast_frame_payloads(
    payload_blocks: dict[int, bytes],
    frame_blocks: tuple[tuple[int, bytes], tuple[int, bytes], tuple[int, bytes]],
    mid_absolute: int,
) -> int:
    """Keep the first payload seen for each absolute RS block; return how many blocks were new."""
    block_count = _fast_rs_layout().block_count
    new_blocks = 0
    for absolute, (_block_nr, payload) in zip(
        (mid_absolute - 1, mid_absolute, mid_absolute + 1),
        frame_blocks,
        strict=True,
    ):
        if 0 <= absolute < block_count and absolute not in payload_blocks:
            payload_blocks[absolute] = payload
            new_blocks += 1
    return new_blocks


def _fast_frame_report(
    frame_number: int,
    bbox: tuple[int, int, int, int],
    rs_block_numbers: tuple[int, int, int] | None,
    new_blocks: int,
) -> VbsFileFrameReport:
    return VbsFileFrameReport(
        frame_number=frame_number,
        chunk_index=-1,
        section="",
        bbox=bbox,
        row_offset=0,
        slot_statuses=("bad", "bad", "bad") if rs_block_numbers is None else ("ok", "ok", "ok"),
        rs_block_numbers=rs_block_numbers,
        rs_new_blocks=new_blocks,
    )


def _fast_chunk_uncertainty(source, reports, gray_cache):
    """Measure disagreement with the decoded waveform for each first-seen payload byte."""
    layout = _fast_rs_layout()
    first_two, third, popcount = _build_rs_line_patterns()
    scores = bytearray(RS_RAW_CHUNK_SIZE)
    seen = set()
    for report in reports:
        if report.rs_block_numbers is None or not report.rs_new_blocks:
            continue
        gray = gray_cache[report.frame_number]
        lines = _load_rs_frame_bitplane(source, report.frame_number, report.bbox, gray=gray)
        decoded = _decode_rs_rows(lines)
        quality = np.column_stack(
            [
                popcount[np.bitwise_xor(lines[:, :15], first_two[decoded[:, 0]])].sum(axis=1),
                popcount[np.bitwise_xor(lines[:, 15:30], first_two[decoded[:, 1]])].sum(axis=1),
                popcount[np.bitwise_xor(lines[:, 30:44], third[decoded[:, 2]])].sum(axis=1),
            ]
        ).astype(np.uint8)
        # A globally noisy segment makes every byte look ambiguous and cannot rank individual erasures.
        baseline = np.median(quality, axis=0).astype(np.uint8)
        flags = np.column_stack(
            [
                _decode_rs_segment_direct(lines[:, :15], popcount)[1],
                _decode_rs_segment_direct(lines[:, 15:30], popcount)[1],
                _decode_rs_segment_direct(lines[:, 30:44], popcount)[1],
            ]
        )
        quality = (flags * (baseline < 2) * (quality + 1)).astype(np.uint8)
        starts = (layout.top_data_start_row, layout.mid_data_start_row, layout.bottom_data_start_row)
        for number, start in zip(report.rs_block_numbers, starts, strict=True):
            if number < 0 or number >= layout.block_count or number in seen:
                continue
            seen.add(number)
            offset = number * layout.block_data_bytes
            data = quality[start : start + layout.block_data_rows].tobytes()
            scores[offset : min(offset + len(data), len(scores))] = data[: max(0, len(scores) - offset)]
    return bytes(scores)


def _fast_chunk_header_top_shift(row_offset: int) -> int:
    """Source-pixel shift that moves the nearest chunk-header marker onto ``RS_CHUNK_HEADER_ROW``.

    The marker repeats every ``RS_CHUNK_HEADER_CYCLE_ROWS`` rows, so the first marker row found only fixes the row
    phase. A first marker at row 0 means the bbox is one row too high, not seven rows too low. One logical row is
    two source pixels.
    """
    half_cycle = RS_CHUNK_HEADER_CYCLE_ROWS // 2
    row_delta = (row_offset - RS_CHUNK_HEADER_ROW + half_cycle) % RS_CHUNK_HEADER_CYCLE_ROWS - half_cycle
    return 2 * row_delta


def _decode_fast_chunk_from_header(
    source: FrameSource,
    header: FastChunkHeader,
    segment_end: int,
    bbox: tuple[int, int, int, int],
    *,
    gray_cache: dict[int, np.ndarray] | None = None,
    progress: _FastChunkProgressDisplay | None = None,
) -> FastChunkDecodeResult:
    if gray_cache is None:
        gray_cache = {}
    top_shift = _fast_chunk_header_top_shift(header.row_offset)
    raise_if_cancelled(stage="FAST backup decode", frame_number=header.frame_number)
    data_start_frame = _find_fast_data_start(
        source,
        header.frame_number,
        segment_end,
        bbox,
        gray_cache,
        top_shift=top_shift,
    )
    frame_log: list[VbsFileFrameReport] = []
    missing_blocks: list[int] = []
    raw_chunk = _decode_fast_rs_chunk(
        source,
        data_start_frame,
        segment_end,
        bbox,
        gray_cache=gray_cache,
        top_shift=top_shift,
        frame_log=frame_log,
        missing_blocks=missing_blocks,
        _on_collecting=(
            (
                lambda collected, total: (
                    raise_if_cancelled(stage="FAST backup decode", frame_number=data_start_frame),
                    progress.collecting(collected, total),
                )[1]
            )
            if progress is not None
            else None
        ),
    )
    block_data_bytes = _fast_rs_layout().block_data_bytes
    erased_ranges = tuple(
        (index * block_data_bytes, min((index + 1) * block_data_bytes, len(raw_chunk))) for index in missing_blocks
    )
    rs_budget_used: list[int] = []
    correction_options = dict(
        **({"erased_ranges": erased_ranges} if erased_ranges else {}),
        codeword_callback=lambda _index, corrected, erased: rs_budget_used.append(2 * corrected - erased),
        progress_callback=(
            (
                lambda done, total: (
                    raise_if_cancelled(stage="FAST backup decode", frame_number=header.frame_number),
                    progress.correcting(done, total),
                )[1]
            )
            if progress is not None
            else None
        ),
    )
    try:
        corrected_chunk, corrected_errors = rs_correct_chunk(raw_chunk, **correction_options)
    except ValueError as exc:
        if str(exc) != "Uncorrectable RS errors in chunk":
            raise
        rs_budget_used.clear()
        uncertainty = _fast_chunk_uncertainty(source, frame_log, gray_cache)
        corrected_chunk, corrected_errors = rs_correct_chunk(raw_chunk, uncertainty=uncertainty, **correction_options)
    payload = corrected_chunk[:RS_CORRECTED_CHUNK_SIZE]
    left, top, right, bottom = bbox
    return FastChunkDecodeResult(
        header=header,
        data_start_frame=data_start_frame,
        end_frame=segment_end,
        corrected_errors=corrected_errors,
        rs_budget_used=tuple(rs_budget_used),
        payload=payload,
        bbox=(left, top + top_shift, right, bottom + top_shift),
        frame_reports=tuple(frame_log),
    )


def _decode_fast_chunk(
    source: FrameSource,
    segment_start: int,
    segment_end: int,
    bbox: tuple[int, int, int, int],
    *,
    gray_cache: dict[int, np.ndarray] | None = None,
    progress: _FastChunkProgressDisplay | None = None,
) -> FastChunkDecodeResult:
    if gray_cache is None:
        gray_cache = {}
    last_error: ValueError | None = None

    for candidate_bbox in _iter_fast_chunk_candidate_bboxes(bbox, max_top_shift=8):
        raise_if_cancelled(stage="FAST backup decode", frame_number=segment_start)
        if progress is not None:
            progress.close()
        try:
            header = _find_fast_chunk_header(source, segment_start, segment_end, candidate_bbox)
            return _decode_fast_chunk_from_header(
                source,
                header,
                segment_end,
                candidate_bbox,
                gray_cache=gray_cache,
                progress=progress,
            )
        except ValueError as exc:
            last_error = exc
            if progress is not None:
                progress.attempt_failed()
            continue

    if last_error is not None:
        raise last_error
    raise ValueError(f"could not decode FAST chunk in frames {segment_start}-{segment_end}")


def _ordered_fast_chunks(chunks: dict[int, bytes]) -> tuple[bytes, ...]:
    ordered: list[bytes] = []
    next_offset = 0
    while next_offset in chunks:
        ordered.append(chunks[next_offset])
        next_offset += RS_CORRECTED_CHUNK_SIZE
    return tuple(ordered)


def _dcg_copy_match(output: bytearray, distance: int, count: int) -> None:
    if distance <= 0 or distance > len(output):
        raise ValueError(f"invalid DCG back-reference distance {distance}")

    start = len(output) - distance
    for index in range(count):
        output.append(output[start + index])


def _dcg_uncompress_block(data: bytes, offset: int = 0) -> tuple[int, bytes]:
    if offset + 4 > len(data):
        raise ValueError("truncated DCG block header")

    header = int.from_bytes(data[offset : offset + 4], "big", signed=True)
    cursor = offset + 4
    output = bytearray()

    if header >= 0:
        end = cursor + header
        if end > len(data):
            raise ValueError("truncated DCG raw block")
        output.extend(data[cursor:end])
        return end, bytes(output)

    group_count = -header
    for _ in range(group_count):
        if cursor + 2 > len(data):
            raise ValueError("truncated DCG token group")
        flags = int.from_bytes(data[cursor : cursor + 2], "big", signed=False)
        cursor += 2

        if flags == 0:
            end = cursor + 16
            if end > len(data):
                raise ValueError("truncated DCG literal group")
            output.extend(data[cursor:end])
            cursor = end
            continue

        for _ in range(16):
            if flags & 0x0001:
                if cursor + 2 > len(data):
                    raise ValueError("truncated DCG match token")
                token = int.from_bytes(data[cursor : cursor + 2], "big", signed=False)
                cursor += 2
                distance = token >> 4
                count = (token & 0x0F) + 3
                _dcg_copy_match(output, distance, count)
            else:
                if cursor >= len(data):
                    raise ValueError("truncated DCG literal token")
                output.append(data[cursor])
                cursor += 1
            flags >>= 1

    if cursor + 2 > len(data):
        raise ValueError("truncated DCG tail length")
    tail_length = int.from_bytes(data[cursor : cursor + 2], "big", signed=False)
    cursor += 2
    end = cursor + tail_length
    if end > len(data):
        raise ValueError("truncated DCG tail bytes")
    output.extend(data[cursor:end])
    return end, bytes(output)


def _dcg_uncompress_stream(data: bytes, expected_length: int) -> bytes:
    cursor = 0
    output = bytearray()
    while len(output) < expected_length:
        next_cursor, block = _dcg_uncompress_block(data, cursor)
        if next_cursor <= cursor:
            raise ValueError("DCG decompressor did not advance")
        if not block:
            raise ValueError("DCG decompressor produced an empty block")
        output.extend(block)
        cursor = next_cursor
    return bytes(output[:expected_length])


def _materialize_fast_chunk_payload(decoded_chunk: FastChunkDecodeResult, *, compressed: bool) -> bytes:
    if not compressed:
        return decoded_chunk.payload[: decoded_chunk.header.length]
    return _dcg_uncompress_stream(decoded_chunk.payload, decoded_chunk.header.length)


def _iter_candidate_bboxes(
    base_bbox: tuple[int, int, int, int], max_top_shift: int
) -> tuple[tuple[int, int, int, int], ...]:
    left, top, right, bottom = base_bbox
    height = bottom - top
    return tuple((left, top + shift, right, top + shift + height) for shift in range(max_top_shift + 1))


def _fast_rs_parity_candidate_bboxes(bbox: tuple[int, int, int, int]) -> tuple[tuple[int, int, int, int], ...]:
    left, top, right, bottom = bbox
    width = right - left
    height = bottom - top

    horizontal_candidates = [(left, right)]
    if width % 2 != 0:
        horizontal_candidates = [(left, right + 1)]
        if left > 0:
            horizontal_candidates.append((left - 1, right))

    vertical_candidates = [(top, bottom)]
    if height % 2 != 0:
        vertical_candidates = [(top, bottom + 1)]
        if top > 0:
            vertical_candidates.append((top - 1, bottom))

    candidates: list[tuple[int, int, int, int]] = []
    for candidate_left, candidate_right in horizontal_candidates:
        for candidate_top, candidate_bottom in vertical_candidates:
            candidates.append((candidate_left, candidate_top, candidate_right, candidate_bottom))
    return tuple(candidates)


def _iter_fast_chunk_candidate_bboxes(
    base_bbox: tuple[int, int, int, int], max_top_shift: int
) -> tuple[tuple[int, int, int, int], ...]:
    candidates: list[tuple[int, int, int, int]] = []
    seen: set[tuple[int, int, int, int]] = set()
    for shifted_bbox in _iter_candidate_bboxes(base_bbox, max_top_shift=max_top_shift):
        for candidate_bbox in _fast_rs_parity_candidate_bboxes(shifted_bbox):
            if candidate_bbox in seen:
                continue
            seen.add(candidate_bbox)
            candidates.append(candidate_bbox)
    return tuple(candidates)


def _candidate_row_offsets(preferred_row_offset: int | None, exhaustive: bool) -> tuple[int, ...]:
    ordered = [preferred_row_offset, 0, 1, 2, 3, 15, 16]
    if exhaustive:
        ordered.extend(range(17))

    unique: list[int] = []
    for value in ordered:
        if value is None or value < 0 or value >= 17 or value in unique:
            continue
        unique.append(value)
    return tuple(unique)


def _decode_chunk_with_alignment(
    source: FrameSource,
    start_frame: int,
    end_frame: int,
    alignment: MemoryChunkAlignment,
    *,
    progress_callback=None,
    jitter_options: FileSamplingJitter | None = None,
) -> DecodedMemoryChunk:
    best_blocks: dict[int, tuple[tuple[int, int, int, float, float], bytes]] = {}
    total_frames = max(0, end_frame - start_frame + 1)
    anchor_xs = getattr(source, "sync_anchor_xs", None)
    gray_loader = getattr(source, "load_gray", None)
    label_getter = getattr(source, "label", None)
    is_binary_source = bool(getattr(source, "supports_time_range", False))

    frame_reports: list[VbsFileFrameReport] = []
    for current_index, frame_number in enumerate(range(start_frame, end_frame + 1), start=1):
        raise_if_cancelled(stage="file backup decode", frame_number=frame_number)
        frame_bbox = alignment.bbox
        gray = None
        if callable(gray_loader) and callable(label_getter):
            gray = gray_loader(frame_number)
            frame_bbox = refine_bbox_top_to_first_white_row(gray, alignment.bbox, already_binary=is_binary_source)
            loaded = source.build_loaded_frame(
                frame_number,
                gray,
                frame_bbox,
                anchor_xs=anchor_xs,
                already_binary=is_binary_source,
                tbc=bool(getattr(source, "tbc_enabled", False)),
            )
        else:
            loaded = source.load_frame(frame_number, bbox=alignment.bbox)
        frame_blocks = decode_frame_blocks(loaded, row_offset=alignment.row_offset)
        jitter_samples = ()
        effective_blocks = frame_blocks
        if jitter_options is not None and jitter_options.enabled:
            if gray is None:
                raise ValueError("file backup jitter requires grayscale source frames")
            sampling_frame = VbsFileFrameReport(
                frame_number,
                -1,
                "",
                frame_bbox,
                alignment.row_offset,
                slot_blocks=tuple(frame_blocks),
            )
            jitter_samples = sample_file_frame_jitter(
                source,
                sampling_frame,
                gray,
                jitter_options,
                max_block_number=MAX_BLOCK_NUMBER,
            )
            effective_blocks = file_frame_effective_blocks(replace(sampling_frame, jitter_samples=jitter_samples))
        frame_reports.append(
            VbsFileFrameReport(
                frame_number=frame_number,
                chunk_index=-1,
                section="",
                bbox=frame_bbox,
                row_offset=alignment.row_offset,
                slot_blocks=tuple(frame_blocks),
                slot_statuses=_collect_memory_chunk_blocks(effective_blocks, best_blocks),
                jitter_samples=jitter_samples,
            )
        )
        if progress_callback is not None:
            progress_callback(frame_number, current_index, total_frames)

    prefix_blocks = 0
    while prefix_blocks in best_blocks:
        prefix_blocks += 1

    data = b"".join(best_blocks[index][1] for index in range(prefix_blocks))
    bad_block_numbers = tuple(index for index in range(prefix_blocks) if not best_blocks[index][0][0])
    checksum_blocks = prefix_blocks - len(bad_block_numbers)
    return DecodedMemoryChunk(
        start_frame=start_frame,
        end_frame=end_frame,
        bbox=alignment.bbox,
        row_offset=alignment.row_offset,
        prefix_blocks=prefix_blocks,
        present_blocks=len(best_blocks),
        checksum_blocks=checksum_blocks,
        data=data,
        frame_reports=tuple(frame_reports),
        bad_block_numbers=bad_block_numbers,
    )


def _repair_standard_headers(chunk: DecodedMemoryChunk, methods: frozenset[str]) -> DecodedMemoryChunk:
    if not methods.intersection(("sync", "number")):
        return chunk
    frames = []
    changed = False
    for frame in chunk.frame_reports:
        blocks = file_frame_effective_blocks(frame)
        corrections = repair_frame_headers(
            blocks,
            methods,
            slots_per_frame=_constants.BLOCKS_PER_FRAME,
            max_block_number=MAX_BLOCK_NUMBER,
        )
        if corrections:
            repairs = []
            for slot, block in corrections.items():
                applied = []
                if block.normalized_header_sync != blocks[slot].normalized_header_sync:
                    applied.append("sync")
                if block.normalized_block_number != blocks[slot].normalized_block_number:
                    applied.append("number")
                repairs.append(VbsFileBlockRepair(block, tuple(applied), ((frame.frame_number, slot),)))
            frame = replace(frame, header_repairs=(*frame.header_repairs, *repairs))
            changed = True
        frames.append(frame)
    if not changed:
        return chunk
    best_blocks = {}
    selected_repairs = {}
    reports = []
    for frame in frames:
        candidates = {slot: repair for repair in frame.header_repairs for _frame, slot in repair.source_slots}
        statuses = _collect_memory_chunk_blocks(
            file_frame_effective_blocks(frame),
            best_blocks,
            candidate_repairs=candidates,
            selected_repairs=selected_repairs,
        )
        reports.append(replace(frame, slot_statuses=statuses))
    prefix_blocks = 0
    while prefix_blocks in best_blocks:
        prefix_blocks += 1
    bad_numbers = tuple(number for number in range(prefix_blocks) if not best_blocks[number][0][0])
    return replace(
        chunk,
        prefix_blocks=prefix_blocks,
        present_blocks=len(best_blocks),
        checksum_blocks=prefix_blocks - len(bad_numbers),
        bad_block_numbers=bad_numbers,
        data=b"".join(best_blocks[number][1] for number in range(prefix_blocks)),
        frame_reports=tuple(reports),
        repairs=tuple(selected_repairs[number] for number in sorted(selected_repairs) if number < prefix_blocks),
    )


def _repair_standard_chunk(chunk: DecodedMemoryChunk, options: BlockRepairOptions) -> DecodedMemoryChunk:
    if not options.methods.difference(("sync", "number")) or not chunk.bad_block_numbers:
        return chunk
    bad_numbers = set(chunk.bad_block_numbers)
    observations: dict[int, dict[int, tuple[int, DecodedBlock]]] = {}
    for frame in chunk.frame_reports:
        for slot, block in enumerate(file_frame_effective_blocks(frame)):
            number = block.normalized_block_number
            if number not in bad_numbers or not block.normalized_header_is_expected:
                continue
            by_frame = observations.setdefault(number, {})
            previous = by_frame.get(frame.frame_number)
            if previous is None or block_candidate_score(block) > block_candidate_score(previous[1]):
                by_frame[frame.frame_number] = (slot, block)
    payload = bytearray(chunk.data)
    repairs = list(chunk.repairs)
    for number, by_frame in observations.items():
        reads = tuple(block for _slot, block in by_frame.values())
        template = max(reads, key=block_candidate_score)
        repaired = repair_block_candidates(
            reads,
            template,
            options.methods,
            max_sources=options.max_sources,
            max_combinations=options.max_combinations,
        )
        if repaired is None:
            continue
        block, methods = repaired
        payload[number * 64 : (number + 1) * 64] = block.normalized_data
        bad_numbers.remove(number)
        repairs.append(
            VbsFileBlockRepair(
                block=block,
                methods=methods,
                source_slots=tuple((frame, slot) for frame, (slot, _block) in by_frame.items()),
            )
        )
    return replace(
        chunk,
        data=bytes(payload),
        repairs=tuple(repairs),
        bad_block_numbers=tuple(sorted(bad_numbers)),
        checksum_blocks=chunk.prefix_blocks - len(bad_numbers),
    )


def _collect_memory_chunk_blocks(
    frame_blocks: tuple[DecodedBlock, ...],
    best_blocks: dict[int, tuple[tuple[int, int, int, float, float], bytes]],
    *,
    candidate_repairs: dict[int, VbsFileBlockRepair] | None = None,
    selected_repairs: dict[int, VbsFileBlockRepair] | None = None,
) -> tuple[str, ...]:
    """Keep the best-scoring payload per block number; return each slot's status ("ok", "bad", or "none")."""
    statuses: list[str] = []
    for slot, block in enumerate(frame_blocks):
        block_number = block.normalized_block_number
        if (
            block_number is None
            or not block.normalized_header_is_expected
            or block_number < 0
            or block_number > MAX_BLOCK_NUMBER
        ):
            statuses.append("none")
            continue
        score = block_candidate_score(block)
        statuses.append("ok" if score[0] else "bad")
        current = best_blocks.get(block_number)
        if current is None or score > current[0]:
            best_blocks[block_number] = (score, block.normalized_data)
            if selected_repairs is not None:
                if candidate_repairs and slot in candidate_repairs:
                    selected_repairs[block_number] = candidate_repairs[slot]
                else:
                    selected_repairs.pop(block_number, None)
    return tuple(statuses)


def find_memory_chunk_alignment(
    source: FrameSource,
    start_frame: int,
    end_frame: int,
    base_bbox: tuple[int, int, int, int],
    *,
    preferred_row_offset: int | None = None,
    max_top_shift: int = 8,
    exhaustive_row_offsets: bool = True,
    max_search_frames: int | None = DEFAULT_ALIGNMENT_SEARCH_FRAMES,
) -> MemoryChunkAlignment:
    if max_search_frames is None or max_search_frames <= 0:
        search_end_frame = end_frame
    else:
        search_end_frame = min(end_frame, start_frame + max_search_frames - 1)

    frame_numbers = tuple(range(start_frame, search_end_frame + 1))
    candidate_row_offsets = _candidate_row_offsets(preferred_row_offset, exhaustive=exhaustive_row_offsets)
    best_alignment: MemoryChunkAlignment | None = None
    best_score: tuple[int, int, int, float, int, int] | None = None
    gray_loader = getattr(source, "load_gray", None)
    label_getter = getattr(source, "label", None)
    is_binary_source = bool(getattr(source, "supports_time_range", False))

    if not callable(gray_loader) or not callable(label_getter):
        raise ValueError("source must provide load_gray() and label() for chunk alignment")

    # Pre-load gray frames once; different bbox candidates only differ in their crop
    # region, so the underlying video decode (and Otsu threshold) is the same for all.
    gray_frames = {n: gray_loader(n) for n in frame_numbers}
    anchor_xs = getattr(source, "sync_anchor_xs", None)

    for bbox in _iter_candidate_bboxes(base_bbox, max_top_shift=max_top_shift):
        loaded_frames = [
            source.build_loaded_frame(
                n,
                gray_frames[n],
                refine_bbox_top_to_first_white_row(gray_frames[n], bbox, already_binary=is_binary_source),
                anchor_xs=anchor_xs,
                already_binary=is_binary_source,
                tbc=bool(getattr(source, "tbc_enabled", False)),
            )
            for n in frame_numbers
        ]
        top_shift = bbox[1] - base_bbox[1]
        for row_offset in candidate_row_offsets:
            best_blocks: dict[int, tuple[tuple[int, int, int, float, float], DecodedBlock]] = {}
            for loaded in loaded_frames:
                for block in decode_frame_blocks(loaded, row_offset=row_offset):
                    block_number = block.normalized_block_number
                    if block_number is None or not block.normalized_header_is_expected:
                        continue
                    if block_number < 0 or block_number > MAX_BLOCK_NUMBER:
                        continue

                    score = block_candidate_score(block)
                    current = best_blocks.get(block_number)
                    if current is None or score > current[0]:
                        best_blocks[block_number] = (score, block)

            prefix_blocks = 0
            while prefix_blocks in best_blocks:
                prefix_blocks += 1

            checksum_blocks = sum(1 for score, _ in best_blocks.values() if score[0])
            plausibility_sum = sum(score[4] for score, _ in best_blocks.values())
            candidate_score = (
                prefix_blocks,
                checksum_blocks,
                -len(best_blocks),
                plausibility_sum,
                -top_shift,
                -row_offset,
            )
            if best_score is None or candidate_score > best_score:
                best_score = candidate_score
                best_alignment = MemoryChunkAlignment(
                    bbox=bbox,
                    row_offset=row_offset,
                    prefix_blocks=prefix_blocks,
                    present_blocks=len(best_blocks),
                    checksum_blocks=checksum_blocks,
                )

    if best_alignment is None:
        raise ValueError(f"could not determine chunk alignment for frames {start_frame}-{end_frame}")
    return best_alignment


@dataclass(frozen=True)
class _FileBackupRestoreFinalizeOptions:
    source: FrameSource | None
    tree: FileBackupDirectory
    output_path: Path
    payload: bytes
    total_bytes: int
    restore_message: str
    summary_metric_label: str
    summary_metric_value: int
    first_data_frame: int
    last_frame: int
    label: str
    start_time: float
    restore_started: float
    show_timestamps: bool
    resume_frame: int | None = None
    show_wall_time: bool = False
    dry_run: bool = False
    expected_total_bytes: int | None = None
    allow_partial: bool = False
    interrupted: bool = False
    interrupted_frame: int | None = None
    rs_chunk_count: int = 0
    rs_budget_used: tuple[int, ...] = ()
    cancelled_by_user: bool = False
    dump_chunks: tuple[VbsFileChunkReport, ...] = ()
    dump_frames: tuple[VbsFileFrameReport, ...] = ()


@dataclass(frozen=True)
class _StandardRestoreFinalizeOptions:
    source: FrameSource
    tree: FileBackupDirectory
    output_path: Path
    payload_bytes: bytearray
    total_bytes: int
    error_count: int
    tree_start: int
    payload_last_frame: int
    interrupted: bool
    interrupted_frame: int | None
    resume_frame: int | None
    label: str
    start_time: float
    restore_started: float
    show_timestamps: bool
    show_wall_time: bool
    dry_run: bool
    cancelled_by_user: bool
    dump_chunks: tuple[VbsFileChunkReport, ...] = ()
    dump_frames: tuple[VbsFileFrameReport, ...] = ()


@dataclass(frozen=True)
class _StandardPayloadDecodeRequest:
    source: FrameSource
    # Split lazily: the decode stops once the payload is complete, long before the end of the video.
    payload_segments: Iterable[tuple[int, int, int | None, int | None]]
    payload_alignment: MemoryChunkAlignment | None
    initial_bbox: tuple[int, int, int, int]
    header_row_offset: int | None
    total_bytes: int
    start_time: float
    show_timestamps: bool
    show_wall_time: bool
    verbose: bool
    log_errors: bool
    repair_options: BlockRepairOptions = BlockRepairOptions()
    jitter_options: FileSamplingJitter = FileSamplingJitter()


@dataclass(frozen=True)
class _StandardPayloadDecodeResult:
    payload_bytes: bytearray
    payload_alignment: MemoryChunkAlignment | None
    payload_last_frame: int
    next_start: int | None
    resume_frame: int | None
    interrupted: bool
    interrupted_frame: int | None
    error_count: int
    cancel_notice: str | None
    chunks: tuple[DecodedMemoryChunk, ...] = ()


def _memory_chunk_dump_reports(
    chunks: tuple[tuple[str, DecodedMemoryChunk], ...],
) -> tuple[tuple[VbsFileChunkReport, ...], tuple[VbsFileFrameReport, ...]]:
    chunk_reports: list[VbsFileChunkReport] = []
    frame_reports: list[VbsFileFrameReport] = []
    for index, (section, chunk) in enumerate(chunks):
        chunk_reports.append(
            VbsFileChunkReport(
                index=index,
                section=section,
                start_frame=chunk.start_frame,
                end_frame=chunk.end_frame,
                bbox=chunk.bbox,
                row_offset=chunk.row_offset,
                present_blocks=chunk.present_blocks,
                prefix_blocks=chunk.prefix_blocks,
                checksum_blocks=chunk.checksum_blocks,
                payload_bytes=len(chunk.data),
                bad_block_numbers=chunk.bad_block_numbers,
                repairs=chunk.repairs,
                bad_slot_reads=sum(frame.slot_statuses.count("bad") for frame in chunk.frame_reports),
                missing_slot_reads=sum(frame.slot_statuses.count("none") for frame in chunk.frame_reports),
            )
        )
        frame_reports.extend(replace(frame, chunk_index=index, section=section) for frame in chunk.frame_reports)
    return tuple(chunk_reports), tuple(frame_reports)


def _fast_chunk_dump_reports(
    chunks: tuple[FastChunkDecodeResult, ...],
) -> tuple[tuple[VbsFileChunkReport, ...], tuple[VbsFileFrameReport, ...]]:
    chunk_reports: list[VbsFileChunkReport] = []
    frame_reports: list[VbsFileFrameReport] = []
    for index, chunk in enumerate(chunks):
        section = FILE_SECTION_TREE if chunk.header.offset < FAST_DATA_BASE_OFFSET else FILE_SECTION_PAYLOAD
        bbox = chunk.bbox if chunk.bbox is not None else (0, 0, 0, 0)
        chunk_reports.append(
            VbsFileChunkReport(
                index=index,
                section=section,
                start_frame=chunk.header.frame_number,
                end_frame=chunk.end_frame,
                bbox=bbox,
                row_offset=chunk.header.row_offset,
                data_start_frame=chunk.data_start_frame,
                present_blocks=sum(frame.rs_new_blocks for frame in chunk.frame_reports),
                corrected_errors=chunk.corrected_errors,
                payload_bytes=len(chunk.payload),
            )
        )
        frame_reports.extend(replace(frame, chunk_index=index, section=section) for frame in chunk.frame_reports)
    return tuple(chunk_reports), tuple(frame_reports)


def _restore_output_dir(output_path: Path, *, interrupted: bool) -> Path:
    """Interrupted restores go to ``<name> [interrupted]``, like the ADF of an interrupted floppy backup."""
    if not interrupted or output_path.name.endswith("[interrupted]"):
        return output_path
    return output_path.with_name(f"{output_path.name} [interrupted]")


def _recovered_count_text(recovered: int, total: int) -> str:
    role = "ok" if recovered == total else ("track" if recovered else "bad")
    return _paint(f"{recovered}/{total}", role)


def _file_payload_error_counts(
    file_stats: dict[str, tuple[int, int]],
    chunks: tuple[VbsFileChunkReport, ...],
) -> dict[str, int]:
    bad_ranges: list[tuple[int, int]] = []
    chunk_offset = 0
    for chunk in chunks:
        if chunk.section != FILE_SECTION_PAYLOAD:
            continue
        for block_number in chunk.bad_block_numbers:
            block_start = chunk_offset + block_number * 64
            bad_ranges.append((block_start, block_start + 64))
        chunk_offset += chunk.payload_bytes
    errors: dict[str, int] = {}
    file_offset = 0
    for path, (written, total) in file_stats.items():
        count = sum(start < file_offset + written and end > file_offset for start, end in bad_ranges) if written else 0
        if count:
            errors[path] = count
        file_offset += total
    return errors


def _print_rs_codeword_stats(budgets: tuple[int, ...]) -> None:
    if not budgets:
        return
    peak = max(budgets)
    near_limit = sum(value >= 12 for value in budgets)
    at_limit = sum(value >= 16 for value in budgets)
    print(f"  RS codeword peak:     {peak}/16 parity symbols used (errors cost 2, erasures cost 1)")
    print(f"  RS near limit:        {near_limit}/{len(budgets)} codewords >= 12/16; {at_limit} at 16/16")


def _standard_backup_quality_pct(frames: tuple[VbsFileFrameReport, ...], quality_score_bp: int) -> float:
    sampled_ok = sum(frame.slot_statuses.count("ok") for frame in frames)
    sampled_bad = sum(frame.slot_statuses.count("bad") for frame in frames)
    sampled_total = sampled_ok + sampled_bad
    return sampled_ok * 100 // sampled_total if sampled_total else quality_score_bp / 100


def _finalize_file_backup_restore(
    options: _FileBackupRestoreFinalizeOptions,
) -> FileBackupDecodeSummary:
    directory_count, file_count, _ = _count_tree(options.tree)
    output_path = _restore_output_dir(options.output_path, interrupted=options.interrupted)
    restore_prefix = _fmt_source_frame_prefix(
        options.source,
        options.last_frame,
        show_timestamps=options.show_timestamps,
        show_wall_time=options.show_wall_time,
        wall_elapsed=time.perf_counter() - options.start_time,
    )
    print(_prefixed_status_line(restore_prefix, _paint(options.restore_message, "track")))

    write_started = time.perf_counter()
    consumed = _write_tree_contents(
        options.tree,
        output_path,
        options.payload,
        0,
        dry_run=options.dry_run,
        allow_partial=options.allow_partial,
    )
    write_output_time = time.perf_counter() - write_started
    if not options.allow_partial and consumed != options.total_bytes:
        raise ValueError(f"restored {consumed} bytes, expected {options.total_bytes}")

    total_time = time.perf_counter() - options.restore_started
    end_prefix = _fmt_source_frame_prefix(
        options.source,
        options.last_frame,
        show_timestamps=options.show_timestamps,
        show_wall_time=options.show_wall_time,
        wall_elapsed=time.perf_counter() - options.start_time,
    )
    recovered_total_bytes = consumed if options.allow_partial else options.total_bytes
    expected_payload_bytes = (
        options.total_bytes if options.expected_total_bytes is None else options.expected_total_bytes
    )

    file_stats, _ = _collect_file_recovery_stats(options.tree, recovered_total_bytes, base_path="")
    file_errors = _file_payload_error_counts(file_stats, options.dump_chunks)
    recovered_directory_count, recovered_file_count = _count_recovered_tree(
        options.tree,
        recovered_total_bytes,
        complete=recovered_total_bytes >= expected_payload_bytes,
    )
    print()
    _print_restore_table(options.tree, file_stats, file_errors=file_errors)
    print()

    _RS_CAPACITY_PER_CHUNK = RS_NUMCW * (RS_N - RS_K) // 2
    if options.rs_chunk_count > 0:
        total_rs_capacity = options.rs_chunk_count * _RS_CAPACITY_PER_CHUNK
        usage_pct = options.summary_metric_value * 100 / total_rs_capacity
        quality_pct = max(0, min(100, round(100 - usage_pct)))
        quality_annotation = f" ({usage_pct:.1f}% average RS corrections)" if options.summary_metric_value else ""
    else:
        quality_pct = recovered_total_bytes * 100 // expected_payload_bytes if expected_payload_bytes else 100
        quality_annotation = " (interrupted)" if options.interrupted and quality_pct < 100 else ""
    recovery_score_bp = _score_basis_points(recovered_total_bytes, expected_payload_bytes)
    quality_score_bp = recovery_score_bp
    if options.rs_chunk_count == 0:
        total_blocks = sum(chunk.prefix_blocks for chunk in options.dump_chunks)
        checksum_blocks = sum(chunk.checksum_blocks for chunk in options.dump_chunks)
        if total_blocks:
            quality_score_bp = recovery_score_bp * checksum_blocks // total_blocks
        quality_pct = _standard_backup_quality_pct(options.dump_frames, quality_score_bp)
    quality_text = f"{quality_pct:.2f}".rstrip("0").rstrip(".")
    quality_is_perfect = quality_pct == 100 and quality_score_bp == 10000 and not options.interrupted
    quality_role = "ok" if quality_is_perfect else ("track" if quality_pct > 0 else "bad")

    if options.rs_chunk_count > 0:
        total_rs_capacity = options.rs_chunk_count * _RS_CAPACITY_PER_CHUNK
        if options.summary_metric_value == 0:
            rs_role = "ok"
        elif options.summary_metric_value <= total_rs_capacity:
            rs_role = "track"
        else:
            rs_role = "bad"
    else:
        rs_role = "ok" if options.summary_metric_value == 0 else "track"

    end_event = "File backup interrupted" if options.interrupted else "File backup end marker"
    print(_prefixed_status_line(end_prefix, _paint(f"{end_event}; {options.label}", "track")))
    print(f"  Directories restored: {_recovered_count_text(recovered_directory_count, directory_count)}")
    print(f"  Files restored:       {_recovered_count_text(recovered_file_count, file_count)}")
    if options.interrupted and expected_payload_bytes != recovered_total_bytes:
        print(f"  Bytes restored:       {_paint(f'{recovered_total_bytes}/{expected_payload_bytes}', 'selected')}")
    else:
        print(f"  Bytes restored:       {_paint(str(recovered_total_bytes), 'selected')}")
    print(f"  {options.summary_metric_label:<21} {_paint(str(options.summary_metric_value), rs_role)}")
    _print_rs_codeword_stats(options.rs_budget_used)
    jitter_samples = _format_standard_jitter_samples(options.dump_frames)
    if jitter_samples:
        print(f"  VBS jitter samples:   {jitter_samples}")
    header_repairs = _format_standard_header_repairs(options.dump_frames)
    if header_repairs:
        print(f"  VBS header repairs (slots): {header_repairs}")
    repaired_blocks = sum(len(chunk.repairs) for chunk in options.dump_chunks)
    if repaired_blocks:
        print(f"  VBS block repairs:    {_paint(str(repaired_blocks), 'ok')}")
    print(f"  Backup Quality:       {_paint(f'{quality_text}%{quality_annotation}', quality_role)}")
    print(f"  Time Taken (backup):  {_fmt_time_taken(total_time)}")
    print("  ---")
    if options.dry_run:
        print(f"  Dry run: would restore to {output_path}")
    else:
        print(f"  Restored to {output_path}")

    return FileBackupDecodeSummary(
        output_path=output_path,
        label=options.label,
        first_data_frame=options.first_data_frame,
        last_frame=options.last_frame,
        resume_frame=options.resume_frame,
        directory_count=directory_count,
        file_count=file_count,
        total_bytes=recovered_total_bytes,
        error_count=options.summary_metric_value,
        total_time=total_time,
        write_output_time=write_output_time,
        expected_total_bytes=expected_payload_bytes,
        interrupted=options.interrupted,
        interrupted_frame=options.interrupted_frame,
        cancelled_by_user=options.cancelled_by_user,
        quality_score_bp=quality_score_bp,
        recovery_score_bp=recovery_score_bp,
        dump_chunks=options.dump_chunks,
        dump_frames=options.dump_frames,
        recovered_directory_count=recovered_directory_count,
        recovered_file_count=recovered_file_count,
        uncorrected_errors=options.summary_metric_value if options.rs_chunk_count == 0 else 0,
        damaged_files=tuple(file_errors),
    )


def _build_sync_cache(source: FrameSource) -> tuple[list[int], dict[int, int], dict[int, str | None]]:
    frame_numbers = source.frame_numbers()
    frame_index = {frame_number: index for index, frame_number in enumerate(frame_numbers)}
    sync_cache: dict[int, str | None] = {}
    return frame_numbers, frame_index, sync_cache


def _is_unreadable_source_frame_error(exc: ValueError) -> bool:
    message = str(exc)
    return message.startswith("could not read frame ") or message.startswith("could not skip frame ")


def _sync_frame_kind(source: FrameSource, frame_number: int, cache: dict[int, str | None]) -> str | None:
    if frame_number not in cache:
        try:
            gray = source.load_gray(frame_number)
        except ValueError as exc:
            if _is_unreadable_source_frame_error(exc):
                cache[frame_number] = "error"
                return cache[frame_number]
            raise
        if bool(getattr(source, "supports_time_range", False)):
            from .sync_scan import detect_fast_sync_from_mask

            detection = detect_fast_sync_from_mask(gray > 0)
        else:
            from .sync_scan import detect_fast_sync_from_array

            detection = detect_fast_sync_from_array(gray)
        cache[frame_number] = None if detection is None else getattr(detection, "kind", None)
    return cache[frame_number]


def _is_sync_frame(source: FrameSource, frame_number: int, cache: dict[int, str | None]) -> bool:
    return _sync_frame_kind(source, frame_number, cache) is not None


def _is_sync_run_frame(
    source: FrameSource,
    frame_numbers: list[int],
    cache: dict[int, str | None],
    index: int,
) -> bool:
    """Sync frame, or a lone frame without detected sync between two sync frames.

    A single missed sync detection inside a sync run would otherwise start a one-frame content segment; its chunk
    decode fails and the whole backup is reported as interrupted (VBS3-normal backup 005, frame 16860). A backup
    header is also a lone frame between TRACKSYNC frames, so a frame that passes the header marker gate still ends
    the sync run and the next backup's header is not skipped.
    """
    if _is_sync_frame(source, frame_numbers[index], cache):
        return True
    return (
        0 < index < len(frame_numbers) - 1
        and _is_sync_frame(source, frame_numbers[index - 1], cache)
        and _is_sync_frame(source, frame_numbers[index + 1], cache)
        and not _looks_like_header_frame(source, frame_numbers[index], frame_numbers[index - 1])
    )


def _looks_like_header_frame(source: FrameSource, frame_number: int, sync_frame_number: int) -> bool:
    """Confirm a header using the analysis bbox of the preceding sync frame."""
    from .header_decode import (
        find_best_header_frame_detection_from_source,
        header_detection_is_acceptable,
        header_marker_gate_from_source,
    )
    from .sync_scan import derive_analysis_bbox_from_array, detect_fast_sync_from_array, detect_fast_sync_from_mask

    try:
        sync_gray = source.load_gray(sync_frame_number)
        if bool(getattr(source, "supports_time_range", False)):
            detection = detect_fast_sync_from_mask(sync_gray > 0)
        else:
            detection = detect_fast_sync_from_array(sync_gray)
        if detection is None:
            return True
        analysis_bbox = derive_analysis_bbox_from_array(sync_gray, sync_bbox=detection.bbox)
        if not header_marker_gate_from_source(source, frame_number, analysis_bbox):
            return False
        return (
            find_best_header_frame_detection_from_source(
                frame_number,
                sync_frame_number,
                source,
                analysis_bbox,
                row_offsets=tuple(range(_constants.BLOCK_HEIGHT)),
                accept=header_detection_is_acceptable,
                stop_on=header_detection_is_acceptable,
            )
            is not None
        )
    except ValueError:
        return True


def _unpack_segment_split(
    split_result: tuple[int, int, int | None] | tuple[int, int, int | None, int | None],
) -> tuple[int, int, int | None, int | None]:
    if len(split_result) == 3:
        segment_start, segment_end, next_start = split_result
        return segment_start, segment_end, next_start, None
    return split_result


def _collect_standard_content_segments(
    source: FrameSource,
    frame_numbers: list[int],
    frame_index: dict[int, int],
    sync_cache: dict[int, str | None],
    start_frame: int,
) -> Iterator[tuple[int, int, int | None, int | None]]:
    """Content segments from ``start_frame``, each split only when the caller asks for it.

    Uses the same sparse sync probing as FAST: the sync runs between Standard chunks are far longer than the probe
    step, and segments over ``FAST_SEGMENT_EXACT_SPLIT_THRESHOLD`` frames fall back to the exact frame-by-frame split.
    """
    next_start: int | None = start_frame
    while next_start is not None:
        segment = _unpack_segment_split(
            _split_fast_content_segment(
                source,
                frame_numbers,
                frame_index,
                sync_cache,
                next_start,
            )
        )
        yield segment
        _segment_start, _segment_end, segment_next, segment_interrupted_frame = segment
        if segment_interrupted_frame is not None:
            return
        next_start = segment_next


def _normalize_fast_content_start(
    source: FrameSource,
    frame_numbers: list[int],
    frame_index: dict[int, int],
    sync_cache: dict[int, str | None],
    start_frame: int,
) -> tuple[int | None, int | None]:
    index = frame_index[start_frame]
    if not _is_sync_frame(source, start_frame, sync_cache):
        return start_frame, None

    interrupted_frame: int | None = None
    while index < len(frame_numbers) and _is_sync_run_frame(source, frame_numbers, sync_cache, index):
        if sync_cache.get(frame_numbers[index]) == "error" and interrupted_frame is None:
            interrupted_frame = frame_numbers[index]
        index += 1

    if interrupted_frame is not None or index >= len(frame_numbers):
        return None, interrupted_frame
    return frame_numbers[index], None


def _split_fast_content_segment(
    source: FrameSource,
    frame_numbers: list[int],
    frame_index: dict[int, int],
    sync_cache: dict[int, str | None],
    start_frame: int,
    *,
    sync_probe_step: int = FAST_SEGMENT_SYNC_PROBE_STEP,
) -> tuple[int, int, int | None] | tuple[int, int, int | None, int | None]:
    index = frame_index[start_frame]
    if _is_sync_frame(source, start_frame, sync_cache):
        raise ValueError(f"frame {start_frame} does not start a content segment")
    if sync_probe_step <= 1:
        return _split_content_segment(source, frame_numbers, frame_index, sync_cache, start_frame)

    sync_start_index, interrupted_frame = _find_fast_segment_sync_start(
        source,
        frame_numbers,
        sync_cache,
        start_index=index,
        sync_probe_step=sync_probe_step,
    )

    if sync_start_index is None:
        return _split_content_segment(source, frame_numbers, frame_index, sync_cache, start_frame)

    if interrupted_frame is not None:
        return frame_numbers[index], frame_numbers[sync_start_index - 1], None, interrupted_frame

    end_index = sync_start_index - 1
    scan_index, next_start_index, interrupted_frame = _scan_fast_segment_next_start(
        source,
        frame_numbers,
        sync_cache,
        sync_start_index=sync_start_index,
        sync_probe_step=sync_probe_step,
        interrupted_frame=interrupted_frame,
    )

    if interrupted_frame is not None:
        return frame_numbers[index], frame_numbers[end_index], None, interrupted_frame

    if next_start_index is None and scan_index < len(frame_numbers):
        next_start_index = scan_index

    next_start = (
        frame_numbers[next_start_index]
        if next_start_index is not None and next_start_index < len(frame_numbers)
        else None
    )
    segment_start = frame_numbers[index]
    segment_end = frame_numbers[end_index]
    if segment_end - segment_start + 1 > FAST_SEGMENT_EXACT_SPLIT_THRESHOLD:
        return _split_content_segment(source, frame_numbers, frame_index, sync_cache, start_frame)
    return segment_start, segment_end, next_start


def _find_fast_segment_sync_start(
    source: FrameSource,
    frame_numbers: list[int],
    sync_cache: dict[int, str | None],
    *,
    start_index: int,
    sync_probe_step: int,
) -> tuple[int | None, int | None]:
    probe_index = start_index + sync_probe_step
    sync_start_index: int | None = None
    interrupted_frame: int | None = None
    while probe_index < len(frame_numbers):
        if _is_sync_frame(source, frame_numbers[probe_index], sync_cache):
            window_start = max(start_index + 1, probe_index - sync_probe_step + 1)
            for candidate in range(window_start, probe_index + 1):
                if _is_sync_frame(source, frame_numbers[candidate], sync_cache):
                    candidate_kind = sync_cache.get(frame_numbers[candidate])
                    if candidate_kind == "error" and interrupted_frame is None:
                        interrupted_frame = frame_numbers[candidate]
                    sync_start_index = candidate
                    return sync_start_index, interrupted_frame
        probe_index += sync_probe_step
    return None, interrupted_frame


def _scan_fast_segment_next_start(
    source: FrameSource,
    frame_numbers: list[int],
    sync_cache: dict[int, str | None],
    *,
    sync_start_index: int,
    sync_probe_step: int,
    interrupted_frame: int | None,
) -> tuple[int, int | None, int | None]:
    scan_index = sync_start_index + sync_probe_step
    while scan_index < len(frame_numbers) and _is_sync_run_frame(source, frame_numbers, sync_cache, scan_index):
        if sync_cache.get(frame_numbers[scan_index]) == "error" and interrupted_frame is None:
            interrupted_frame = frame_numbers[scan_index]
        scan_index += sync_probe_step

    next_start_index: int | None = None
    window_end = min(len(frame_numbers), scan_index + 1)
    for candidate in range(sync_start_index + 1, window_end):
        candidate_kind = sync_cache.get(frame_numbers[candidate])
        if candidate_kind == "error" and interrupted_frame is None:
            interrupted_frame = frame_numbers[candidate]
        if not _is_sync_run_frame(source, frame_numbers, sync_cache, candidate):
            next_start_index = candidate
            break

    return scan_index, next_start_index, interrupted_frame


def _split_content_segment(
    source: FrameSource,
    frame_numbers: list[int],
    frame_index: dict[int, int],
    sync_cache: dict[int, str | None],
    start_frame: int,
) -> tuple[int, int, int | None] | tuple[int, int, int | None, int | None]:
    index = frame_index[start_frame]
    if _is_sync_frame(source, start_frame, sync_cache):
        raise ValueError(f"frame {start_frame} does not start a content segment")

    end_index = index
    while end_index + 1 < len(frame_numbers) and not _is_sync_frame(source, frame_numbers[end_index + 1], sync_cache):
        end_index += 1

    next_start: int | None = None
    scan_index = end_index + 1
    interrupted_frame: int | None = None
    while scan_index < len(frame_numbers) and _is_sync_run_frame(source, frame_numbers, sync_cache, scan_index):
        if sync_cache.get(frame_numbers[scan_index]) == "error" and interrupted_frame is None:
            interrupted_frame = frame_numbers[scan_index]
        scan_index += 1
    if interrupted_frame is None and scan_index < len(frame_numbers):
        next_start = frame_numbers[scan_index]

    if interrupted_frame is not None:
        return frame_numbers[index], frame_numbers[end_index], next_start, interrupted_frame
    return frame_numbers[index], frame_numbers[end_index], next_start


def restore_standard_filesystem_backup(
    source: FrameSource,
    result: SequenceAnalysisResult,
    output_path: Path,
    *,
    verbose: bool = False,
    log_errors: bool = False,
    start_time: float,
    show_timestamps: bool,
    show_wall_time: bool = False,
    dry_run: bool = False,
    options: StandardRestoreOptions | None = None,
) -> FileBackupDecodeSummary:
    restore_started = time.perf_counter()
    options = options or StandardRestoreOptions()
    repair_options = options.repair_options
    jitter_options = options.jitter_options
    sampling_options = {"jitter_options": jitter_options} if jitter_options.enabled else {}
    if result.first_data_frame is None:
        raise ValueError("could not determine tree start frame for file backup")

    frame_numbers, frame_index, sync_cache = _build_sync_cache(source)
    tree_start = result.first_data_frame
    tree_search_prefix = _fmt_source_frame_prefix(
        source,
        tree_start,
        show_timestamps=show_timestamps,
        show_wall_time=show_wall_time,
        wall_elapsed=time.perf_counter() - start_time,
    )
    print(_prefixed_status_line(tree_search_prefix, _paint("Searching for file tree...", "track")))
    tree_start, tree_end, payload_start, interrupted_frame = _unpack_segment_split(
        _split_fast_content_segment(
            source,
            frame_numbers,
            frame_index,
            sync_cache,
            tree_start,
        )
    )

    tree_bbox = result.header.to_analysis_bbox()
    tree_row_offset = 0 if result.header.row_offset is None else result.header.row_offset
    tree_alignment = MemoryChunkAlignment(
        bbox=tree_bbox,
        row_offset=tree_row_offset,
        prefix_blocks=0,
        present_blocks=0,
        checksum_blocks=0,
    )
    tree_prefix = _fmt_source_frame_prefix(
        source,
        tree_start,
        show_timestamps=show_timestamps,
        show_wall_time=show_wall_time,
        wall_elapsed=time.perf_counter() - start_time,
    )
    print(
        _prefixed_status_line(
            tree_prefix,
            f"{_paint('Decoding file tree', 'track')} {_fmt_frame_span(tree_start, tree_end)}...",
        )
    )
    tree_chunk = _decode_chunk_with_alignment(source, tree_start, tree_end, tree_alignment, **sampling_options)
    tree_chunk = _repair_standard_headers(tree_chunk, repair_options.methods)
    if tree_chunk.prefix_blocks < MIN_CHUNK_PREFIX_BLOCKS:
        tree_alignment = find_memory_chunk_alignment(
            source,
            tree_start,
            tree_end,
            tree_bbox,
            preferred_row_offset=result.header.row_offset,
            max_top_shift=8,
            exhaustive_row_offsets=False,
            max_search_frames=DEFAULT_ALIGNMENT_SEARCH_FRAMES,
        )
        tree_chunk = _decode_chunk_with_alignment(source, tree_start, tree_end, tree_alignment, **sampling_options)
        tree_chunk = _repair_standard_headers(tree_chunk, repair_options.methods)
    if tree_chunk.prefix_blocks < MIN_CHUNK_PREFIX_BLOCKS:
        raise ValueError("could not decode serialized file tree")

    tree_chunk = _repair_standard_chunk(tree_chunk, repair_options)
    tree = parse_tree_chunks((tree_chunk.data,))
    tree_done_prefix = _fmt_source_frame_prefix(
        source,
        tree_end,
        show_timestamps=show_timestamps,
        show_wall_time=show_wall_time,
        wall_elapsed=time.perf_counter() - start_time,
    )
    error_count = max(0, tree_chunk.prefix_blocks - tree_chunk.checksum_blocks)
    if _should_log_restore_details(verbose=verbose, log_errors=log_errors, error_count=error_count):
        _report_standard_chunk_details(tree_chunk, label="File tree")
    directory_count, file_count, total_bytes = _report_decoded_tree(
        tree,
        verbose=_should_log_restore_details(verbose=verbose, log_errors=log_errors, error_count=error_count),
        prefix=tree_done_prefix,
    )

    initial_bbox = (
        result.data_decode.to_analysis_bbox() if result.data_decode is not None else result.to_analysis_bbox()
    )
    initial_row_offset = result.data_decode.row_offset if result.data_decode is not None else result.header.row_offset
    payload_alignment: MemoryChunkAlignment | None = MemoryChunkAlignment(
        bbox=initial_bbox,
        row_offset=initial_row_offset,
        prefix_blocks=0,
        present_blocks=0,
        checksum_blocks=0,
    )
    payload_last_frame = tree_end
    next_start, resume_frame = _standard_resume_state(payload_start, interrupted_frame)
    interrupted = interrupted_frame is not None
    if interrupted:
        _print_interrupted_backup_notice()

    payload_segments = _prepare_standard_payload_segments(
        source,
        frame_numbers,
        frame_index,
        sync_cache,
        next_start=next_start,
        total_bytes=total_bytes,
        start_time=start_time,
        show_timestamps=show_timestamps,
        show_wall_time=show_wall_time,
    )

    decode_result = _decode_standard_payload_segments(
        _StandardPayloadDecodeRequest(
            source=source,
            payload_segments=payload_segments,
            payload_alignment=payload_alignment,
            initial_bbox=initial_bbox,
            header_row_offset=result.header.row_offset,
            total_bytes=total_bytes,
            start_time=start_time,
            show_timestamps=show_timestamps,
            show_wall_time=show_wall_time,
            verbose=verbose,
            log_errors=log_errors,
            repair_options=repair_options,
            jitter_options=jitter_options,
        ),
        initial_error_count=error_count,
        initial_payload_last_frame=payload_last_frame,
        initial_next_start=next_start,
        initial_resume_frame=resume_frame,
        initial_interrupted=interrupted,
        initial_interrupted_frame=interrupted_frame,
    )

    dump_chunks, dump_frames = _memory_chunk_dump_reports(
        ((FILE_SECTION_TREE, tree_chunk), *((FILE_SECTION_PAYLOAD, chunk) for chunk in decode_result.chunks))
    )
    summary = _finalize_standard_filesystem_restore(
        _StandardRestoreFinalizeOptions(
            source=source,
            tree=tree,
            output_path=output_path,
            payload_bytes=decode_result.payload_bytes,
            total_bytes=total_bytes,
            error_count=decode_result.error_count,
            tree_start=tree_start,
            payload_last_frame=decode_result.payload_last_frame,
            interrupted=decode_result.interrupted,
            interrupted_frame=decode_result.interrupted_frame,
            resume_frame=decode_result.resume_frame,
            label=result.header.parsed.name,
            start_time=start_time,
            restore_started=restore_started,
            show_timestamps=show_timestamps,
            show_wall_time=show_wall_time,
            dry_run=dry_run,
            cancelled_by_user=decode_result.cancel_notice is not None,
            dump_chunks=dump_chunks,
            dump_frames=dump_frames,
        )
    )
    return replace(
        summary,
        tracksync_frames=tuple(
            frame
            for frame, kind in sorted(sync_cache.items())
            if kind == "track" and tree_start <= frame <= summary.last_frame
        ),
    )


def _standard_resume_state(
    payload_start: int | None,
    interrupted_frame: int | None,
) -> tuple[int | None, int | None]:
    if interrupted_frame is not None:
        return None, None
    return payload_start, payload_start


def _prepare_standard_payload_segments(
    source: FrameSource,
    frame_numbers: list[int],
    frame_index: dict[int, int],
    sync_cache: dict[int, str | None],
    *,
    next_start: int | None,
    total_bytes: int,
    start_time: float,
    show_timestamps: bool,
    show_wall_time: bool,
) -> Iterator[tuple[int, int, int | None, int | None]]:
    if next_start is None or total_bytes <= 0:
        return iter(())

    payload_segments = _collect_standard_content_segments(
        source,
        frame_numbers,
        frame_index,
        sync_cache,
        next_start,
    )
    data_prefix = _fmt_source_frame_prefix(
        source,
        next_start,
        show_timestamps=show_timestamps,
        show_wall_time=show_wall_time,
        wall_elapsed=time.perf_counter() - start_time,
    )
    print(_prefixed_status_line(data_prefix, _paint("Decoding data chunks...", "track")))
    return payload_segments


def _decode_standard_payload_segments(
    request: _StandardPayloadDecodeRequest,
    *,
    initial_error_count: int,
    initial_payload_last_frame: int,
    initial_next_start: int | None,
    initial_resume_frame: int | None,
    initial_interrupted: bool,
    initial_interrupted_frame: int | None,
) -> _StandardPayloadDecodeResult:
    payload_bytes = bytearray()
    payload_alignment = request.payload_alignment
    payload_last_frame = initial_payload_last_frame
    next_start = initial_next_start
    resume_frame = initial_resume_frame
    interrupted = initial_interrupted
    interrupted_frame = initial_interrupted_frame
    error_count = initial_error_count
    cancel_notice: str | None = None
    accepted_chunks: list[DecodedMemoryChunk] = []

    try:
        for chunk_index, payload_segment in enumerate(request.payload_segments, start=1):
            segment_start, segment_end, segment_next, segment_interrupted_frame = payload_segment
            raise_if_cancelled(stage="file backup decode", frame_number=segment_start)
            start_prefix = _fmt_source_frame_prefix(
                request.source,
                segment_start,
                show_timestamps=request.show_timestamps,
                show_wall_time=request.show_wall_time,
                wall_elapsed=time.perf_counter() - request.start_time,
            )
            chunk_label = f"Decoding chunk #{chunk_index}"
            print(
                _prefixed_status_line(
                    start_prefix,
                    f"{_paint(chunk_label, 'track')} {_fmt_frame_span(segment_start, segment_end)}...",
                )
            )

            payload_alignment = _resolve_standard_payload_alignment(
                request,
                payload_alignment=payload_alignment,
                segment_start=segment_start,
                segment_end=segment_end,
                chunk_index=chunk_index,
                start_prefix=start_prefix,
            )
            chunk, payload_alignment = _decode_standard_payload_chunk(
                request,
                payload_alignment=payload_alignment,
                segment_start=segment_start,
                segment_end=segment_end,
                chunk_index=chunk_index,
                start_prefix=start_prefix,
                chunk_label=chunk_label,
            )

            chunk = _repair_standard_chunk(chunk, request.repair_options)
            payload_bytes.extend(chunk.data)
            accepted_chunks.append(chunk)
            payload_last_frame = segment_end
            next_start = segment_next
            resume_frame = segment_next
            if segment_interrupted_frame is not None:
                interrupted = True
                interrupted_frame = segment_interrupted_frame
                next_start = None
                resume_frame = None

            chunk_errors = max(0, chunk.prefix_blocks - chunk.checksum_blocks)
            error_count += chunk_errors
            _report_standard_payload_progress(
                request,
                segment_end=segment_end,
                chunk_index=chunk_index,
                chunk=chunk,
                chunk_errors=chunk_errors,
                error_count=error_count,
                payload_bytes=payload_bytes,
            )

            if segment_interrupted_frame is not None:
                _print_interrupted_backup_notice()
                break
            if len(payload_bytes) >= request.total_bytes:
                # Checked after the chunk, so the lazy segment split never runs past the payload.
                break
    except ValueError as exc:
        interrupted = True
        interrupted_frame = next_start if next_start is not None else payload_last_frame
        resume_frame = interrupted_frame
        next_start = None
        print(_paint(f"File backup decode error: {exc}", "bad"))
        _print_interrupted_backup_notice()
    except DecodeCancelled as exc:
        interrupted = True
        interrupted_frame = exc.frame_number if exc.frame_number is not None else payload_last_frame
        next_start = None
        resume_frame = None
        cancel_notice = exc.message
        tree_done_prefix = _fmt_source_frame_prefix(
            request.source,
            payload_last_frame,
            show_timestamps=request.show_timestamps,
            show_wall_time=request.show_wall_time,
            wall_elapsed=time.perf_counter() - request.start_time,
        )
        print(_prefixed_status_line(tree_done_prefix, _paint(cancel_notice, "track")))
        _print_interrupted_backup_notice()

    if len(payload_bytes) < request.total_bytes and not interrupted:
        interrupted = True
        interrupted_frame = payload_last_frame
        print(_paint(f"Decoded {len(payload_bytes)} payload bytes, expected {request.total_bytes}", "bad"))
        _print_interrupted_backup_notice()

    return _StandardPayloadDecodeResult(
        payload_bytes=payload_bytes,
        payload_alignment=payload_alignment,
        payload_last_frame=payload_last_frame,
        next_start=next_start,
        resume_frame=resume_frame,
        interrupted=interrupted,
        interrupted_frame=interrupted_frame,
        error_count=error_count,
        cancel_notice=cancel_notice,
        chunks=tuple(accepted_chunks),
    )


def _resolve_standard_payload_alignment(
    request: _StandardPayloadDecodeRequest,
    *,
    payload_alignment: MemoryChunkAlignment | None,
    segment_start: int,
    segment_end: int,
    chunk_index: int,
    start_prefix: str,
) -> MemoryChunkAlignment:
    if payload_alignment is not None:
        return payload_alignment

    print(
        _prefixed_status_line(
            start_prefix,
            _paint(f"Finding chunk #{chunk_index} alignment...", "track"),
        )
    )
    return find_memory_chunk_alignment(
        request.source,
        segment_start,
        segment_end,
        request.initial_bbox,
        preferred_row_offset=request.header_row_offset,
        max_top_shift=8,
        exhaustive_row_offsets=False,
        max_search_frames=DEFAULT_ALIGNMENT_SEARCH_FRAMES,
    )


def _decode_standard_payload_chunk(
    request: _StandardPayloadDecodeRequest,
    *,
    payload_alignment: MemoryChunkAlignment,
    segment_start: int,
    segment_end: int,
    chunk_index: int,
    start_prefix: str,
    chunk_label: str,
) -> tuple[DecodedMemoryChunk, MemoryChunkAlignment]:
    chunk_progress = _ChunkDecodeProgressDisplay(
        request.source,
        label=chunk_label,
        show_timestamps=request.show_timestamps,
        show_wall_time=request.show_wall_time,
        start_time=request.start_time,
    )

    def emit_chunk_progress(
        frame_number: int,
        current_index: int,
        total_frames: int,
        _chunk_progress=chunk_progress,
    ) -> None:
        raise_if_cancelled(stage="file backup decode", frame_number=frame_number)
        _chunk_progress.update(frame_number, current_index, total_frames)

    sampling_options = {"jitter_options": request.jitter_options} if request.jitter_options.enabled else {}
    chunk = _decode_chunk_with_alignment(
        request.source,
        segment_start,
        segment_end,
        payload_alignment,
        progress_callback=emit_chunk_progress,
        **sampling_options,
    )
    chunk_progress.close()
    chunk = _repair_standard_headers(chunk, request.repair_options.methods)
    if chunk.prefix_blocks >= MIN_CHUNK_PREFIX_BLOCKS:
        return chunk, payload_alignment

    print(
        _prefixed_status_line(
            start_prefix,
            _paint(f"Finding chunk #{chunk_index} alignment...", "track"),
        )
    )
    payload_alignment = find_memory_chunk_alignment(
        request.source,
        segment_start,
        segment_end,
        request.initial_bbox,
        preferred_row_offset=request.header_row_offset,
        max_top_shift=8,
        exhaustive_row_offsets=True,
        max_search_frames=None,
    )
    chunk = _decode_chunk_with_alignment(
        request.source,
        segment_start,
        segment_end,
        payload_alignment,
        progress_callback=emit_chunk_progress,
        **sampling_options,
    )
    chunk_progress.close()
    chunk = _repair_standard_headers(chunk, request.repair_options.methods)
    if chunk.prefix_blocks < MIN_CHUNK_PREFIX_BLOCKS:
        raise ValueError(f"could not decode file payload chunk at frames {segment_start}-{segment_end}")
    return chunk, payload_alignment


def _format_standard_jitter_samples(frames: tuple[VbsFileFrameReport, ...]) -> str:
    samples = tuple(sample for frame in frames for sample in frame.jitter_samples)
    if not samples:
        return ""
    valid = sum(sample.block.normalized_checksum_matches for sample in samples)
    return (
        f"{_paint(str(len(samples)), 'ok')} selected | "
        f"CRC {_paint(str(valid), 'ok' if valid == len(samples) else 'track')}/"
        f"{_paint(str(len(samples)), 'ok' if valid == len(samples) else 'bad')}"
    )


def _format_standard_header_repairs(frames: tuple[VbsFileFrameReport, ...]) -> str:
    parts = []
    for method in ("sync", "number"):
        count = sum(method in repair.methods for frame in frames for repair in frame.header_repairs)
        if count:
            parts.append(f"{method}={_paint(str(count), 'ok')}")
    return ", ".join(parts)


def _report_standard_chunk_details(chunk: DecodedMemoryChunk, *, label: str) -> None:
    sampled_ok = sum(frame.slot_statuses.count("ok") for frame in chunk.frame_reports)
    sampled_bad = sum(frame.slot_statuses.count("bad") for frame in chunk.frame_reports)
    sampled_total = sampled_ok + sampled_bad
    bad_blocks = chunk.prefix_blocks - chunk.checksum_blocks
    detected_role = "track" if chunk.present_blocks != chunk.prefix_blocks else "ok"
    print(
        f"{_paint(label, 'track')}: Blocks {_paint(str(chunk.prefix_blocks), 'ok')} | "
        f"CRC {_paint(str(chunk.checksum_blocks), 'track' if bad_blocks else 'ok')}/"
        f"{_paint(str(chunk.prefix_blocks), 'bad' if bad_blocks else 'ok')} | "
        f"Bad {_paint(str(bad_blocks), 'bad' if bad_blocks else 'ok')} | "
        f"Detected {_paint(str(chunk.present_blocks), detected_role)}"
    )
    detail_indent = " " * len(f"{label}: ")
    jitter_samples = _format_standard_jitter_samples(chunk.frame_reports)
    if jitter_samples:
        print(f"{detail_indent}VBS jitter samples: {jitter_samples}")
    header_repairs = _format_standard_header_repairs(chunk.frame_reports)
    if header_repairs:
        print(f"{detail_indent}VBS header repairs (slots): {header_repairs}")
    if chunk.repairs:
        methods = sorted({method for repair in chunk.repairs for method in repair.methods})
        print(f"{detail_indent}VBS block repairs: {_paint(str(len(chunk.repairs)), 'ok')} ({', '.join(methods)})")
    print(
        f"{detail_indent}VBS Slots: {_paint(str(sampled_total), 'ok')} decoded | "
        f"CRC {_paint(str(sampled_ok), 'track' if sampled_bad else 'ok')}/"
        f"{_paint(str(sampled_total), 'bad' if sampled_bad else 'ok')} | "
        f"Bad {_paint(str(sampled_bad), 'bad' if sampled_bad else 'ok')}"
    )


def _report_standard_payload_progress(
    request: _StandardPayloadDecodeRequest,
    *,
    segment_end: int,
    chunk_index: int,
    chunk: DecodedMemoryChunk,
    chunk_errors: int,
    error_count: int,
    payload_bytes: bytearray,
) -> None:
    prefix = _fmt_source_frame_prefix(
        request.source,
        segment_end,
        show_timestamps=request.show_timestamps,
        show_wall_time=request.show_wall_time,
        wall_elapsed=time.perf_counter() - request.start_time,
    )
    recovered_bytes = min(len(payload_bytes), request.total_bytes)
    recovered_percent = recovered_bytes * 100 // request.total_bytes if request.total_bytes else 100
    chunk_status_role = "ok" if error_count == 0 else "bad"
    print(
        _prefixed_status_line(
            prefix,
            _paint(
                f"Chunk #{chunk_index} decoded [{error_count} errors], backup {recovered_percent}% complete.",
                chunk_status_role,
            ),
        )
    )
    if _should_log_restore_details(
        verbose=request.verbose,
        log_errors=request.log_errors,
        error_count=chunk_errors,
    ):
        _report_standard_chunk_details(chunk, label=f"Chunk #{chunk_index}")


def _finalize_standard_filesystem_restore(
    options: _StandardRestoreFinalizeOptions,
) -> FileBackupDecodeSummary:
    if len(options.payload_bytes) < options.total_bytes:
        if not options.interrupted:
            decoded_bytes = len(options.payload_bytes)
            raise ValueError(f"decoded {decoded_bytes} payload bytes, expected at least {options.total_bytes}")
        return _finalize_file_backup_restore(
            _FileBackupRestoreFinalizeOptions(
                source=options.source,
                tree=options.tree,
                output_path=options.output_path,
                payload=bytes(options.payload_bytes),
                total_bytes=len(options.payload_bytes),
                expected_total_bytes=options.total_bytes,
                restore_message="Restoring files from decoded payload...",
                summary_metric_label="Errors:",
                summary_metric_value=options.error_count,
                first_data_frame=options.tree_start,
                last_frame=(
                    options.interrupted_frame if options.interrupted_frame is not None else options.payload_last_frame
                ),
                resume_frame=options.resume_frame,
                label=options.label,
                start_time=options.start_time,
                restore_started=options.restore_started,
                show_timestamps=options.show_timestamps,
                show_wall_time=options.show_wall_time,
                dry_run=options.dry_run,
                allow_partial=True,
                interrupted=True,
                interrupted_frame=options.interrupted_frame,
                cancelled_by_user=options.cancelled_by_user,
                dump_chunks=options.dump_chunks,
                dump_frames=options.dump_frames,
            )
        )

    return _finalize_file_backup_restore(
        _FileBackupRestoreFinalizeOptions(
            source=options.source,
            tree=options.tree,
            output_path=options.output_path,
            payload=bytes(options.payload_bytes[: options.total_bytes]),
            total_bytes=options.total_bytes,
            restore_message="Restoring files from decoded payload...",
            summary_metric_label="Errors:",
            summary_metric_value=options.error_count,
            first_data_frame=options.tree_start,
            last_frame=options.payload_last_frame,
            resume_frame=options.resume_frame,
            label=options.label,
            start_time=options.start_time,
            restore_started=options.restore_started,
            show_timestamps=options.show_timestamps,
            show_wall_time=options.show_wall_time,
            dry_run=options.dry_run,
            interrupted=options.interrupted,
            interrupted_frame=options.interrupted_frame,
            cancelled_by_user=options.cancelled_by_user,
            dump_chunks=options.dump_chunks,
            dump_frames=options.dump_frames,
        )
    )


@dataclass(frozen=True)
class _FastRestoreOptions:
    source: FrameSource
    result: SequenceAnalysisResult
    output_path: Path
    compressed: bool
    verbose: bool
    log_errors: bool
    start_time: float
    show_timestamps: bool
    show_wall_time: bool
    dry_run: bool
    restore_started: float
    frame_numbers: list[int]
    frame_index: dict[int, int]
    sync_cache: dict[int, str | None]
    gray_cache: dict[int, np.ndarray]
    decode_bbox: tuple[int, int, int, int]
    restore_label: str
    mode_label: str


@dataclass
class _FastRestoreRuntimeState:
    next_start: int | None
    tree_chunks: dict[int, bytes]
    payload_chunks: dict[int, bytes]
    tree: FileBackupDirectory | None
    directory_count: int
    file_count: int
    total_bytes: int
    payload_buffer: bytearray | None
    payload_coverage: bytearray | None
    recovered_payload_bytes: int
    corrected_errors: int
    decoded_chunk_count: int
    last_frame: int
    resume_frame: int | None
    interrupted: bool
    interrupted_frame: int | None
    cancel_notice: str | None
    accepted_chunks: list[FastChunkDecodeResult] = field(default_factory=list)
    payload_chunk_count: int = 0


def _handle_fast_restore_cancellation(
    options: _FastRestoreOptions,
    state: _FastRestoreRuntimeState,
    exc: DecodeCancelled,
) -> None:
    state.interrupted = True
    state.interrupted_frame = exc.frame_number if exc.frame_number is not None else state.last_frame
    state.next_start = None
    state.resume_frame = None
    state.cancel_notice = exc.message
    print(
        _prefixed_status_line(
            _fmt_source_frame_prefix(
                options.source,
                state.interrupted_frame,
                show_timestamps=options.show_timestamps,
                show_wall_time=options.show_wall_time,
                wall_elapsed=time.perf_counter() - options.start_time,
            ),
            _paint(state.cancel_notice, "track"),
        )
    )
    _print_interrupted_backup_notice()


def _run_fast_restore_segments(
    options: _FastRestoreOptions,
    state: _FastRestoreRuntimeState,
) -> None:
    while state.next_start is not None:
        if _process_fast_restore_segment(options, state):
            break


def _process_fast_restore_segment(
    options: _FastRestoreOptions,
    state: _FastRestoreRuntimeState,
) -> bool:
    normalized_start, interrupted_frame = _normalize_fast_content_start(
        options.source,
        options.frame_numbers,
        options.frame_index,
        options.sync_cache,
        state.next_start,
    )
    if normalized_start is None:
        state.last_frame = max(
            state.last_frame,
            interrupted_frame if interrupted_frame is not None else state.next_start,
        )
        state.interrupted = interrupted_frame is not None
        state.interrupted_frame = interrupted_frame
        state.next_start = None
        state.resume_frame = None
        if interrupted_frame is not None:
            _print_interrupted_backup_notice()
        return True
    state.next_start = normalized_start
    raise_if_cancelled(stage="FAST backup decode", frame_number=state.next_start)
    segment_start, segment_end, segment_next, segment_interrupted_frame = _unpack_segment_split(
        _split_fast_content_segment(
            options.source,
            options.frame_numbers,
            options.frame_index,
            options.sync_cache,
            state.next_start,
        )
    )
    prefix = _fmt_source_frame_prefix(
        options.source,
        segment_start,
        show_timestamps=options.show_timestamps,
        show_wall_time=options.show_wall_time,
        wall_elapsed=time.perf_counter() - options.start_time,
    )
    chunk_index = state.payload_chunk_count + 1 if state.tree is not None else None
    frame_span = _fmt_frame_span(segment_start, segment_end)
    if chunk_index is None:
        chunk_message = f"Decoding {options.mode_label} chunk {frame_span}"
    else:
        if chunk_index == 1:
            print(_prefixed_status_line(prefix, _paint("Decoding data chunks...", "track")))
        chunk_message = f"Decoding chunk #{chunk_index} {frame_span}..."
    print(_prefixed_status_line(prefix, _paint(chunk_message, "track")))

    decoded_chunk = _decode_fast_restore_chunk(
        options,
        state,
        segment_start=segment_start,
        segment_end=segment_end,
        segment_next=segment_next,
        segment_interrupted_frame=segment_interrupted_frame,
        prefix=prefix,
    )
    if decoded_chunk is None:
        return True

    _record_fast_restore_chunk(options, state, decoded_chunk)
    payload_complete = _apply_fast_payload_chunks(state)
    if chunk_index is not None and decoded_chunk.header.offset >= FAST_DATA_BASE_OFFSET:
        state.payload_chunk_count = chunk_index
        _report_fast_payload_progress(options, state, decoded_chunk)
    if payload_complete:
        state.resume_frame = segment_next
        return True

    state.next_start = segment_next
    state.resume_frame = segment_next
    if segment_interrupted_frame is not None:
        state.interrupted = True
        state.interrupted_frame = segment_interrupted_frame
        state.next_start = None
        state.resume_frame = None
        _print_interrupted_backup_notice()
        return True
    return False


def _report_fast_payload_progress(
    options: _FastRestoreOptions,
    state: _FastRestoreRuntimeState,
    chunk: FastChunkDecodeResult,
) -> None:
    prefix = _fmt_source_frame_prefix(
        options.source,
        chunk.end_frame,
        show_timestamps=options.show_timestamps,
        show_wall_time=options.show_wall_time,
        wall_elapsed=time.perf_counter() - options.start_time,
    )
    percent = state.recovered_payload_bytes * 100 // state.total_bytes if state.total_bytes else 100
    message = (
        f"Chunk #{state.payload_chunk_count} decoded [{chunk.corrected_errors} RS corrections], "
        f"backup {percent}% complete."
    )
    print(_prefixed_status_line(prefix, _paint(message, "track" if chunk.corrected_errors else "ok")))


def _decode_fast_restore_chunk(
    options: _FastRestoreOptions,
    state: _FastRestoreRuntimeState,
    *,
    segment_start: int,
    segment_end: int,
    segment_next: int | None,
    segment_interrupted_frame: int | None,
    prefix: str,
):
    chunk_progress = _FastChunkProgressDisplay(
        stream=sys.stdout,
        total_attempts=len(_iter_fast_chunk_candidate_bboxes(options.decode_bbox, max_top_shift=8)),
    )
    try:
        return _decode_fast_chunk(
            options.source,
            segment_start,
            segment_end,
            options.decode_bbox,
            gray_cache=options.gray_cache,
            progress=chunk_progress,
        )
    except ValueError as exc:
        state.interrupted = True
        state.interrupted_frame = segment_interrupted_frame
        if segment_interrupted_frame is not None:
            state.last_frame = max(state.last_frame, segment_end)
            state.resume_frame = segment_next if segment_next is not None else segment_interrupted_frame + 1
        else:
            # Undecodable content without ERRORSYNC is not part of this backup and may end right before the next
            # backup's header (VBS3-normal 005 -> 006): rescan it instead of resuming past that header.
            state.resume_frame = segment_start
        if state.tree is None or state.payload_buffer is None or state.payload_coverage is None:
            raise FileBackupResumeSignal(
                label=options.result.header.parsed.name,
                resume_frame=state.resume_frame,
                last_frame=state.last_frame,
                reason=str(exc),
            ) from exc
        print(
            _prefixed_status_line(
                prefix,
                _paint(
                    f"{options.mode_label} chunk decode failed, skipping interrupted backup: {exc}",
                    "bad",
                ),
            )
        )
        _print_interrupted_backup_notice()
        return None
    finally:
        chunk_progress.close()


def _record_fast_restore_chunk(
    options: _FastRestoreOptions,
    state: _FastRestoreRuntimeState,
    decoded_chunk,
) -> None:
    state.corrected_errors += decoded_chunk.corrected_errors
    state.decoded_chunk_count += 1
    state.last_frame = decoded_chunk.end_frame
    state.accepted_chunks.append(decoded_chunk)

    _log_fast_restore_chunk_header(options, state, decoded_chunk)
    header = decoded_chunk.header
    if header.offset < FAST_DATA_BASE_OFFSET:
        _update_fast_tree_chunks(options, state, decoded_chunk)
        return

    payload_offset = header.offset - FAST_DATA_BASE_OFFSET
    state.payload_chunks[payload_offset] = _materialize_fast_chunk_payload(
        decoded_chunk,
        compressed=options.compressed,
    )


def _log_fast_restore_chunk_header(
    options: _FastRestoreOptions,
    state: _FastRestoreRuntimeState,
    decoded_chunk,
) -> None:
    if not _should_log_restore_details(
        verbose=options.verbose,
        log_errors=options.log_errors,
        error_count=decoded_chunk.corrected_errors,
    ):
        return

    header = decoded_chunk.header
    chunk_prefix = _fmt_source_frame_prefix(
        options.source,
        header.frame_number,
        show_timestamps=options.show_timestamps,
        show_wall_time=options.show_wall_time,
        wall_elapsed=time.perf_counter() - options.start_time,
    )
    print(
        f"{chunk_prefix + ' ' if chunk_prefix else ''}{options.mode_label} chunk header: "
        f"offset={header.offset} length={header.length} "
        f"data_start={decoded_chunk.data_start_frame} corrected={decoded_chunk.corrected_errors}"
    )


def _update_fast_tree_chunks(
    options: _FastRestoreOptions,
    state: _FastRestoreRuntimeState,
    decoded_chunk,
) -> None:
    header = decoded_chunk.header
    state.tree_chunks[header.offset] = decoded_chunk.payload[: header.length]
    if state.tree is not None:
        return

    ordered_tree_chunks = _ordered_fast_chunks(state.tree_chunks)
    if not ordered_tree_chunks:
        return
    try:
        state.tree = parse_tree_chunks(ordered_tree_chunks)
    except ValueError:
        state.tree = None
        return

    state.directory_count, state.file_count, state.total_bytes = _report_decoded_tree(
        state.tree,
        prefix=_fmt_source_frame_prefix(
            options.source,
            decoded_chunk.end_frame,
            show_timestamps=options.show_timestamps,
            show_wall_time=options.show_wall_time,
            wall_elapsed=time.perf_counter() - options.start_time,
        ),
        verbose=_should_log_restore_details(
            verbose=options.verbose,
            log_errors=options.log_errors,
            error_count=state.corrected_errors,
        ),
    )
    state.payload_buffer = bytearray(state.total_bytes)
    state.payload_coverage = bytearray(state.total_bytes)


def _apply_fast_payload_chunks(state: _FastRestoreRuntimeState) -> bool:
    if state.tree is None or state.payload_buffer is None or state.payload_coverage is None:
        return False

    for payload_offset, chunk in sorted(state.payload_chunks.items()):
        if payload_offset >= state.total_bytes:
            continue
        end = min(state.total_bytes, payload_offset + len(chunk))
        if end <= payload_offset:
            continue
        coverage_slice = state.payload_coverage[payload_offset:end]
        missing = sum(1 for value in coverage_slice if value == 0)
        state.payload_buffer[payload_offset:end] = chunk[: end - payload_offset]
        state.payload_coverage[payload_offset:end] = b"\x01" * (end - payload_offset)
        state.recovered_payload_bytes += missing
    state.payload_chunks.clear()
    return state.recovered_payload_bytes >= state.total_bytes


def _finalize_fast_restore_state(
    options: _FastRestoreOptions,
    state: _FastRestoreRuntimeState,
) -> FileBackupDecodeSummary:
    if state.tree is None:
        raise ValueError("could not decode FAST file backup tree")
    dump_chunks, dump_frames = _fast_chunk_dump_reports(tuple(state.accepted_chunks))
    rs_budget_used = tuple(value for chunk in state.accepted_chunks for value in getattr(chunk, "rs_budget_used", ()))
    if (
        state.payload_buffer is None
        or state.payload_coverage is None
        or state.recovered_payload_bytes < state.total_bytes
    ):
        if not state.interrupted or state.payload_buffer is None or state.payload_coverage is None:
            raise ValueError(f"decoded {state.recovered_payload_bytes} payload bytes, expected {state.total_bytes}")
        contiguous_payload_bytes = _covered_prefix_length(state.payload_coverage)
        return _finalize_file_backup_restore(
            _FileBackupRestoreFinalizeOptions(
                source=options.source,
                tree=state.tree,
                output_path=options.output_path,
                payload=bytes(state.payload_buffer[:contiguous_payload_bytes]),
                total_bytes=contiguous_payload_bytes,
                expected_total_bytes=state.total_bytes,
                restore_message=f"Restoring files from decoded {options.restore_label} payload...",
                summary_metric_label="RS corrections:",
                summary_metric_value=state.corrected_errors,
                rs_chunk_count=state.decoded_chunk_count,
                rs_budget_used=rs_budget_used,
                first_data_frame=options.result.first_data_frame,
                last_frame=(state.interrupted_frame if state.interrupted_frame is not None else state.last_frame),
                resume_frame=state.resume_frame,
                label=options.result.header.parsed.name,
                start_time=options.start_time,
                restore_started=options.restore_started,
                show_timestamps=options.show_timestamps,
                show_wall_time=options.show_wall_time,
                dry_run=options.dry_run,
                allow_partial=True,
                interrupted=True,
                interrupted_frame=state.interrupted_frame,
                cancelled_by_user=state.cancel_notice is not None,
                dump_chunks=dump_chunks,
                dump_frames=dump_frames,
            )
        )

    return _finalize_file_backup_restore(
        _FileBackupRestoreFinalizeOptions(
            source=options.source,
            tree=state.tree,
            output_path=options.output_path,
            payload=bytes(state.payload_buffer),
            total_bytes=state.total_bytes,
            restore_message=f"Restoring files from decoded {options.restore_label} payload...",
            summary_metric_label="RS corrections:",
            summary_metric_value=state.corrected_errors,
            rs_chunk_count=state.decoded_chunk_count,
            rs_budget_used=rs_budget_used,
            first_data_frame=options.result.first_data_frame,
            last_frame=state.last_frame,
            resume_frame=state.resume_frame,
            label=options.result.header.parsed.name,
            start_time=options.start_time,
            restore_started=options.restore_started,
            show_timestamps=options.show_timestamps,
            show_wall_time=options.show_wall_time,
            dry_run=options.dry_run,
            interrupted=state.interrupted,
            interrupted_frame=state.interrupted_frame,
            cancelled_by_user=False,
            dump_chunks=dump_chunks,
            dump_frames=dump_frames,
        )
    )


def _restore_fast_rs_filesystem_backup(
    source: FrameSource,
    result: SequenceAnalysisResult,
    output_path: Path,
    *,
    compressed: bool,
    verbose: bool = False,
    log_errors: bool = False,
    start_time: float,
    show_timestamps: bool,
    show_wall_time: bool = False,
    dry_run: bool = False,
) -> FileBackupDecodeSummary:
    restore_started = time.perf_counter()
    if result.first_data_frame is None:
        raise ValueError("could not determine FAST file backup start frame")

    latched_anchor_xs = result.data_decode.anchor_xs if result.data_decode is not None else result.anchor_xs
    setter = getattr(source, "set_sync_anchor_xs", None)
    if callable(setter):
        setter(latched_anchor_xs)

    frame_numbers, frame_index, sync_cache = _build_sync_cache(source)
    decode_bbox = (
        result.data_decode.to_analysis_bbox() if result.data_decode is not None else result.header.to_analysis_bbox()
    )
    options = _FastRestoreOptions(
        source=source,
        result=result,
        output_path=output_path,
        compressed=compressed,
        verbose=verbose,
        log_errors=log_errors,
        start_time=start_time,
        show_timestamps=show_timestamps,
        show_wall_time=show_wall_time,
        dry_run=dry_run,
        restore_started=restore_started,
        frame_numbers=frame_numbers,
        frame_index=frame_index,
        sync_cache=sync_cache,
        gray_cache={},
        decode_bbox=decode_bbox,
        restore_label="FAST compressed" if compressed else "FAST",
        mode_label="FASTCOMPR" if compressed else "FAST",
    )
    state = _FastRestoreRuntimeState(
        next_start=result.first_data_frame,
        tree_chunks={},
        payload_chunks={},
        tree=None,
        directory_count=0,
        file_count=0,
        total_bytes=0,
        payload_buffer=None,
        payload_coverage=None,
        recovered_payload_bytes=0,
        corrected_errors=0,
        decoded_chunk_count=0,
        last_frame=result.first_data_frame,
        resume_frame=result.first_data_frame,
        interrupted=False,
        interrupted_frame=None,
        cancel_notice=None,
    )

    try:
        _run_fast_restore_segments(options, state)
    except DecodeCancelled as exc:
        _handle_fast_restore_cancellation(options, state, exc)

    return _finalize_fast_restore_state(options, state)


def restore_fast_filesystem_backup(
    source: FrameSource,
    result: SequenceAnalysisResult,
    output_path: Path,
    *,
    verbose: bool = False,
    log_errors: bool = False,
    start_time: float,
    show_timestamps: bool,
    show_wall_time: bool = False,
    dry_run: bool = False,
) -> FileBackupDecodeSummary:
    return _restore_fast_rs_filesystem_backup(
        source,
        result,
        output_path,
        compressed=False,
        verbose=verbose,
        log_errors=log_errors,
        start_time=start_time,
        show_timestamps=show_timestamps,
        show_wall_time=show_wall_time,
        dry_run=dry_run,
    )


def restore_fast_compressed_filesystem_backup(
    source: FrameSource,
    result: SequenceAnalysisResult,
    output_path: Path,
    *,
    verbose: bool = False,
    log_errors: bool = False,
    start_time: float,
    show_timestamps: bool,
    show_wall_time: bool = False,
    dry_run: bool = False,
) -> FileBackupDecodeSummary:
    return _restore_fast_rs_filesystem_backup(
        source,
        result,
        output_path,
        compressed=True,
        verbose=verbose,
        log_errors=log_errors,
        start_time=start_time,
        show_timestamps=show_timestamps,
        show_wall_time=show_wall_time,
        dry_run=dry_run,
    )
