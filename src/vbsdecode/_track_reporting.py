from __future__ import annotations

import sys
import time
from collections import defaultdict
from collections.abc import Iterable

from . import constants as _constants
from ._decode_types import _DosSectorDebugInfo, _FrameDecodeBlocks, _MfmSectorDebugInfo
from .amigados_verify import verify_dos_sector
from .block_decode import BLOCK_NUMBER_REMAP_REPAIR, DecodedBlock, repair_block_header
from .console_colors import _fmt_elapsed, _paint
from .constants import BLOCKS_PER_TRACK, SECTOR_SIZE, SECTORS_PER_TRACK
from .floppy_restore import (
    ADFW_BIT_CHANGE_INDEX,
    ADFW_BIT_REPAIR,
    BIT_VOTE_CHANGE_INDEX,
    REPAIR_BLOCK_ADFW,
    REPAIR_BLOCK_CHOICES,
    REPAIR_BLOCK_COLUMN_MIX,
    REPAIR_BLOCK_LINE_MIX,
    REPAIR_BLOCK_NUMBER,
    REPAIR_BLOCK_SPARSE_LINE_MIX,
    REPAIR_BLOCK_SPARSE_ROW_MIX,
    REPAIR_BLOCK_SYNC,
    DecodedSector,
    RepairBudget,
    SelectionRepairPass,
    SelectionRepairReport,
    assemble_track_from_blocks,
    block_candidate_score,
    collect_track_block_candidates,
    decode_track_sectors,
    describe_track_block_selection,
    inject_sector_sync_words,
    normalize_repair_block_options,
)
from .png_input import FrameSource

# A track's block numbering follows, for every data slot,
#     block = frame_base + ((slot_index + offset) % BLOCKS_PER_FRAME)
# where `frame_base` (a multiple of BLOCKS_PER_FRAME) and `offset` are constant per
# frame but vary between frames/repeats, and the exact pattern differs between VBS
# 1.x variants (1.0 vs 1.5-style rotations). `_TrackBlockLayout` learns the
# (frame_base, offset) for each frame position straight from the decoded block
# numbers, so the expected block of a fully damaged slot can be reconstructed
# without knowing the VBS variant or the track's phase alignment. Positions with no
# clean evidence yield None and callers fall back to per-frame self-inference.
_TrackBlockLayout = dict[int, tuple[int, int]]


def _infer_track_block_layout(frame_reports: Iterable[_FrameDecodeBlocks]) -> _TrackBlockLayout:
    """Learn each frame's (frame_base, slot offset) from its clean data blocks.

    For every well-formed block, ``frame_base = block // BLOCKS_PER_FRAME * BLOCKS_PER_FRAME``
    and ``offset = (block - slot_index) % BLOCKS_PER_FRAME``. Per frame we take the
    majority (frame_base, offset) vote. This is variant- and shift-agnostic: it makes
    no assumption that report_index 0 is the first repeat/phase, so it works for VBS
    1.0, 1.5-style dumps, and tracks that start mid-structure alike.
    """
    bpf = _constants.BLOCKS_PER_FRAME
    layout: _TrackBlockLayout = {}
    for report_index, report in enumerate(frame_reports):
        votes: dict[tuple[int, int], int] = defaultdict(int)
        for slot_index, block in enumerate(report.blocks):
            if not block.normalized_header_is_expected:
                continue
            block_number = block.normalized_block_number
            if not (0 <= block_number < BLOCKS_PER_TRACK):
                continue
            frame_base = (block_number // bpf) * bpf
            offset = (block_number - slot_index) % bpf
            votes[(frame_base, offset)] += 1
        if votes:
            layout[report_index] = max(votes.items(), key=lambda item: item[1])[0]
    return layout


def _expected_track_slot_block_number(
    report_index: int,
    slot_index: int,
    layout: _TrackBlockLayout | None = None,
) -> int | None:
    if slot_index < 0 or slot_index >= _constants.BLOCKS_PER_FRAME:
        return None
    if not layout:
        return None
    frame = layout.get(report_index)
    if frame is None:
        return None
    frame_base, offset = frame
    block_number = frame_base + ((slot_index + offset) % _constants.BLOCKS_PER_FRAME)
    if not (0 <= block_number < BLOCKS_PER_TRACK):
        return None
    return block_number


def _infer_frame_slot_offset(report: _FrameDecodeBlocks) -> int | None:
    offset_counts: dict[int, int] = defaultdict(int)
    for observed_slot_index, block in enumerate(report.blocks):
        block_number = block.normalized_block_number
        if not block.normalized_header_is_expected:
            continue
        if block_number < 0 or block_number >= BLOCKS_PER_TRACK:
            continue
        offset = (block_number - observed_slot_index) % _constants.BLOCKS_PER_FRAME
        offset_counts[offset] += 1

    if not offset_counts:
        return None
    offset, count = max(offset_counts.items(), key=lambda item: item[1])
    if count < 2:
        return None
    return offset


def _expected_block_number_for_frame_slot(
    report: _FrameDecodeBlocks,
    slot_index: int,
    report_index: int | None = None,
    layout: _TrackBlockLayout | None = None,
) -> int | None:
    if slot_index < 0 or slot_index >= _constants.BLOCKS_PER_FRAME:
        return None

    offset = _infer_frame_slot_offset(report)
    if offset is not None:
        base_counts: dict[int, int] = defaultdict(int)
        for observed_slot_index, block in enumerate(report.blocks):
            block_number = block.normalized_block_number
            if not block.normalized_header_is_expected:
                continue
            if block_number < 0 or block_number >= BLOCKS_PER_TRACK:
                continue
            base = block_number - ((observed_slot_index + offset) % _constants.BLOCKS_PER_FRAME)
            base_counts[base] += 1

        if base_counts:
            base, count = max(base_counts.items(), key=lambda item: item[1])
            if count >= 2:
                block_number = base + ((slot_index + offset) % _constants.BLOCKS_PER_FRAME)
                if 0 <= block_number < BLOCKS_PER_TRACK:
                    return block_number

    if report_index is None:
        return None
    return _expected_track_slot_block_number(report_index, slot_index, layout)


def _quality_role(confidence: int) -> str:
    if confidence >= 95:
        return "ok"
    if confidence >= 70:
        return "track"
    return "bad"


def _format_frame_id(frame_id: str) -> str:
    if frame_id.isdigit():
        return frame_id.zfill(4)
    if len(frame_id) >= 2 and frame_id[:-1].isdigit() and frame_id[-1].isalpha():
        return f"{frame_id[:-1].zfill(4)}{frame_id[-1]}"
    return frame_id


def _frame_prefix(
    source: FrameSource,
    frame_nr: int,
    *,
    show_timestamps: bool,
    wall_elapsed: float,
    show_wall_time: bool = False,
) -> str:
    """Build the ``[frame_id, time]`` prefix used in log lines.

    For interlaced sources, ``frame_nr`` is a synthetic (doubled) index.
    :py:meth:`~FrameSource.display_frame_id` maps it to the real frame identifier
    (e.g. ``331A``) and :py:meth:`~FrameSource.video_time_seconds` provides the
    corresponding video-file timestamp so log entries match what a video player shows.
    When video time is unavailable, the timestamp-bearing prefix is omitted.
    """
    raw_frame_id = (
        source.display_frame_id(frame_nr)
        if (source is not None and hasattr(source, "display_frame_id"))
        else str(frame_nr)
    )
    frame_id = _format_frame_id(str(raw_frame_id))
    wall_text = f", +{_fmt_elapsed(wall_elapsed)} wall" if show_wall_time else ""
    if show_timestamps:
        vt = (
            source.video_time_seconds(frame_nr)
            if (source is not None and hasattr(source, "video_time_seconds"))
            else None
        )
        if vt is not None:
            return _paint(f"[{frame_id}, {_fmt_elapsed(vt)}{wall_text}]", "timestamp")
        return ""
    if show_wall_time:
        return _paint(f"[{frame_id}, +{_fmt_elapsed(wall_elapsed)} wall]", "timestamp")
    return _paint(f"[{frame_id}]", "timestamp")


def _checksum_match_kind(block: DecodedBlock, *, mode: str = "auto") -> str:
    return block.checksum_match_kind(normalized=True, mode=mode)


def _checksum_matches(block: DecodedBlock, *, mode: str = "auto") -> bool:
    return _checksum_match_kind(block, mode=mode) != "bad"


def _selected_frame_entry_indices(frame_reports: tuple[_FrameDecodeBlocks, ...]) -> set[int]:
    selected: dict[int, tuple[tuple[int, int, int, float, float], int]] = {}
    for report in frame_reports:
        for slot_index, block in enumerate(report.blocks):
            block_number = block.normalized_block_number
            if not block.normalized_header_is_expected:
                continue
            if block_number < 0 or block_number >= BLOCKS_PER_TRACK:
                continue
            global_index = report.start_index + slot_index
            score = block_candidate_score(block)
            current = selected.get(block_number)
            if current is None or score > current[0]:
                selected[block_number] = (score, global_index)
    return {global_index for _, global_index in selected.values()}


def _frame_block_status(
    block: DecodedBlock,
    global_index: int,
    selected_indices: set[int],
    *,
    is_empty_slot: bool = False,
) -> str:
    if is_empty_slot:
        return "non-data"
    if block.normalized_block_number in (BLOCKS_PER_TRACK, BLOCKS_PER_TRACK + 1):
        return "non-data"
    if not block.normalized_header_is_expected:
        return "missing"
    if block.normalized_block_number < 0 or block.normalized_block_number >= BLOCKS_PER_TRACK:
        return "out-of-range"
    if global_index in selected_indices:
        return "selected"
    return "candidate"


def _checksum_status_text(block: DecodedBlock) -> str:
    kind = _checksum_match_kind(block)
    if kind == "bad":
        return (
            f"checksum=bad stored=0x{block.normalized_checksum:02X} "
            f"sum=0x{block.normalized_computed_checksum:02X} "
            f"crc8=0x{block.normalized_computed_checksum_crc8:02X}"
        )
    return f"checksum ({kind})=ok"


def _distance_confidence(distance: float, max_distance: float) -> int:
    if max_distance <= 0:
        return 0
    clamped = min(max(distance, 0.0), max_distance)
    return int(round(100.0 * (1.0 - (clamped / max_distance))))


def _distance_confidence_text(block: DecodedBlock) -> str:
    header_conf = _distance_confidence(block.header_sync.distance, 80.0)
    checksum_conf = _distance_confidence(block.checksum.distance, 96.0)
    data_conf = _distance_confidence(block.average_data_distance, 88.0)
    return f"q={header_conf}/{checksum_conf}/{data_conf}%"


def _distance_confidence_text_colored(block: DecodedBlock, *, stream=None) -> str:
    header_conf = _distance_confidence(block.header_sync.distance, 80.0)
    checksum_conf = _distance_confidence(block.checksum.distance, 96.0)
    data_conf = _distance_confidence(block.average_data_distance, 88.0)
    values = "/".join(
        _paint(str(confidence), _quality_role(confidence), stream=stream)
        for confidence in (header_conf, checksum_conf, data_conf)
    )
    return f"q={values}%"


def _status_text(ok: bool | None, *, stream=None) -> str:
    if ok is None:
        return _paint("unknown", "track", stream=stream)
    return _paint("OK", "ok", stream=stream) if ok else _paint("BAD", "bad", stream=stream)


def _repair_attempt_totals(repair_report: SelectionRepairReport | None) -> tuple[int, int]:
    if repair_report is None:
        return (0, 0)
    tried = sum(repair_pass.tried_combinations for repair_pass in repair_report.applied_passes)
    total = sum(repair_pass.total_combinations for repair_pass in repair_report.applied_passes)
    return tried, total


def _repair_candidate_entries_for_display(
    candidates: tuple[tuple[int, int, DecodedBlock], ...],
) -> tuple[tuple[int, int, DecodedBlock], ...]:
    seen_data: set[bytes] = set()
    deduped: list[tuple[int, int, DecodedBlock]] = []
    for frame_number, slot_index, block in candidates:
        data = block.normalized_data
        if data in seen_data:
            continue
        seen_data.add(data)
        deduped.append((frame_number, slot_index, block))
        if len(deduped) == 2:
            break
    return tuple(deduped)


def _expected_block_number_for_out_of_range_slot(
    report: _FrameDecodeBlocks,
    slot_index: int,
    report_index: int,
    layout: _TrackBlockLayout | None = None,
) -> int | None:
    for slot_error in report.slot_errors:
        if slot_error.category != "Out of range" or slot_error.slot_index != slot_index:
            continue
        block_number = slot_error.block_number
        if (
            isinstance(block_number, int)
            and not isinstance(block_number, bool)
            and 0 <= block_number < BLOCKS_PER_TRACK
        ):
            return block_number
        break

    inferred_block_number = _expected_block_number_for_frame_slot(report, slot_index, report_index, layout)
    if inferred_block_number is not None:
        return inferred_block_number
    return _expected_track_slot_block_number(report_index, slot_index, layout)


def _remap_block_number(block: DecodedBlock, block_number: int) -> DecodedBlock:
    return repair_block_header(
        block,
        block_number=block_number,
        repair_actions=(BLOCK_NUMBER_REMAP_REPAIR,),
    )


def _augment_blocks_with_out_of_range_repair_candidates(
    blocks: tuple[DecodedBlock, ...],
    frame_reports: tuple[_FrameDecodeBlocks, ...],
    *,
    repair_blocks: tuple[str, ...] | None = None,
) -> tuple[DecodedBlock, ...]:
    if not frame_reports:
        return blocks

    if REPAIR_BLOCK_NUMBER not in normalize_repair_block_options(repair_blocks):
        return blocks

    seen_by_block: dict[int, set[bytes]] = defaultdict(set)
    for block in blocks:
        block_number = block.normalized_block_number
        if 0 <= block_number < BLOCKS_PER_TRACK:
            seen_by_block[block_number].add(block.normalized_data)

    # Learn this track's actual block layout once so the out-of-range fallback
    # reconstructs the right block number regardless of VBS variant / phase.
    layout = _infer_track_block_layout(frame_reports)

    augmented: list[DecodedBlock] = list(blocks)
    for report_index, report in enumerate(frame_reports):
        for slot_index, block in enumerate(report.blocks):
            block_number = block.normalized_block_number
            if 0 <= block_number < BLOCKS_PER_TRACK:
                continue
            if not block.normalized_header_is_expected:
                continue

            expected_block_number = _expected_block_number_for_out_of_range_slot(
                report, slot_index, report_index, layout
            )
            if expected_block_number is None:
                continue
            if block.normalized_data in seen_by_block[expected_block_number]:
                continue

            augmented.append(_remap_block_number(block, expected_block_number))
            seen_by_block[expected_block_number].add(block.normalized_data)

    return tuple(augmented)


def _format_repair_block_change(
    block_number: int,
    candidate_index: int,
    candidates_by_block: dict[int, tuple[tuple[int, int, DecodedBlock], ...]],
) -> str:
    if candidate_index == BIT_VOTE_CHANGE_INDEX:
        return f"b{block_number:03d}: bit vote"
    if candidate_index == ADFW_BIT_CHANGE_INDEX:
        return f"b{block_number:03d}: ADF-W CRC16 bits"
    candidates = _repair_candidate_entries_for_display(candidates_by_block.get(block_number, ()))
    if not candidates:
        return f"b{block_number:03d} alt#{candidate_index}"

    base_frame, base_slot, _ = candidates[0]
    if candidate_index >= len(candidates):
        return f"b{block_number:03d}: frame {base_frame:04d} slot {base_slot + 1:02d} -> alt#{candidate_index}"
    new_frame, new_slot, _ = candidates[candidate_index]
    return (
        f"b{block_number:03d}: "
        f"frame {base_frame:04d} slot {base_slot + 1:02d} -> "
        f"frame {new_frame:04d} slot {new_slot + 1:02d}"
    )


class _TrackFrameVerboseReportOptions:
    def __init__(
        self,
        *,
        repair_report: SelectionRepairReport | None,
        verify_amiga_dos: bool,
        dos_track_nr: int,
        dos_disk_detected: bool | None,
        start_time: float,
        show_timestamps: bool,
        repair_budget: RepairBudget | None = None,
        show_wall_time: bool = False,
        errors_only: bool = False,
        checksum_mode: str = "auto",
    ) -> None:
        self.repair_report = repair_report
        self.repair_budget = repair_budget
        self.verify_amiga_dos = verify_amiga_dos
        self.dos_track_nr = dos_track_nr
        self.dos_disk_detected = dos_disk_detected
        self.start_time = start_time
        self.show_timestamps = show_timestamps
        self.show_wall_time = show_wall_time
        self.errors_only = errors_only
        self.checksum_mode = checksum_mode


class _FrameVerboseSummary:
    def __init__(
        self,
        *,
        ok_count: int,
        recognized_count: int,
        missing_count: int,
        selected_count: int,
        non_data_count: int,
        out_of_range_count: int,
        bad_checksum_count: int,
    ) -> None:
        self.ok_count = ok_count
        self.recognized_count = recognized_count
        self.missing_count = missing_count
        self.selected_count = selected_count
        self.non_data_count = non_data_count
        self.out_of_range_count = out_of_range_count
        self.bad_checksum_count = bad_checksum_count


def _build_frame_verbose_summary(
    report: _FrameDecodeBlocks,
    *,
    checksum_mode: str,
    selected_indices: set[int],
) -> _FrameVerboseSummary:
    ok_count = 0
    recognized_count = 0
    missing_count = 0
    selected_count = 0
    non_data_count = 0
    out_of_range_count = 0
    bad_checksum_count = 0
    for slot_index in range(_constants.BLOCKS_PER_FRAME):
        if slot_index >= len(report.blocks):
            missing_count += 1
            continue
        block = report.blocks[slot_index]
        global_index = report.start_index + slot_index
        status = _frame_block_status(
            block,
            global_index,
            selected_indices,
            is_empty_slot=slot_index in report.empty_slot_indices,
        )
        if status == "missing":
            missing_count += 1
            continue
        if status == "non-data":
            non_data_count += 1
            continue
        if status == "out-of-range":
            out_of_range_count += 1
            continue
        recognized_count += 1
        if _checksum_matches(block, mode=checksum_mode):
            ok_count += 1
        else:
            bad_checksum_count += 1
        if status == "selected":
            selected_count += 1
    return _FrameVerboseSummary(
        ok_count=ok_count,
        recognized_count=recognized_count,
        missing_count=missing_count,
        selected_count=selected_count,
        non_data_count=non_data_count,
        out_of_range_count=out_of_range_count,
        bad_checksum_count=bad_checksum_count,
    )


def _print_frame_verbose_summary(
    *,
    source: FrameSource | None,
    report: _FrameDecodeBlocks,
    summary: _FrameVerboseSummary,
    options: _TrackFrameVerboseReportOptions,
    stream,
) -> None:
    elapsed = time.perf_counter() - options.start_time
    prefix = _frame_prefix(
        source,
        report.frame_number,
        show_timestamps=options.show_timestamps,
        wall_elapsed=elapsed,
        show_wall_time=options.show_wall_time,
    )
    frame_id = (
        source.display_frame_id(report.frame_number)
        if (source is not None and hasattr(source, "display_frame_id"))
        else f"{report.frame_number:04d}"
    )
    frame_label = _paint(f"Frame {frame_id}", "frame", stream=stream)
    prefix_text = f"{prefix} " if prefix else ""
    if options.errors_only:
        summary_parts: list[str] = []
        if summary.bad_checksum_count:
            summary_parts.append(
                _summary_status_segment(str(summary.bad_checksum_count), "bad", "-", "bad", stream=stream)
            )
        if summary.missing_count:
            summary_parts.append(
                _summary_status_segment(str(summary.missing_count), "missing", "X", "bad", stream=stream)
            )
        if summary.out_of_range_count:
            summary_parts.append(
                _summary_status_segment(
                    str(summary.out_of_range_count),
                    "out of range",
                    "!",
                    "light-blue",
                    stream=stream,
                )
            )
        if summary_parts:
            print(f"{prefix_text}{frame_label}: Slots: {', '.join(summary_parts)}", file=stream)
        return

    bad_count = summary.recognized_count - summary.ok_count
    summary_parts = [
        _summary_status_segment(
            f"{summary.ok_count}/{summary.recognized_count}",
            "OK",
            "+",
            "ok",
            stream=stream,
        )
    ]
    if bad_count:
        summary_parts.append(_summary_status_segment(str(bad_count), "bad", "-", "bad", stream=stream))
    summary_parts.append(
        _summary_status_segment(str(summary.selected_count), "selected", "+", "selected", stream=stream)
    )
    if summary.missing_count:
        summary_parts.append(_summary_status_segment(str(summary.missing_count), "missing", "X", "bad", stream=stream))
    if summary.non_data_count:
        summary_parts.append(
            _summary_status_segment(str(summary.non_data_count), "non-data", "N", "duplicate", stream=stream)
        )
    if summary.out_of_range_count:
        summary_parts.append(
            _summary_status_segment(
                str(summary.out_of_range_count),
                "out of range",
                "!",
                "light-blue",
                stream=stream,
            )
        )
    print(f"{prefix_text}{frame_label}: Slots: {', '.join(summary_parts)}", file=stream)


def _print_frame_verbose_slots(
    *,
    report: _FrameDecodeBlocks,
    report_index: int,
    blocks: tuple[DecodedBlock, ...],
    selected_indices: set[int],
    options: _TrackFrameVerboseReportOptions,
    stream,
    layout: _TrackBlockLayout | None = None,
) -> None:
    empty_slot_block_numbers = {
        slot_index: BLOCKS_PER_TRACK + order for order, slot_index in enumerate(report.empty_slot_indices[:2])
    }
    for slot_index in range(_constants.BLOCKS_PER_FRAME):
        slot_label = f"Slot {slot_index + 1:02d}"
        if slot_index >= len(report.blocks):
            print(f"  {_paint('X', 'bad', stream=stream)} {slot_label} - Not recognized", file=stream)
            continue
        block = report.blocks[slot_index]
        global_index = report.start_index + slot_index
        status = _frame_block_status(
            block,
            global_index,
            selected_indices,
            is_empty_slot=slot_index in report.empty_slot_indices,
        )
        display_block_number = empty_slot_block_numbers.get(slot_index, block.normalized_block_number)
        block_label = f"Block {display_block_number:03d}"
        if status == "missing":
            print(f"  {_paint('X', 'bad', stream=stream)} {slot_label} - Not recognized", file=stream)
            continue
        if status == "non-data":
            if options.errors_only:
                continue
            print(f"  {_paint('N', 'track', stream=stream)} {slot_label} - {block_label} - Non-data", file=stream)
            continue
        if status == "out-of-range":
            expected_block_number = _expected_block_number_for_out_of_range_slot(
                report, slot_index, report_index, layout
            )
            expected_suffix = f" - expected {expected_block_number}" if expected_block_number is not None else ""
            repair_suffix = _out_of_range_repair_selection_suffix(blocks, block, expected_block_number)
            print(
                f"  {_paint('!', 'bad', stream=stream)} {slot_label} - "
                f"{block_label} - Out of range{expected_suffix}{repair_suffix}",
                file=stream,
            )
            continue
        if _checksum_matches(block, mode=options.checksum_mode):
            if options.errors_only:
                continue
            prefix_text = f"  {_paint('+', 'selected', stream=stream)} " if status == "selected" else "    "
        else:
            prefix_text = f"  {_paint('-', 'bad', stream=stream)} "
        print(
            f"{prefix_text}{slot_label} - {block_label} - "
            f"{_verbose_slot_checksum_text(block, checksum_mode=options.checksum_mode, stream=stream)}",
            file=stream,
        )


def _print_verbose_mfm_details(
    *,
    frame_reports: tuple[_FrameDecodeBlocks, ...],
    blocks: tuple[DecodedBlock, ...],
    raw_track: bytes,
    sectors: tuple[DecodedSector, ...],
    repaired_sector_nrs: set[int],
    options: _TrackFrameVerboseReportOptions,
    stream,
) -> None:
    mfm_details = _build_mfm_sector_debug_info(raw_track, sectors, repaired_sector_nrs=repaired_sector_nrs)
    visible_mfm_details = tuple(
        detail
        for detail in mfm_details
        if not options.errors_only or detail.header_checksum_ok is False or not detail.data_checksum_ok
    )
    if visible_mfm_details:
        print(file=stream)

    for detail in visible_mfm_details:
        if detail.header_checksum_ok is None:
            marker = "-" if not detail.data_checksum_ok else "+"
            role = "bad" if not detail.data_checksum_ok else "ok"
        else:
            ok = detail.header_checksum_ok and detail.data_checksum_ok
            marker = "+" if ok else "-"
            role = "ok" if ok else "bad"
        failure_reason = _mfm_failure_reason(
            detail=detail,
            blocks=blocks,
            raw_track=raw_track,
            repair_report=options.repair_report,
            repair_budget=options.repair_budget,
        )
        repair_text = _repair_suffix(
            options.repair_report,
            repaired=detail.repaired,
            slot_index=detail.slot_index,
            frame_reports=frame_reports,
        )
        print(
            f"  {_paint(marker, role, stream=stream)} {_verbose_mfm_sector_label(detail)} - "
            f"{_verbose_mfm_checksum_text(detail, stream=stream)}"
            f"{f' - {failure_reason}' if failure_reason else ''}"
            f"{repair_text}",
            file=stream,
        )


def _print_verbose_dos_details(
    *,
    sectors: tuple[DecodedSector, ...],
    repaired_sector_nrs: set[int],
    options: _TrackFrameVerboseReportOptions,
    stream,
) -> None:
    if not options.verify_amiga_dos:
        return
    dos_details = _build_dos_sector_debug_info(
        track_nr=options.dos_track_nr,
        sectors=sectors,
        dos_disk_detected=options.dos_disk_detected,
        repaired_sector_nrs=repaired_sector_nrs,
    )
    visible_dos_details = tuple(
        detail
        for detail in dos_details
        if detail.checksum_ok is not None and (not options.errors_only or detail.checksum_ok is False)
    )
    if visible_dos_details:
        print(file=stream)
    for detail in visible_dos_details:
        if detail.checksum_ok is None:
            marker = _paint("+", "duplicate", stream=stream)
            checksum_text = "No checksum"
        elif detail.checksum_ok:
            marker = _paint("+", "ok", stream=stream)
            checksum_text = f"Checksum {_status_text(True, stream=stream)}"
        else:
            marker = _paint("-", "bad", stream=stream)
            checksum_text = f"Checksum {_status_text(False, stream=stream)}"
        print(
            f"  {marker} Track sector {detail.sector_nr:02d} (Block {detail.block_index:03d}) - {checksum_text}"
            f"{_repair_suffix(options.repair_report, repaired=detail.repaired)}",
            file=stream,
        )


def _format_repair_pass_changes(
    repair_pass: SelectionRepairPass,
    candidates_by_block: dict[int, tuple[tuple[int, int, DecodedBlock], ...]],
) -> str:
    return (
        ", ".join(
            _format_repair_block_change(block_number, candidate_index, candidates_by_block)
            for block_number, candidate_index in repair_pass.changed_blocks
        )
        or "none"
    )


def _repair_pass_for_slot(
    repair_report: SelectionRepairReport | None,
    slot_index: int,
) -> SelectionRepairPass | None:
    if repair_report is None:
        return None
    for repair_pass in reversed(repair_report.applied_passes):
        if repair_pass.slot_index == slot_index:
            return repair_pass
    return None


def _repair_suffix(
    repair_report: SelectionRepairReport | None,
    *,
    repaired: bool,
    slot_index: int | None = None,
    frame_reports: tuple[_FrameDecodeBlocks, ...] = (),
) -> str:
    if not repaired:
        return ""
    if slot_index is not None:
        repair_pass = _repair_pass_for_slot(repair_report, slot_index)
        if repair_pass is not None:
            candidates_by_block = _track_block_provenance(frame_reports)
            changed_blocks = _format_repair_pass_changes(repair_pass, candidates_by_block)
            return (
                f" - repaired [{repair_pass.kind}] "
                f"({repair_pass.tried_combinations}/{repair_pass.total_combinations} tries; "
                f"{changed_blocks})"
            )
    tried, total = _repair_attempt_totals(repair_report)
    if total <= 0:
        return " - repaired"
    return f" - repaired ({tried}/{total} tries)"


def _verbose_slot_checksum_text(block: DecodedBlock, *, checksum_mode: str = "auto", stream=None) -> str:
    if _checksum_matches(block, mode=checksum_mode):
        return f"Checksum {_paint('OK', 'ok', stream=stream)}"
    computed = block.normalized_computed_checksum
    stored = block.normalized_checksum
    return f"Checksum {_paint('BAD', 'bad', stream=stream)} (computed 0x{computed:02X}; expected 0x{stored:02X})"


def _out_of_range_repair_selection_suffix(
    blocks: tuple[DecodedBlock, ...],
    source_block: DecodedBlock,
    expected_block_number: int | None,
    *,
    block_selection: str = "vbss",
) -> str:
    if expected_block_number is None:
        return ""

    remapped = _remap_block_number(source_block, expected_block_number)
    repair_suffix = f" - repair={', '.join(remapped.repair_actions)}"
    selection_infos = describe_track_block_selection(blocks, block_selection=block_selection)
    for index, candidate in enumerate(blocks):
        if candidate != remapped:
            continue
        selection = selection_infos[index] if index < len(selection_infos) else None
        if selection is None or not selection.eligible:
            return repair_suffix
        status = "selected" if selection.selected else "candidate"
        rank = (
            f" {selection.candidate_rank}/{selection.candidate_count}"
            if selection.candidate_rank is not None and selection.candidate_count > 0
            else ""
        )
        return f" - {status}{rank}{repair_suffix}"
    return ""


def _slot_diagnostic_state(
    report: _FrameDecodeBlocks,
    slot_index: int,
    selected_indices: set[int],
) -> tuple[str, int | None, DecodedBlock | None]:
    if slot_index < 0 or slot_index >= _constants.BLOCKS_PER_FRAME:
        return ("missing", None, None)
    if slot_index >= len(report.blocks):
        return ("missing", None, None)

    block = report.blocks[slot_index]
    global_index = report.start_index + slot_index
    status = _frame_block_status(
        block,
        global_index,
        selected_indices,
        is_empty_slot=slot_index in report.empty_slot_indices,
    )
    if status == "missing":
        return ("missing", None, block)
    if status == "non-data":
        return ("non-data", block.normalized_block_number, block)
    if status == "out-of-range":
        return ("out-of-range", block.normalized_block_number, block)
    if not block.normalized_checksum_matches:
        return ("bad-crc", block.normalized_block_number, block)
    if status == "selected":
        return ("ok:selected", block.normalized_block_number, block)
    return ("ok:candidate", block.normalized_block_number, block)


def _slot_diagnostic_text(
    report: _FrameDecodeBlocks,
    slot_index: int,
    selected_indices: set[int],
) -> tuple[str, str]:
    status, block_number, block = _slot_diagnostic_state(report, slot_index, selected_indices)
    parts = [f"slot {slot_index + 1:02d}={status}"]
    if block_number is not None and block_number >= 0:
        parts.append(f"block={block_number:03d}")
    if status == "bad-crc" and block is not None:
        parts.append(_distance_confidence_text(block))
    return (" ".join(parts), status)


def _decode_odd_even_long_for_debug(odd_bytes: bytes, even_bytes: bytes) -> int:
    odd = int.from_bytes(odd_bytes, "big")
    even = int.from_bytes(even_bytes, "big")
    return ((odd & 0x55555555) << 1) | (even & 0x55555555)


def _decode_odd_even_bytes_for_debug(odd_bytes: bytes, even_bytes: bytes) -> bytes:
    if len(odd_bytes) != len(even_bytes) or len(odd_bytes) % 4 != 0:
        raise ValueError("odd/even byte sequences must have equal lengths divisible by 4")
    decoded = bytearray()
    for offset in range(0, len(odd_bytes), 4):
        decoded.extend(
            _decode_odd_even_long_for_debug(
                odd_bytes[offset : offset + 4],
                even_bytes[offset : offset + 4],
            ).to_bytes(4, "big")
        )
    return bytes(decoded)


def _build_mfm_sector_debug_info(
    raw_track: bytes,
    sectors: tuple[DecodedSector, ...],
    *,
    repaired_sector_nrs: frozenset[int] = frozenset(),
) -> tuple[_MfmSectorDebugInfo, ...]:
    track_with_sync = inject_sector_sync_words(raw_track)
    details_by_sector_nr: dict[int, _MfmSectorDebugInfo] = {}

    for slot_index in range(SECTORS_PER_TRACK):
        start = slot_index * SECTOR_SIZE
        raw_sector = track_with_sync[start : start + SECTOR_SIZE]
        if len(raw_sector) < SECTOR_SIZE:
            continue
        info = _decode_odd_even_long_for_debug(raw_sector[4:8], raw_sector[8:12])
        track_nr = (info >> 16) & 0xFF
        sector_nr = (info >> 8) & 0xFF
        if sector_nr < 0 or sector_nr >= SECTORS_PER_TRACK or sector_nr in details_by_sector_nr:
            continue
        _decode_odd_even_bytes_for_debug(raw_sector[12:28], raw_sector[28:44])
        stored_header_checksum = _decode_odd_even_long_for_debug(raw_sector[44:48], raw_sector[48:52])
        actual_header_checksum = 0
        for offset in range(4, 44, 4):
            actual_header_checksum ^= int.from_bytes(raw_sector[offset : offset + 4], "big")
        details_by_sector_nr[sector_nr] = _MfmSectorDebugInfo(
            sector_nr=sector_nr,
            track_nr=track_nr,
            slot_index=slot_index,
            header_checksum_ok=(actual_header_checksum & 0x55555555) == stored_header_checksum,
            data_checksum_ok=True,
            repaired=sector_nr in repaired_sector_nrs,
        )

    reports: list[_MfmSectorDebugInfo] = []
    for sector in sectors:
        detail = details_by_sector_nr.get(sector.sector_nr)
        if detail is None:
            reports.append(
                _MfmSectorDebugInfo(
                    sector_nr=sector.sector_nr,
                    track_nr=None,
                    slot_index=sector.sector_nr,
                    header_checksum_ok=None,
                    data_checksum_ok=sector.checksum_ok,
                    repaired=sector.sector_nr in repaired_sector_nrs,
                )
            )
            continue
        reports.append(
            _MfmSectorDebugInfo(
                sector_nr=sector.sector_nr,
                track_nr=detail.track_nr,
                slot_index=detail.slot_index,
                header_checksum_ok=detail.header_checksum_ok,
                data_checksum_ok=sector.checksum_ok,
                repaired=detail.repaired,
            )
        )
    return tuple(reports)


def _verbose_mfm_checksum_text(detail: _MfmSectorDebugInfo, *, stream=None) -> str:
    header_text = f"Header {_status_text(detail.header_checksum_ok, stream=stream)}"
    data_text = f"Data {_status_text(detail.data_checksum_ok, stream=stream)}"
    return f"Checksum: {header_text}, {data_text}"


def _verbose_mfm_sector_label(detail: _MfmSectorDebugInfo) -> str:
    track_text = "???" if detail.track_nr is None else f"{detail.track_nr:03d}"
    return f"MFM Sector {detail.sector_nr:02d} (track {track_text})"


def _slot_overlapping_block_numbers_for_debug(slot_index: int, raw_track: bytes) -> tuple[int, ...]:
    block_bytes = max(1, max(0, len(raw_track) - 4) // max(1, BLOCKS_PER_TRACK))
    start = slot_index * SECTOR_SIZE
    stop = start + SECTOR_SIZE
    first_block = start // block_bytes
    last_block = min(BLOCKS_PER_TRACK - 1, (stop - 1) // block_bytes)
    return tuple(range(first_block, last_block + 1))


def _repair_entries_for_debug(
    current: DecodedBlock | None, entries: tuple[DecodedBlock, ...]
) -> tuple[DecodedBlock, ...]:
    if current is not None and entries and entries[0] is not current:
        entries = (current,) + tuple(block for block in entries if block is not current)
    elif current is not None and not entries:
        entries = (current,)

    seen_data: set[bytes] = set()
    deduped: list[DecodedBlock] = []
    for block in entries:
        data = block.normalized_data
        if data not in seen_data:
            seen_data.add(data)
            deduped.append(block)
            if len(deduped) == 2:
                break
    return tuple(deduped)


def _repair_entry_counts_for_debug(
    current: DecodedBlock | None,
    entries: tuple[DecodedBlock, ...],
    *,
    max_candidates_per_block: int,
) -> tuple[int, int]:
    if current is not None and entries and entries[0] is not current:
        entries = (current,) + tuple(block for block in entries if block is not current)
    elif current is not None and not entries:
        entries = (current,)

    seen_data: set[bytes] = set()
    distinct_count = 0
    for block in entries:
        data = block.normalized_data
        if data in seen_data:
            continue
        seen_data.add(data)
        distinct_count += 1

    return distinct_count, min(distinct_count, max_candidates_per_block)


def _format_repair_budget_hint(
    *,
    capped_combination_count: int,
    full_combination_count: int,
    max_combinations: int,
    max_candidates_per_block: int,
    truncated_blocks: tuple[tuple[int, int, int], ...],
) -> str:
    hints: list[str] = [f"budget {max_combinations}"]
    if full_combination_count > capped_combination_count:
        hints.append(f"uncapped {full_combination_count}")
    if truncated_blocks:
        block_text = ", ".join(
            f"{block_number:03d}:{full_count}->{used_count}"
            for block_number, full_count, used_count in truncated_blocks
        )
        hints.append(f"raise --repair-max-candidates-per-block (now {max_candidates_per_block}; blocks {block_text})")
    if capped_combination_count > max_combinations:
        hints.append("raise --repair-max-combinations")
    return "; ".join(hints)


def _format_block_candidate_counts(candidate_counts: tuple[tuple[int, int], ...]) -> str:
    return ", ".join(f"{block_number:03d}:{count}" for block_number, count in candidate_counts)


def _mfm_failure_reason(
    *,
    detail: _MfmSectorDebugInfo,
    blocks: tuple[DecodedBlock, ...],
    raw_track: bytes,
    repair_report: SelectionRepairReport | None,
    repair_budget: RepairBudget | None = None,
) -> str | None:
    if detail.header_checksum_ok is not False and detail.data_checksum_ok:
        return None

    overlapping_block_numbers = _slot_overlapping_block_numbers_for_debug(detail.slot_index, raw_track)
    if not overlapping_block_numbers:
        return None

    candidate_blocks = collect_track_block_candidates(blocks)
    selected_blocks = {block_number: entries[0] for block_number, entries in candidate_blocks.items()}
    candidate_counts: list[tuple[int, int]] = []
    missing_candidates: list[int] = []
    missing_candidates_hint: str | None = None
    combination_count = 1
    full_combination_count = 1
    effective_budget = repair_report.budget if repair_report is not None else (repair_budget or RepairBudget())
    max_combinations = effective_budget.max_combinations
    max_candidates_per_block = effective_budget.max_candidates_per_block
    truncated_blocks: list[tuple[int, int, int]] = []
    budget_exceeded = False

    for block_number in overlapping_block_numbers:
        full_count, used_count = _repair_entry_counts_for_debug(
            selected_blocks.get(block_number),
            candidate_blocks.get(block_number, ()),
            max_candidates_per_block=max_candidates_per_block,
        )
        candidate_counts.append((block_number, full_count))
        if full_count <= 1:
            missing_candidates.append(block_number)
            continue
        if used_count < full_count:
            truncated_blocks.append((block_number, full_count, used_count))
        full_combination_count *= full_count
        combination_count *= used_count
        if combination_count > max_combinations:
            budget_exceeded = True

    if missing_candidates:
        needs = ", ".join(f"{block_number:03d}" for block_number in missing_candidates)
        counts = _format_block_candidate_counts(tuple(candidate_counts))
        if combination_count <= 1:
            return f"Missing distinct candidates (blocks {needs}; counts {counts}) - no repair possible"
        missing_candidates_hint = f"missing distinct candidates for blocks {needs}; counts {counts}"

    if combination_count <= 1:
        return None

    skipped_slots = dict(repair_report.skipped_slots) if repair_report is not None else {}
    if detail.slot_index in skipped_slots:
        hint = _format_repair_budget_hint(
            capped_combination_count=skipped_slots[detail.slot_index],
            full_combination_count=full_combination_count,
            max_combinations=max_combinations,
            max_candidates_per_block=max_candidates_per_block,
            truncated_blocks=tuple(truncated_blocks),
        )
        suffix = f"; {missing_candidates_hint}" if missing_candidates_hint else ""
        return f"Fix failed after search budget ({skipped_slots[detail.slot_index]} permutations; {hint}){suffix}"

    if budget_exceeded:
        hint = _format_repair_budget_hint(
            capped_combination_count=combination_count,
            full_combination_count=full_combination_count,
            max_combinations=max_combinations,
            max_candidates_per_block=max_candidates_per_block,
            truncated_blocks=tuple(truncated_blocks),
        )
        suffix = f"; {missing_candidates_hint}" if missing_candidates_hint else ""
        return f"Fix failed after search budget ({combination_count} permutations; {hint}){suffix}"

    if truncated_blocks:
        hint = _format_repair_budget_hint(
            capped_combination_count=combination_count - 1,
            full_combination_count=max(0, full_combination_count - 1),
            max_combinations=max_combinations,
            max_candidates_per_block=max_candidates_per_block,
            truncated_blocks=tuple(truncated_blocks),
        )
        suffix = f"; {missing_candidates_hint}" if missing_candidates_hint else ""
        return f"Fix failed after {combination_count - 1} permutations; {hint}{suffix}"

    suffix = f"; {missing_candidates_hint}" if missing_candidates_hint else ""
    return f"Fix failed after {combination_count - 1} permutations{suffix}"


def _repaired_sector_nrs_from_track(
    *,
    blocks: tuple[DecodedBlock, ...],
    raw_track: bytes,
    sectors: tuple[DecodedSector, ...],
    repair_report: SelectionRepairReport | None,
) -> frozenset[int]:
    if repair_report is None or not repair_report.applied_passes:
        return frozenset()

    baseline = assemble_track_from_blocks(blocks, repair=False)
    baseline_sectors = decode_track_sectors(baseline.raw_track)
    before_by_sector = {
        detail.sector_nr: detail for detail in _build_mfm_sector_debug_info(baseline.raw_track, baseline_sectors)
    }
    after_by_sector = {detail.sector_nr: detail for detail in _build_mfm_sector_debug_info(raw_track, sectors)}

    repaired_sector_nrs: set[int] = set()
    for sector_nr, after in after_by_sector.items():
        before = before_by_sector.get(sector_nr)
        if before is None:
            continue
        before_bad = before.header_checksum_ok is False or not before.data_checksum_ok
        after_ok = after.header_checksum_ok is not False and after.data_checksum_ok
        if before_bad and after_ok:
            repaired_sector_nrs.add(sector_nr)
    return frozenset(repaired_sector_nrs)


def _build_dos_sector_debug_info(
    *,
    track_nr: int,
    sectors: tuple[DecodedSector, ...],
    dos_disk_detected: bool | None,
    repaired_sector_nrs: frozenset[int],
) -> tuple[_DosSectorDebugInfo, ...]:
    reports: list[_DosSectorDebugInfo] = []
    for sector in sorted(sectors, key=lambda entry: entry.sector_nr):
        block_index = track_nr * SECTORS_PER_TRACK + sector.sector_nr
        checksum_ok: bool | None = None
        if dos_disk_detected:
            verification = verify_dos_sector(block_index, sector.payload)
            if verification.checked:
                checksum_ok = verification.checksum_ok
        reports.append(
            _DosSectorDebugInfo(
                sector_nr=sector.sector_nr,
                block_index=block_index,
                checksum_ok=checksum_ok,
                repaired=sector.sector_nr in repaired_sector_nrs and checksum_ok is True,
            )
        )
    return tuple(reports)


def _summary_status_segment(count_text: str, label: str, marker: str, role: str, *, stream=None) -> str:
    return f"{_paint(count_text, role, stream=stream)} {_paint(f'{label} ({marker})', role, stream=stream)}"


def _normalized_block_repair_action(action: str) -> str | None:
    return {
        "sync": REPAIR_BLOCK_SYNC,
        "block number": REPAIR_BLOCK_NUMBER,
        BLOCK_NUMBER_REMAP_REPAIR: REPAIR_BLOCK_NUMBER,
        REPAIR_BLOCK_COLUMN_MIX: REPAIR_BLOCK_COLUMN_MIX,
        REPAIR_BLOCK_LINE_MIX: REPAIR_BLOCK_LINE_MIX,
        REPAIR_BLOCK_SPARSE_LINE_MIX: REPAIR_BLOCK_SPARSE_LINE_MIX,
        REPAIR_BLOCK_SPARSE_ROW_MIX: REPAIR_BLOCK_SPARSE_ROW_MIX,
        ADFW_BIT_REPAIR: REPAIR_BLOCK_ADFW,
    }.get(action)


def _count_block_repair_categories(blocks: Iterable[DecodedBlock]) -> tuple[tuple[str, int], ...]:
    counts: dict[str, int] = defaultdict(int)
    for block in blocks:
        repair_actions = getattr(block, "repair_actions", None)
        if not isinstance(repair_actions, tuple):
            continue
        categories = {
            category
            for category in (_normalized_block_repair_action(action) for action in repair_actions)
            if category is not None
        }
        for category in categories:
            counts[category] += 1
    return tuple((category, counts[category]) for category in REPAIR_BLOCK_CHOICES if counts.get(category, 0) > 0)


def _format_block_repair_counts(blocks: Iterable[DecodedBlock]) -> str | None:
    counts = _count_block_repair_categories(blocks)
    if not counts:
        return None
    return ", ".join(f"{category}={count}" for category, count in counts)


def _legend_entries(*, stream=None) -> str:
    return " ".join(
        (
            _paint("+=selected", "selected", stream=stream),
            _paint("OK=ok not selected", "ok", stream=stream),
            _paint("-=bad checksum", "bad", stream=stream),
            _paint("X=not recognized", "bad", stream=stream),
            _paint("N=non-data", "duplicate", stream=stream),
            _paint("!=out-of-range", "light-blue", stream=stream),
        )
    )


def _report_track_frame_blocks_very_verbose(
    *,
    source: FrameSource | None,
    frame_reports: tuple[_FrameDecodeBlocks, ...],
    blocks: tuple[DecodedBlock, ...],
    sectors: tuple[DecodedSector, ...],
    raw_track: bytes,
    options: _TrackFrameVerboseReportOptions,
    stream=None,
) -> None:
    stream = sys.stdout if stream is None else stream
    report_options = options
    selected_indices = _selected_frame_entry_indices(frame_reports)
    layout = _infer_track_block_layout(frame_reports)
    repaired_sector_nrs = _repaired_sector_nrs_from_track(
        blocks=blocks,
        raw_track=raw_track,
        sectors=sectors,
        repair_report=report_options.repair_report,
    )

    for report_index, report in enumerate(frame_reports):
        summary = _build_frame_verbose_summary(
            report,
            checksum_mode=report_options.checksum_mode,
            selected_indices=selected_indices,
        )
        _print_frame_verbose_summary(
            source=source,
            report=report,
            summary=summary,
            options=report_options,
            stream=stream,
        )
        _print_frame_verbose_slots(
            report=report,
            report_index=report_index,
            blocks=blocks,
            selected_indices=selected_indices,
            options=report_options,
            stream=stream,
            layout=layout,
        )

    _print_verbose_mfm_details(
        frame_reports=frame_reports,
        blocks=blocks,
        raw_track=raw_track,
        sectors=sectors,
        repaired_sector_nrs=repaired_sector_nrs,
        options=report_options,
        stream=stream,
    )
    _print_verbose_dos_details(
        sectors=sectors,
        repaired_sector_nrs=repaired_sector_nrs,
        options=report_options,
        stream=stream,
    )


def _report_track_frame_blocks(
    *,
    source: FrameSource | None = None,
    frame_reports: tuple[_FrameDecodeBlocks, ...],
    start_time: float,
    show_timestamps: bool,
    show_wall_time: bool = False,
    stream=None,
) -> None:
    stream = sys.stdout if stream is None else stream
    selected_indices = _selected_frame_entry_indices(frame_reports)

    for report in frame_reports:
        empty_slot_block_numbers = {
            slot_index: BLOCKS_PER_TRACK + order for order, slot_index in enumerate(report.empty_slot_indices[:2])
        }
        elapsed = time.perf_counter() - start_time
        prefix = _frame_prefix(
            source,
            report.frame_number,
            show_timestamps=show_timestamps,
            wall_elapsed=elapsed,
            show_wall_time=show_wall_time,
        )
        selected_count = 0
        duplicate_count = 0
        missing_count = 0
        non_data_count = 0
        out_of_range_count = 0

        for slot_index, block in enumerate(report.blocks):
            global_index = report.start_index + slot_index
            status = _frame_block_status(
                block,
                global_index,
                selected_indices,
                is_empty_slot=slot_index in report.empty_slot_indices,
            )
            if status == "selected":
                selected_count += 1
            elif status == "candidate":
                duplicate_count += 1
            elif status == "non-data":
                non_data_count += 1
            elif status == "out-of-range":
                out_of_range_count += 1
            else:
                missing_count += 1

        _frame_id = (
            source.display_frame_id(report.frame_number)
            if (source is not None and hasattr(source, "display_frame_id"))
            else f"{report.frame_number:04d}"
        )
        frame_label = _paint(f"Frame {_frame_id}", "frame", stream=stream)
        selected_text = _paint(f"selected={selected_count}", "ok", stream=stream)
        duplicate_text = _paint(f"duplicate={duplicate_count}", "duplicate", stream=stream)
        missing_text = _paint(f"missing={missing_count}", "bad", stream=stream)
        non_data_text = _paint(f"non-data={non_data_count}", "track", stream=stream)
        out_of_range_text = _paint(f"out-of-range={out_of_range_count}", "bad", stream=stream)
        prefix_text = f"{prefix} " if prefix else ""
        print(
            f"{prefix_text}{frame_label}: "
            f"{selected_text} {duplicate_text} "
            f"{missing_text} "
            f"{non_data_text} {out_of_range_text}",
            file=stream,
        )

        for slot_index, block in enumerate(report.blocks):
            global_index = report.start_index + slot_index
            status = _frame_block_status(
                block,
                global_index,
                selected_indices,
                is_empty_slot=slot_index in report.empty_slot_indices,
            )
            if status == "missing":
                continue
            if status == "selected":
                marker = "*"
                marker_role = "ok"
            elif status == "candidate":
                marker = "~"
                marker_role = "duplicate"
            elif status == "non-data":
                marker = "="
                marker_role = "track"
            else:
                marker = "!"
                marker_role = "bad"
            block_role = "track" if status == "non-data" else ("bad" if status == "out-of-range" else marker_role)
            status_suffix = " non-data" if status == "non-data" else ""
            display_block_number = empty_slot_block_numbers.get(slot_index, block.normalized_block_number)
            checksum_role = "ok" if _checksum_match_kind(block) != "bad" else "bad"
            print(
                f"  {_paint(marker, marker_role, stream=stream)} "
                f"slot={slot_index:02d} "
                f"{_paint(f'block={display_block_number:03d}', block_role, stream=stream)}{status_suffix} "
                f"{_paint(_checksum_status_text(block), checksum_role, stream=stream)} "
                f"{_distance_confidence_text_colored(block, stream=stream)}",
                file=stream,
            )


def _track_block_provenance(
    frame_reports: tuple[_FrameDecodeBlocks, ...],
) -> dict[int, tuple[tuple[int, int, DecodedBlock], ...]]:
    candidates: dict[int, list[tuple[tuple[int, int, int, float, float], int, int, DecodedBlock]]] = {}
    for report in frame_reports:
        for slot_index, block in enumerate(report.blocks):
            block_number = block.normalized_block_number
            if not block.normalized_header_is_expected:
                continue
            if block_number < 0 or block_number >= BLOCKS_PER_TRACK:
                continue
            candidates.setdefault(block_number, []).append(
                (block_candidate_score(block), report.frame_number, slot_index, block)
            )

    return {
        block_number: tuple(
            (frame_number, slot_index, block)
            for _, frame_number, slot_index, block in sorted(
                entries,
                key=lambda entry: (entry[0], entry[1], entry[2]),
                reverse=True,
            )
        )
        for block_number, entries in candidates.items()
    }


def _format_track_repair_messages(
    repair_report: SelectionRepairReport | None,
    frame_reports: tuple[_FrameDecodeBlocks, ...],
) -> tuple[str, ...]:
    if repair_report is None:
        return ()

    messages: list[str] = []
    for slot_index, combination_count in repair_report.skipped_slots:
        messages.append(
            f"repair skipped slot {slot_index:02d}: {combination_count} combinations exceeded search budget"
        )
    return tuple(messages)
