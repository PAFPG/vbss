from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from ._observation_groups import classify_frame_blocks, frame_phase
from ._track_reporting import _expected_block_number_for_frame_slot
from .block_decode import BLOCK_NUMBER_REMAP_REPAIR
from .constants import BLOCKS_PER_TRACK, SECTOR_SIZE, SECTORS_PER_TRACK
from .floppy_restore import (
    _assemble_selected_track_blocks,
    _sector_header_checksum_ok,
    decode_sector_payload,
    describe_track_block_selection,
)
from .header_decode import HEADER_BACKUPSYNC_BLOCK_INDEX, _header_tracksync_block_index
from .vbs_dump import VbsDiskDump, VbsFrameReport, VbsFrameSlotError, VbsTrackDump


@dataclass(frozen=True)
class _Phase1TrackDumpBuildResult:
    track_nr: int
    track_dump: VbsTrackDump


@dataclass(frozen=True)
class _Phase1TrackDumpBuildContext:
    serialize_selected_blocks_only: bool
    block_selection: object
    select_best_track_blocks: object
    infer_track_block_layout: object
    canonicalize_vbs_slot_errors: object
    describe_track_block_selection: object


@dataclass(frozen=True)
class _Phase1VbsDumpContent:
    input_path: Path | None
    first_data_frame: int
    detected_vbs_version: str | None
    invocation_options: dict[str, object] | None
    vbs_track_dumps: tuple[VbsTrackDump, ...]
    video_geometry: dict[str, object]
    report_metadata: dict[str, object] | None = None


@dataclass(frozen=True)
class _Phase1VbsDumpIoContext:
    dry_run: bool
    split_log: bool
    unique_output_path_with_companion_suffixes: object
    output_path_with_label: object
    split_backup_log_path_for_dump: object
    write_vbs_dump: object
    paint: object


def _reserve_vbs_dump_path(output_path: Path, *, io_context: _Phase1VbsDumpIoContext) -> Path:
    if not io_context.split_log:
        return io_context.unique_output_path_with_companion_suffixes(output_path, ())

    candidate_index = 0
    while True:
        if candidate_index == 0:
            candidate = output_path
        else:
            candidate = output_path.with_name(f"{output_path.stem} ({candidate_index}){output_path.suffix}")
        split_log_path = io_context.split_backup_log_path_for_dump(candidate)
        if not candidate.exists() and not split_log_path.exists():
            return candidate
        candidate_index += 1


def _build_phase1_track_dump(
    track_result,
    *,
    context: _Phase1TrackDumpBuildContext,
) -> _Phase1TrackDumpBuildResult:
    track_nr = (
        track_result.detected_track_nr if track_result.detected_track_nr is not None else track_result.track_index
    )
    # Learn this track's block layout from the decoded block numbers so out-of-range
    # slots get the right expected block regardless of VBS 1.x variant / phase.
    track_block_layout = context.infer_track_block_layout(track_result.frame_reports)

    selected_blocks = _select_track_dump_blocks(track_result.blocks, context=context)
    serialized_blocks = selected_blocks if context.serialize_selected_blocks_only else track_result.blocks
    # Frame reports carry the source frame of every serialized block. Merge counts
    # independent confirmations per source frame, so the reports may only be trimmed
    # together with their blocks.
    frame_reports = (
        _trim_serialized_trailing_frame_reports(track_result.frame_reports, selected_blocks)
        if context.serialize_selected_blocks_only
        else track_result.frame_reports
    )
    provenance = (
        None
        if context.serialize_selected_blocks_only
        else classify_frame_blocks(frame_reports, blocks=serialized_blocks, track_nr=track_result.detected_track_nr)
    )

    frame_tracks = {} if provenance is None else dict(provenance.frame_tracks)
    block_selection_infos = context.describe_track_block_selection(
        serialized_blocks,
        block_selection=context.block_selection,
        observation_groups=None if provenance is None else provenance.groups,
        foreign_blocks=None if provenance is None else provenance.foreign,
    )
    bad_candidate_categories = _bad_candidate_categories(serialized_blocks, block_selection_infos)
    frame_reports_for_vbs = tuple(
        VbsFrameReport(
            frame_number=frame_report.frame_number,
            decoded_track_nr=frame_tracks.get(frame_report.frame_number),
            repeat_number=_decoded_repeat_number(frame_report.blocks),
            slot_statuses=tuple(_decoded_slot_status(block) for block in frame_report.blocks),
            slot_block_numbers=_canonical_slot_block_numbers(frame_report, report_index, track_block_layout),
            start_index=frame_report.start_index,
            block_count=len(frame_report.blocks),
            slot_blocks=frame_report.blocks,
            empty_slot_indices=frame_report.empty_slot_indices,
            frame_top=frame_report.frame_top,
            unknown_slots=sum(1 for err in canonical_slot_errors if err.category == "Unknown"),
            missing_slots=0,
            bad_checksum_slots=sum(1 for err in canonical_slot_errors if err.category == "Bad checksum"),
            out_of_range_slots=sum(1 for err in canonical_slot_errors if err.category == "Out of range"),
            out_of_order_slots=sum(1 for err in canonical_slot_errors if err.category == "Out of order"),
            non_data_slots=sum(1 for err in canonical_slot_errors if err.category == "Non-data"),
            empty_slots=sum(1 for err in canonical_slot_errors if err.category == "Empty"),
            tracksync_slots=sum(1 for err in canonical_slot_errors if err.category == "Tracksync"),
            slot_errors=canonical_slot_errors + _bad_candidate_slot_errors(frame_report, bad_candidate_categories),
        )
        for report_index, frame_report in enumerate(frame_reports)
        for canonical_slot_errors in (
            context.canonicalize_vbs_slot_errors(
                frame_report,
                report_index,
                track_block_layout,
            ),
        )
    )
    return _Phase1TrackDumpBuildResult(
        track_nr=track_nr,
        track_dump=VbsTrackDump(
            source_track_index=track_result.track_index,
            start_frame=track_result.start_frame,
            track_nr=track_nr,
            present_block_count=track_result.present_block_count,
            missing_block_count=track_result.missing_block_count,
            selected_bad_checksum=track_result.selected_bad_checksum,
            selected_sum_checksum=track_result.selected_sum_checksum,
            selected_crc8_checksum=track_result.selected_crc8_checksum,
            blocks=serialized_blocks,
            block_selection=context.block_selection,
            block_selection_infos=block_selection_infos,
            sector_numbers=_track_sector_numbers(serialized_blocks, block_selection_infos, track_nr),
            frame_reports=frame_reports_for_vbs,
            remap_sources=_remap_block_sources(serialized_blocks, frame_reports),
        ),
    )


def _track_sector_numbers(blocks, selection_infos, track_nr: int | None) -> tuple[int | None, ...]:
    selected = {
        block.normalized_block_number: block
        for block, info in zip(blocks, selection_infos, strict=False)
        if info.selected
        and block.normalized_header_is_expected
        and 0 <= block.normalized_block_number < BLOCKS_PER_TRACK
    }
    raw_track = _assemble_selected_track_blocks(selected).raw_track
    numbers: list[int | None] = []
    for slot in range(SECTORS_PER_TRACK):
        raw_sector = raw_track[slot * SECTOR_SIZE : (slot + 1) * SECTOR_SIZE]
        sector = decode_sector_payload(raw_sector)
        valid = (
            _sector_header_checksum_ok(raw_sector)
            and ((raw_sector[4] & 0x55) << 1 | (raw_sector[8] & 0x55)) == 0xFF
            and sector.track_nr == track_nr
            and 0 <= sector.sector_nr < SECTORS_PER_TRACK
        )
        numbers.append(sector.sector_nr if valid else None)
    return tuple(number if number is not None and numbers.count(number) == 1 else None for number in numbers)


def _apply_phase2_track_selection(track: VbsTrackDump, selected_blocks) -> VbsTrackDump:
    remaining = dict(selected_blocks)
    blocks = list(track.blocks)
    infos = []
    for block, info in zip(track.blocks, track.block_selection_infos, strict=True):
        number = block.normalized_block_number
        selected = remaining.get(number) == block
        infos.append(replace(info, selected=selected))
        if selected:
            remaining.pop(number)
    appended = tuple(remaining[number] for number in sorted(remaining))
    blocks.extend(appended)
    infos.extend(
        replace(info, selected=True)
        for info in describe_track_block_selection(appended, block_selection=track.block_selection)
    )
    return replace(
        track,
        blocks=tuple(blocks),
        block_selection_infos=tuple(infos),
        sector_numbers=_track_sector_numbers(blocks, infos, track.track_nr),
    )


def _decoded_repeat_number(blocks) -> int | None:
    phase = frame_phase(blocks)
    return None if phase is None else {10: 1, 6: 1, 5: 2, 11: 2, 0: 3}.get(phase[1])


def _remap_block_sources(blocks, frame_reports) -> tuple[tuple[int, int, int], ...]:
    """Source (frame, slot) of each appended block-number remap.

    A remap copies an out-of-range slot block with the expected number, keeping its data; the
    augmentation step takes slots in frame-report order and skips data it already holds, so the
    first unused slot with the same data and an out-of-range number is the source.
    """
    remap_indices = [index for index, block in enumerate(blocks) if BLOCK_NUMBER_REMAP_REPAIR in block.repair_actions]
    if not remap_indices:
        return ()
    slots = [
        (report.frame_number, slot_index, block)
        for report in frame_reports
        for slot_index, block in enumerate(report.blocks)
        if block is not None
        and block.normalized_header_is_expected
        and not 0 <= block.normalized_block_number < BLOCKS_PER_TRACK
    ]
    used: set[tuple[int, int]] = set()
    sources: list[tuple[int, int, int]] = []
    for index in remap_indices:
        remap = blocks[index]
        for frame_number, slot_index, block in slots:
            if (frame_number, slot_index) not in used and block.data == remap.data:
                used.add((frame_number, slot_index))
                sources.append((index, frame_number, slot_index))
                break
    return tuple(sources)


def _bad_candidate_categories(blocks, block_selection_infos) -> dict[int, str]:
    """Block numbers whose two or three eligible reads all fail the VBS checksum: "N bad candidates"."""
    eligible_by_number: dict[int, list[bool]] = {}
    for block, info in zip(blocks, block_selection_infos, strict=False):
        if info.eligible:
            eligible_by_number.setdefault(block.normalized_block_number, []).append(bool(info.checksum_ok))
    return {
        block_number: f"{len(checksums)} bad candidates"
        for block_number, checksums in eligible_by_number.items()
        if len(checksums) in (2, 3) and not any(checksums)
    }


def _bad_candidate_slot_errors(frame_report, bad_candidate_categories: dict[int, str]) -> tuple[VbsFrameSlotError, ...]:
    if not bad_candidate_categories:
        return ()
    errors: list[VbsFrameSlotError] = []
    for slot_index, block in enumerate(frame_report.blocks):
        if block is None or not block.normalized_header_is_expected or block.normalized_checksum_matches:
            continue
        category = bad_candidate_categories.get(block.normalized_block_number)
        if category is not None:
            errors.append(VbsFrameSlotError(category, slot_index, block.normalized_block_number))
    return tuple(errors)


def _canonical_slot_block_numbers(frame_report, report_index: int, track_block_layout) -> tuple[int | None, ...]:
    """Block number per slot: the decoded number when it is valid, otherwise the expected one.

    A missing, out-of-range or checksum-bad decoded number is replaced by the number the slot should
    carry from the frame's own rotation or the track's learned layout. Slots without a recognized
    header have no number.
    """
    numbers: list[int | None] = []
    for slot_index, block in enumerate(frame_report.blocks):
        if block is None or not block.normalized_header_is_expected:
            numbers.append(None)
            continue
        decoded = block.normalized_block_number
        decoded_valid = 0 <= decoded < BLOCKS_PER_TRACK
        if decoded_valid and block.normalized_checksum_matches:
            numbers.append(decoded)
            continue
        expected = _expected_block_number_for_frame_slot(frame_report, slot_index, report_index, track_block_layout)
        numbers.append(expected if expected is not None else (decoded if decoded_valid else None))
    return tuple(numbers)


def _decoded_slot_status(block) -> str:
    if block is None or not block.normalized_header_is_expected:
        return "none"
    if not 0 <= block.normalized_block_number < BLOCKS_PER_TRACK:
        return "bad"
    return "ok" if block.normalized_checksum_matches else "bad"


def _select_track_dump_blocks(blocks, *, context: _Phase1TrackDumpBuildContext):
    try:
        return context.select_best_track_blocks(blocks, block_selection=context.block_selection)
    except TypeError as exc:
        if "block_selection" not in str(exc):
            raise
        return context.select_best_track_blocks(blocks)


def _trim_serialized_trailing_frame_reports(frame_reports, selected_blocks):
    if not frame_reports or not selected_blocks:
        return frame_reports

    selected_by_block_number = {
        block.normalized_block_number: block for block in selected_blocks if 0 <= block.normalized_block_number < 94
    }
    if not selected_by_block_number:
        return frame_reports

    # Keep the frame reports up to (and including) the last frame that contributed a
    # SELECTED block. Trailing frames holding only unselected copies (noisy redundant
    # tails) add nothing to the dump and are trimmed.
    for index in range(len(frame_reports) - 1, -1, -1):
        frame_report = frame_reports[index]
        if any(
            selected_by_block_number.get(block.normalized_block_number) == block
            for block in frame_report.blocks
            if 0 <= block.normalized_block_number < 94
        ):
            return frame_reports[: index + 1]
    return frame_reports


def _build_video_geometry(
    *, sequence_result, first_data_frame: int, bbox: tuple[int, int, int, int], row_offset: int
) -> dict[str, object]:
    video_geometry: dict[str, object] = {
        "first_data_frame": first_data_frame,
        "data_decode_bbox": list(bbox),
        "row_offset": row_offset,
    }
    sr_anchor_xs = getattr(sequence_result, "anchor_xs", None)
    if sr_anchor_xs is not None:
        video_geometry["approx_y0"] = sequence_result.approx_y0
        video_geometry["approx_y1"] = sequence_result.approx_y1
        video_geometry["sync_anchor_xs"] = list(sr_anchor_xs)
    header_frame = getattr(sequence_result, "header_frame", None)
    if header_frame is not None:
        video_geometry["header_frame"] = header_frame
    sync_frames = getattr(sequence_result, "sync_frames", None)
    if sync_frames is not None:
        video_geometry["sync_frames"] = list(sync_frames)
    data_sync_frames = getattr(sequence_result, "data_sync_frames", None)
    if data_sync_frames is not None:
        video_geometry["data_sync_frames"] = list(data_sync_frames)

    _add_sequence_header_geometry(video_geometry, getattr(sequence_result, "header", None))
    _add_data_decode_geometry(video_geometry, getattr(sequence_result, "data_decode", None))
    return video_geometry


def _add_sequence_header_geometry(video_geometry: dict[str, object], sequence_header) -> None:
    if sequence_header is None:
        return

    header_y0 = getattr(sequence_header, "y0", None)
    header_y1 = getattr(sequence_header, "y1", None)
    header_anchor_xs = getattr(sequence_header, "anchor_xs", None)
    header_block_indices = getattr(sequence_header, "block_indices", None)
    if header_y0 is not None:
        video_geometry["header_y0"] = header_y0
    if header_y1 is not None:
        video_geometry["header_y1"] = header_y1
    if header_anchor_xs is not None:
        video_geometry["header_anchor_xs"] = list(header_anchor_xs)
    if header_block_indices is not None:
        video_geometry["header_block_indices"] = list(header_block_indices)
    # The header detector aligns the BACKUPSYNC marker to this slot and verifies TRACKSYNC in the other.
    video_geometry["header_backupsync_slot"] = HEADER_BACKUPSYNC_BLOCK_INDEX
    video_geometry["header_tracksync_slot"] = _header_tracksync_block_index()
    header_parsed = getattr(sequence_header, "parsed", None)
    if header_parsed is not None:
        header_type_code = getattr(header_parsed, "type_code", None)
        if header_type_code is not None:
            video_geometry["header_type_code"] = header_type_code


def _add_data_decode_geometry(video_geometry: dict[str, object], data_decode) -> None:
    if data_decode is None:
        return

    data_decode_anchor_xs = getattr(data_decode, "anchor_xs", None)
    data_decode_y0 = getattr(data_decode, "y0", None)
    data_decode_y1 = getattr(data_decode, "y1", None)
    data_decode_frames = getattr(data_decode, "frames", None)
    if data_decode_anchor_xs is not None:
        video_geometry["anchor_xs"] = list(data_decode_anchor_xs)
    if data_decode_y0 is not None:
        video_geometry["data_decode_y0"] = data_decode_y0
    if data_decode_y1 is not None:
        video_geometry["data_decode_y1"] = data_decode_y1
    if data_decode_frames is not None:
        video_geometry["data_decode_frames"] = data_decode_frames


def _write_phase1_vbs_dump(
    *,
    output_path: Path,
    disk_label: str,
    content: _Phase1VbsDumpContent,
    io_context: _Phase1VbsDumpIoContext,
) -> tuple[Path | None, tuple[str, ...]]:
    vbs_dump_path: Path | None = None
    vbs_dump_companion_suffixes: tuple[str, ...] = ()
    if content.input_path is None:
        return vbs_dump_path, vbs_dump_companion_suffixes

    vbs_dump_companion_suffixes = (".log",) if io_context.split_log else ()
    vbs_dump_path = _reserve_vbs_dump_path(output_path.with_suffix(".vbss"), io_context=io_context)
    if not io_context.dry_run:
        vbs_dump_path.parent.mkdir(parents=True, exist_ok=True)
        io_context.write_vbs_dump(
            vbs_dump_path,
            VbsDiskDump(
                label=disk_label,
                source_path=str(content.input_path),
                first_data_frame=content.first_data_frame,
                detected_vbs_version=content.detected_vbs_version,
                invocation=content.invocation_options,
                disk_identification=None,
                resolved_label=None,
                tracks=content.vbs_track_dumps,
                video_geometry=content.video_geometry,
                report_metadata=content.report_metadata,
            ),
        )
        print(f"  Saved VBS dump: {io_context.paint(str(vbs_dump_path), 'track')}")
    return vbs_dump_path, vbs_dump_companion_suffixes


def _rewrite_phase1_vbs_dump(
    *,
    vbs_dump_path: Path | None,
    vbs_dump_companion_suffixes: tuple[str, ...],
    phase2_disk_identification,
    resolved_disk_label: str,
    current_disk_label: str,
    content: _Phase1VbsDumpContent,
    io_context: _Phase1VbsDumpIoContext,
    phase2_result: dict[str, object] | None = None,
) -> Path | None:
    if vbs_dump_path is None:
        return None

    rewrite_vbs_dump = (
        phase2_disk_identification is not None or phase2_result is not None or resolved_disk_label != current_disk_label
    )
    if rewrite_vbs_dump and resolved_disk_label != current_disk_label:
        resolved_vbs_dump_path = io_context.output_path_with_label(vbs_dump_path, resolved_disk_label)
        if resolved_vbs_dump_path != vbs_dump_path:
            resolved_vbs_dump_path = _reserve_vbs_dump_path(resolved_vbs_dump_path, io_context=io_context)
        if not io_context.dry_run:
            io_context.write_vbs_dump(
                resolved_vbs_dump_path,
                VbsDiskDump(
                    label=current_disk_label,
                    source_path=str(content.input_path),
                    first_data_frame=content.first_data_frame,
                    detected_vbs_version=content.detected_vbs_version,
                    invocation=content.invocation_options,
                    disk_identification=phase2_disk_identification,
                    resolved_label=resolved_disk_label,
                    tracks=content.vbs_track_dumps,
                    video_geometry=content.video_geometry,
                    report_metadata=content.report_metadata,
                    phase2_result=phase2_result,
                ),
            )
            if resolved_vbs_dump_path != vbs_dump_path and vbs_dump_path.exists():
                vbs_dump_path.unlink()
                print(f"  Updated VBS dump path: {io_context.paint(str(resolved_vbs_dump_path), 'track')}")
        else:
            print(f"  Dry run: would save VBS dump to {io_context.paint(str(resolved_vbs_dump_path), 'track')}")
        return resolved_vbs_dump_path

    if rewrite_vbs_dump and not io_context.dry_run:
        io_context.write_vbs_dump(
            vbs_dump_path,
            VbsDiskDump(
                label=current_disk_label,
                source_path=str(content.input_path),
                first_data_frame=content.first_data_frame,
                detected_vbs_version=content.detected_vbs_version,
                invocation=content.invocation_options,
                disk_identification=phase2_disk_identification,
                resolved_label=resolved_disk_label,
                tracks=content.vbs_track_dumps,
                video_geometry=content.video_geometry,
                phase2_result=phase2_result,
                report_metadata=content.report_metadata,
            ),
        )
    if io_context.dry_run:
        print(f"  Dry run: would save VBS dump to {io_context.paint(str(vbs_dump_path), 'track')}")
    return vbs_dump_path
