"""Build and write the ``.vbss`` dump of a FileSystem / FAST / FASTCOMPR backup restore."""

from __future__ import annotations

from pathlib import Path

from ._phase1_vbs_dump import _build_video_geometry
from ._vbs_file_dump import VbsFileDump, write_vbs_file_dump
from .file_restore import FileBackupDecodeSummary, _fast_rs_layout

FAST_BACKUP_TYPE_CODES = frozenset((5, 6))


def fast_rs_section_rows() -> list[list[int]]:
    """Bitplane row ranges ``[start, end)`` of the TOP/MID/BOTTOM RS sections for the active video system."""
    layout = _fast_rs_layout()
    return [
        [layout.top_data_start_row, layout.top_trailer_row + 1],
        [layout.mid_header_row, layout.mid_trailer_row + 1],
        [layout.bottom_header_row, layout.bottom_data_end_row],
    ]


def _decode_bbox_and_row_offset(result) -> tuple[tuple[int, int, int, int], int]:
    data_decode = getattr(result, "data_decode", None)
    if data_decode is not None:
        return data_decode.to_analysis_bbox(), data_decode.row_offset or 0
    return result.header.to_analysis_bbox(), result.header.row_offset or 0


def build_file_backup_dump(
    *,
    result,
    summary: FileBackupDecodeSummary,
    input_path: Path,
    invocation_options: dict[str, object] | None,
) -> VbsFileDump:
    parsed = result.header.parsed
    type_code = int(parsed.type_code)
    bbox, row_offset = _decode_bbox_and_row_offset(result)
    video_geometry = _build_video_geometry(
        sequence_result=result,
        first_data_frame=summary.first_data_frame,
        bbox=bbox,
        row_offset=row_offset,
    )
    video_geometry["last_frame"] = summary.last_frame
    if type_code in FAST_BACKUP_TYPE_CODES:
        video_geometry["fast_rs_sections"] = fast_rs_section_rows()
    return VbsFileDump(
        label=summary.label,
        source_path=str(input_path),
        backup_type_code=type_code,
        backup_type_name=getattr(parsed, "type_name", None),
        first_data_frame=summary.first_data_frame,
        last_frame=summary.last_frame,
        invocation=invocation_options,
        video_geometry=video_geometry,
        chunks=summary.dump_chunks,
        frames=summary.dump_frames,
        directory_count=summary.directory_count,
        file_count=summary.file_count,
        total_bytes=summary.total_bytes,
        expected_total_bytes=summary.expected_total_bytes,
        error_count=summary.error_count,
        interrupted=summary.interrupted,
        recovered_directory_count=summary.recovered_directory_count,
        recovered_file_count=summary.recovered_file_count,
        quality_score_bp=summary.quality_score_bp,
        recovery_score_bp=summary.recovery_score_bp,
        uncorrected_errors=summary.uncorrected_errors,
        damaged_files=summary.damaged_files,
        tracksync_frames=summary.tracksync_frames,
    )


def file_backup_dump_path(output_path: Path) -> Path:
    """``<output root>/vbss/<backup directory name>.vbss``, next to the floppy dumps; never overwrites."""
    candidate = output_path.parent / "vbss" / f"{output_path.name}.vbss"
    index = 1
    while candidate.exists():
        candidate = output_path.parent / "vbss" / f"{output_path.name} ({index}).vbss"
        index += 1
    return candidate


def write_file_backup_dump(dump: VbsFileDump, output_path: Path, *, dry_run: bool) -> Path:
    dump_path = file_backup_dump_path(output_path)
    if not dry_run:
        dump_path.parent.mkdir(parents=True, exist_ok=True)
        write_vbs_file_dump(dump_path, dump)
    return dump_path
