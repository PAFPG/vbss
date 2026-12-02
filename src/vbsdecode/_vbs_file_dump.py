"""``.vbss`` dump of a FileSystem / FAST / FASTCOMPR backup restore.

Floppy dumps (``vbsdecode-disk-dump``) keep per-track VBS block candidates for ADF assembly. File backups have
no tracks; this dump keeps what the restore decoded per chunk and per video frame so the ``--inspect`` inspector can
show it without decoding anything itself.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from ._vbs_dump_codec import VBS_DUMP_VERSION, VbsDiskDump, block_from_dict, block_to_dict, disk_dump_from_dict
from .block_decode import DecodedBlock
from .compressed_io import compress_bytes, decode_text_bytes, decompressed_prefix

VBS_FILE_DUMP_FORMAT = "vbsdecode-file-dump"
VBS_DISK_DUMP_FORMAT = "vbsdecode-disk-dump"

FILE_SECTION_TREE = "tree"
FILE_SECTION_PAYLOAD = "payload"


@dataclass(frozen=True)
class VbsFileSlotSample:
    slot_index: int
    block: DecodedBlock
    bbox: tuple[int, int, int, int]
    row_offset: int
    anchor_xs: tuple[int, int, int, int] | None = None


@dataclass(frozen=True)
class VbsFileFrameReport:
    """One decoded video frame of a file backup.

    Standard backups store the VBS block of every 17-row slot in ``slot_blocks``. FAST/FASTCOMPR backups store
    the absolute RS block numbers of the TOP/MID/BOTTOM sections in ``rs_block_numbers`` (``None`` when the
    frame's RS headers could not be read) and how many of those blocks were first seen in this frame.
    ``slot_statuses`` holds the restore's own verdict per slot or RS section: "ok" (accepted with a valid
    checksum / readable RS headers), "bad" (checksum failed / unreadable RS headers), or "none" (no data block).
    """

    frame_number: int
    chunk_index: int
    section: str
    bbox: tuple[int, int, int, int]
    row_offset: int
    slot_blocks: tuple[DecodedBlock, ...] = ()
    slot_statuses: tuple[str, ...] = ()
    rs_block_numbers: tuple[int, int, int] | None = None
    rs_new_blocks: int = 0
    header_repairs: tuple[VbsFileBlockRepair, ...] = ()
    jitter_samples: tuple[VbsFileSlotSample, ...] = ()


@dataclass(frozen=True)
class VbsFileBlockRepair:
    block: DecodedBlock
    methods: tuple[str, ...]
    source_slots: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class VbsFileChunkReport:
    index: int
    section: str
    start_frame: int
    end_frame: int
    bbox: tuple[int, int, int, int]
    row_offset: int
    data_start_frame: int | None = None
    present_blocks: int = 0
    prefix_blocks: int = 0
    checksum_blocks: int = 0
    corrected_errors: int | None = None
    payload_bytes: int = 0
    bad_block_numbers: tuple[int, ...] = ()
    repairs: tuple[VbsFileBlockRepair, ...] = ()
    bad_slot_reads: int | None = None
    missing_slot_reads: int | None = None


@dataclass(frozen=True)
class VbsFileDump:
    label: str
    source_path: str
    backup_type_code: int
    backup_type_name: str | None
    first_data_frame: int | None
    last_frame: int | None
    invocation: dict[str, object] | None
    video_geometry: dict[str, object] | None
    chunks: tuple[VbsFileChunkReport, ...]
    frames: tuple[VbsFileFrameReport, ...]
    directory_count: int = 0
    file_count: int = 0
    total_bytes: int = 0
    expected_total_bytes: int | None = None
    error_count: int = 0
    interrupted: bool = False
    recovered_directory_count: int = 0
    recovered_file_count: int = 0
    quality_score_bp: int | None = None
    recovery_score_bp: int | None = None
    uncorrected_errors: int | None = None
    damaged_files: tuple[str, ...] = ()
    tracksync_frames: tuple[int, ...] = ()
    version: int = VBS_DUMP_VERSION
    source_version: int | None = None

    @property
    def backup_label(self) -> str:
        return self.label


def _bbox_to_list(bbox: tuple[int, int, int, int]) -> list[int]:
    return [int(value) for value in bbox]


def _bbox_from_list(value: object) -> tuple[int, int, int, int]:
    items = [int(item) for item in list(value)]  # type: ignore[arg-type]
    if len(items) != 4:
        raise ValueError(f"invalid bbox in file dump: {value!r}")
    return items[0], items[1], items[2], items[3]


def _file_block_repair_to_dict(repair: VbsFileBlockRepair) -> dict[str, object]:
    return {
        "block": block_to_dict(repair.block),
        "methods": list(repair.methods),
        "source_slots": [list(slot) for slot in repair.source_slots],
    }


def _file_block_repair_from_dict(payload: dict[str, object]) -> VbsFileBlockRepair:
    return VbsFileBlockRepair(
        block=block_from_dict(payload["block"]),
        methods=tuple(payload["methods"]),
        source_slots=tuple((int(frame), int(slot)) for frame, slot in payload["source_slots"]),
    )


def file_frame_effective_blocks(report: VbsFileFrameReport) -> tuple[DecodedBlock, ...]:
    if not report.header_repairs and not report.jitter_samples:
        return report.slot_blocks
    blocks = list(report.slot_blocks)
    for sample in report.jitter_samples:
        if sample.slot_index == len(blocks):
            blocks.append(sample.block)
        else:
            blocks[sample.slot_index] = sample.block
    for repair in report.header_repairs:
        for frame, slot in repair.source_slots:
            if frame == report.frame_number:
                blocks[slot] = repair.block
    return tuple(blocks)


def file_frame_report_to_dict(report: VbsFileFrameReport) -> dict[str, object]:
    payload: dict[str, object] = {
        "frame_number": report.frame_number,
        "chunk_index": report.chunk_index,
        "section": report.section,
        "bbox": _bbox_to_list(report.bbox),
        "row_offset": report.row_offset,
    }
    if report.slot_blocks:
        payload["slot_blocks"] = [block_to_dict(block) for block in report.slot_blocks]
    if report.slot_statuses:
        payload["slot_statuses"] = list(report.slot_statuses)
    if report.header_repairs:
        payload["header_repairs"] = [_file_block_repair_to_dict(repair) for repair in report.header_repairs]
    if report.jitter_samples:
        payload["jitter_samples"] = [
            {
                "slot_index": sample.slot_index,
                "block": block_to_dict(sample.block),
                "bbox": _bbox_to_list(sample.bbox),
                "row_offset": sample.row_offset,
                "anchor_xs": None if sample.anchor_xs is None else list(sample.anchor_xs),
            }
            for sample in report.jitter_samples
        ]
    if report.rs_block_numbers is not None:
        payload["rs_block_numbers"] = list(report.rs_block_numbers)
        payload["rs_new_blocks"] = report.rs_new_blocks
    return payload


def file_frame_report_from_dict(payload: dict[str, object]) -> VbsFileFrameReport:
    rs_numbers = payload.get("rs_block_numbers")
    rs_block_numbers = None
    if rs_numbers is not None:
        top, mid, bottom = (int(item) for item in list(rs_numbers))  # type: ignore[arg-type]
        rs_block_numbers = (top, mid, bottom)
    return VbsFileFrameReport(
        frame_number=int(payload["frame_number"]),
        chunk_index=int(payload["chunk_index"]),
        section=str(payload["section"]),
        bbox=_bbox_from_list(payload["bbox"]),
        row_offset=int(payload["row_offset"]),
        slot_blocks=tuple(block_from_dict(dict(item)) for item in list(payload.get("slot_blocks", ()))),
        slot_statuses=tuple(str(item) for item in list(payload.get("slot_statuses", ()))),
        rs_block_numbers=rs_block_numbers,
        rs_new_blocks=int(payload.get("rs_new_blocks", 0)),
        header_repairs=tuple(_file_block_repair_from_dict(item) for item in payload.get("header_repairs", ())),
        jitter_samples=tuple(
            VbsFileSlotSample(
                slot_index=int(item["slot_index"]),
                block=block_from_dict(item["block"]),
                bbox=_bbox_from_list(item["bbox"]),
                row_offset=int(item["row_offset"]),
                anchor_xs=None if item.get("anchor_xs") is None else _bbox_from_list(item["anchor_xs"]),
            )
            for item in payload.get("jitter_samples", ())
        ),
    )


def file_chunk_report_to_dict(report: VbsFileChunkReport) -> dict[str, object]:
    return {
        "index": report.index,
        "section": report.section,
        "start_frame": report.start_frame,
        "end_frame": report.end_frame,
        "bbox": _bbox_to_list(report.bbox),
        "row_offset": report.row_offset,
        "data_start_frame": report.data_start_frame,
        "present_blocks": report.present_blocks,
        "prefix_blocks": report.prefix_blocks,
        "checksum_blocks": report.checksum_blocks,
        "corrected_errors": report.corrected_errors,
        "payload_bytes": report.payload_bytes,
        "bad_block_numbers": list(report.bad_block_numbers),
        "repairs": [_file_block_repair_to_dict(repair) for repair in report.repairs],
        "bad_slot_reads": report.bad_slot_reads,
        "missing_slot_reads": report.missing_slot_reads,
    }


def file_chunk_report_from_dict(payload: dict[str, object]) -> VbsFileChunkReport:
    data_start_frame = payload.get("data_start_frame")
    corrected_errors = payload.get("corrected_errors")
    bad_slot_reads = payload.get("bad_slot_reads")
    missing_slot_reads = payload.get("missing_slot_reads")
    return VbsFileChunkReport(
        index=int(payload["index"]),
        section=str(payload["section"]),
        start_frame=int(payload["start_frame"]),
        end_frame=int(payload["end_frame"]),
        bbox=_bbox_from_list(payload["bbox"]),
        row_offset=int(payload["row_offset"]),
        data_start_frame=None if data_start_frame is None else int(data_start_frame),
        present_blocks=int(payload.get("present_blocks", 0)),
        prefix_blocks=int(payload.get("prefix_blocks", 0)),
        checksum_blocks=int(payload.get("checksum_blocks", 0)),
        corrected_errors=None if corrected_errors is None else int(corrected_errors),
        payload_bytes=int(payload.get("payload_bytes", 0)),
        bad_block_numbers=tuple(int(value) for value in payload.get("bad_block_numbers", ())),
        repairs=tuple(_file_block_repair_from_dict(item) for item in payload.get("repairs", ())),
        bad_slot_reads=None if bad_slot_reads is None else int(bad_slot_reads),
        missing_slot_reads=None if missing_slot_reads is None else int(missing_slot_reads),
    )


def file_dump_to_dict(dump: VbsFileDump) -> dict[str, object]:
    return {
        "format": VBS_FILE_DUMP_FORMAT,
        "version": dump.version,
        "backup_label": dump.label,
        "source_path": dump.source_path,
        "backup_type_code": dump.backup_type_code,
        "backup_type_name": dump.backup_type_name,
        "first_data_frame": dump.first_data_frame,
        "last_frame": dump.last_frame,
        "invocation": dump.invocation,
        "video_geometry": dump.video_geometry,
        "directory_count": dump.directory_count,
        "file_count": dump.file_count,
        "total_bytes": dump.total_bytes,
        "expected_total_bytes": dump.expected_total_bytes,
        "error_count": dump.error_count,
        "interrupted": dump.interrupted,
        "recovered_directory_count": dump.recovered_directory_count,
        "recovered_file_count": dump.recovered_file_count,
        "quality_score_bp": dump.quality_score_bp,
        "recovery_score_bp": dump.recovery_score_bp,
        "uncorrected_errors": dump.uncorrected_errors,
        "damaged_files": list(dump.damaged_files),
        "tracksync_frames": list(dump.tracksync_frames),
        "chunks": [file_chunk_report_to_dict(chunk) for chunk in dump.chunks],
        "frames": [file_frame_report_to_dict(frame) for frame in dump.frames],
    }


def file_dump_from_dict(payload: dict[str, object]) -> VbsFileDump:
    if payload.get("format") != VBS_FILE_DUMP_FORMAT:
        raise ValueError("not a FileSystem backup .vbss dump")
    first_data_frame = payload.get("first_data_frame")
    last_frame = payload.get("last_frame")
    expected_total_bytes = payload.get("expected_total_bytes")
    type_name = payload.get("backup_type_name")
    return VbsFileDump(
        version=VBS_DUMP_VERSION,
        label=str(payload["backup_label"]),
        source_path=str(payload["source_path"]),
        backup_type_code=int(payload["backup_type_code"]),
        backup_type_name=None if type_name is None else str(type_name),
        first_data_frame=None if first_data_frame is None else int(first_data_frame),
        last_frame=None if last_frame is None else int(last_frame),
        invocation=None if payload.get("invocation") is None else dict(payload["invocation"]),
        video_geometry=dict(payload["video_geometry"]) if payload.get("video_geometry") else None,
        chunks=tuple(file_chunk_report_from_dict(dict(item)) for item in list(payload.get("chunks", ()))),
        frames=tuple(file_frame_report_from_dict(dict(item)) for item in list(payload.get("frames", ()))),
        directory_count=int(payload.get("directory_count", 0)),
        file_count=int(payload.get("file_count", 0)),
        total_bytes=int(payload.get("total_bytes", 0)),
        expected_total_bytes=None if expected_total_bytes is None else int(expected_total_bytes),
        error_count=int(payload.get("error_count", 0)),
        interrupted=bool(payload.get("interrupted", False)),
        recovered_directory_count=int(payload.get("recovered_directory_count", 0)),
        recovered_file_count=int(payload.get("recovered_file_count", 0)),
        quality_score_bp=None if payload.get("quality_score_bp") is None else int(payload["quality_score_bp"]),
        recovery_score_bp=None if payload.get("recovery_score_bp") is None else int(payload["recovery_score_bp"]),
        uncorrected_errors=None if payload.get("uncorrected_errors") is None else int(payload["uncorrected_errors"]),
        damaged_files=tuple(str(path) for path in payload.get("damaged_files", ())),
        tracksync_frames=tuple(int(frame) for frame in payload.get("tracksync_frames", ())),
    )


def write_vbs_file_dump(path: Path, dump: VbsFileDump) -> None:
    raw = json.dumps(file_dump_to_dict(dump), separators=(",", ":")).encode()
    path.write_bytes(compress_bytes(raw))


def read_vbs_dump_payload(path: Path) -> dict[str, object]:
    payload = json.loads(decode_text_bytes(path.read_bytes()))
    if not isinstance(payload, dict):
        raise ValueError("unsupported .vbss dump format")
    return payload


def load_vbs_file_dump(path: Path) -> VbsFileDump:
    return file_dump_from_dict(read_vbs_dump_payload(path))


_FORMAT_PREFIX_BYTES = 128
_FORMAT_PREFIX_RE = re.compile(r'^\{"format":"([^"]+)"')


def vbs_dump_format(path: Path) -> str | None:
    """Dump ``format`` key read from the first decompressed bytes only (writers emit it as the first key)."""
    try:
        prefix = decompressed_prefix(path.read_bytes(), _FORMAT_PREFIX_BYTES)
    except (OSError, ValueError, EOFError):
        return None
    match = _FORMAT_PREFIX_RE.match(prefix.decode("utf-8", errors="ignore"))
    return None if match is None else match.group(1)


def is_vbs_file_dump(path: Path) -> bool:
    return vbs_dump_format(path) == VBS_FILE_DUMP_FORMAT


def load_any_vbs_dump(path: Path) -> VbsDiskDump | VbsFileDump:
    """Floppy or file-backup dump, by the dump's ``format`` key (used by the ``--inspect`` viewer)."""
    payload = json.loads(decode_text_bytes(path.read_bytes()))
    if payload.get("format") == VBS_FILE_DUMP_FORMAT:
        return file_dump_from_dict(payload)
    return disk_dump_from_dict(payload)
