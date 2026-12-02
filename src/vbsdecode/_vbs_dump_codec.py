from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .block_decode import DecodedBlock, MatchResult
from .compressed_io import compress_bytes, decode_text_bytes
from .floppy_restore import BlockSelectionInfo, BlockSelectionMode

VBS_DUMP_VERSION = 1


@dataclass(frozen=True)
class VbsFrameSlotError:
    category: str
    slot_index: int
    block_number: int | None = None


@dataclass(frozen=True)
class VbsFrameReport:
    frame_number: int
    start_index: int
    block_count: int
    slot_blocks: tuple[DecodedBlock | None, ...] = ()
    empty_slot_indices: tuple[int, ...] = ()
    frame_top: int | None = None
    unknown_slots: int = 0
    missing_slots: int = 0
    bad_checksum_slots: int = 0
    out_of_range_slots: int = 0
    out_of_order_slots: int = 0
    non_data_slots: int = 0
    empty_slots: int = 0
    tracksync_slots: int = 0
    slot_errors: tuple[VbsFrameSlotError, ...] = ()
    decoded_track_nr: int | None = None
    repeat_number: int | None = None
    slot_statuses: tuple[str, ...] = ()
    # Block number per slot for viewers: the decoded number when valid, otherwise the expected one.
    slot_block_numbers: tuple[int | None, ...] = ()


@dataclass(frozen=True)
class VbsTrackDump:
    source_track_index: int
    start_frame: int
    track_nr: int | None
    present_block_count: int
    missing_block_count: int
    selected_bad_checksum: int
    selected_sum_checksum: int
    selected_crc8_checksum: int
    blocks: tuple[DecodedBlock, ...]
    extra_candidate_blocks: tuple[DecodedBlock, ...] = ()
    block_selection: BlockSelectionMode = "vbss"
    block_selection_infos: tuple[BlockSelectionInfo, ...] = ()
    frame_reports: tuple[VbsFrameReport, ...] = ()
    # (block index, frame number, slot index) of each block-number remap appended after the frame blocks.
    remap_sources: tuple[tuple[int, int, int], ...] = ()
    sector_numbers: tuple[int | None, ...] = ()


@dataclass(frozen=True)
class VbsDiskDump:
    label: str
    source_path: str
    first_data_frame: int | None
    detected_vbs_version: str
    invocation: dict[str, object] | None
    tracks: tuple[VbsTrackDump, ...]
    disk_identification: dict[str, object] | None = None
    resolved_label: str | None = None
    video_geometry: dict[str, object] | None = None
    # Phase 2 result of the video decode: {"bad_sectors": [[track, sector], ...], "unconfirmed_sectors": [...]}.
    phase2_result: dict[str, object] | None = None
    report_metadata: dict[str, object] | None = None
    version: int = VBS_DUMP_VERSION
    source_version: int | None = None

    @property
    def backup_label(self) -> str:
        return self.label


def block_to_dict(block: DecodedBlock) -> dict[str, object]:
    hdr = bytes(
        [
            (block.header_sync.value >> 8) & 0xFF,
            block.header_sync.value & 0xFF,
            block.checksum.value & 0xFF,
            block.block_high.value & 0xFF,
            block.block_low.value & 0xFF,
        ]
    ).hex()
    hdr_d = bytes(
        [
            block.header_sync.distance & 0xFF,
            block.checksum.distance & 0xFF,
            block.block_high.distance & 0xFF,
            block.block_low.distance & 0xFF,
        ]
    ).hex()
    result: dict[str, object] = {"hdr": hdr, "hdr_d": hdr_d, "data": block.data.hex()}
    if block.repair_actions:
        result["ra"] = list(block.repair_actions)
    if block.data_distance_sum:
        result["dds"] = block.data_distance_sum
    if block.uncertain_bits:
        result["ub"] = list(block.uncertain_bits)
    return result


def block_from_dict(payload: dict[str, object]) -> DecodedBlock:
    hdr_bytes = bytes.fromhex(str(payload["hdr"]))
    hdr_d_bytes = bytes.fromhex(str(payload["hdr_d"]))
    hs_val = (hdr_bytes[0] << 8) | hdr_bytes[1]
    data_distance_sum = int(payload.get("dds", 0))
    return DecodedBlock(
        header_sync=MatchResult(hs_val, hdr_d_bytes[0]),
        checksum=MatchResult(hdr_bytes[2], hdr_d_bytes[1]),
        block_high=MatchResult(hdr_bytes[3], hdr_d_bytes[2]),
        block_low=MatchResult(hdr_bytes[4], hdr_d_bytes[3]),
        data=bytes.fromhex(str(payload["data"])),
        data_distance_sum=data_distance_sum,
        repair_actions=tuple(str(action) for action in payload.get("ra", ())),
        uncertain_bits=tuple(int(bit) for bit in payload.get("ub", ())),
    )


def block_selection_info_from_dict(payload: dict[str, object]) -> BlockSelectionInfo:
    return BlockSelectionInfo(
        mode=str(payload.get("m", "vbss")),
        eligible=bool(payload.get("e", False)),
        selected=bool(payload.get("s", False)),
        candidate_count=int(payload.get("cc", 0)),
        candidate_rank=int(payload["cr"]) if payload.get("cr") is not None else None,
        selection_reason=str(payload["why"]) if payload.get("why") is not None else None,
        checksum_ok=bool(payload.get("ck", False)),
        checksum_kind=str(payload.get("kind", "none")),
        checksum_distance=int(payload.get("cd", 0)),
        header_distance=int(payload.get("hd", 0)),
        average_data_distance=float(payload.get("ad", 0.0)),
        plausibility_score=float(payload.get("ps", 0.0)),
    )


def block_selection_info_to_dict(info: BlockSelectionInfo) -> dict[str, object]:
    return {
        "m": info.mode,
        "e": info.eligible,
        "s": info.selected,
        "cc": info.candidate_count,
        "cr": info.candidate_rank,
        "why": info.selection_reason,
        "ck": info.checksum_ok,
        "kind": info.checksum_kind,
        "cd": info.checksum_distance,
        "hd": info.header_distance,
        "ad": info.average_data_distance,
        "ps": info.plausibility_score,
    }


def track_dump_to_dict(track: VbsTrackDump) -> dict[str, object]:
    block_cache: dict[DecodedBlock, int] = {}
    block_table: list[dict[str, object]] = []

    def serialize_block(block: DecodedBlock) -> int:
        pool_index = block_cache.get(block)
        if pool_index is None:
            pool_index = len(block_table)
            block_table.append(block_to_dict(block))
            block_cache[block] = pool_index
        return pool_index

    result: dict[str, object] = {
        "source_track_index": track.source_track_index,
        "start_frame": track.start_frame,
        "track_nr": track.track_nr,
        "present_block_count": track.present_block_count,
        "missing_block_count": track.missing_block_count,
        "selected_bad_checksum": track.selected_bad_checksum,
        "selected_sum_checksum": track.selected_sum_checksum,
        "selected_crc8_checksum": track.selected_crc8_checksum,
        "block_table": block_table,
        "blocks": [serialize_block(block) for block in track.blocks],
        "block_selection": track.block_selection,
        "sector_numbers": list(track.sector_numbers),
    }
    if track.block_selection_infos:
        result["block_selection_infos"] = [block_selection_info_to_dict(info) for info in track.block_selection_infos]
    if track.extra_candidate_blocks:
        result["extra_candidate_blocks"] = [serialize_block(block) for block in track.extra_candidate_blocks]
    if track.remap_sources:
        result["remap_sources"] = [list(source) for source in track.remap_sources]
    if track.frame_reports:
        result["frame_reports"] = [
            {
                "frame_number": report.frame_number,
                "start_index": report.start_index,
                "block_count": report.block_count,
                "decoded_track_nr": report.decoded_track_nr,
                "repeat_number": report.repeat_number,
                "slot_statuses": list(report.slot_statuses),
                **(
                    {"slot_block_numbers": list(report.slot_block_numbers)}
                    if any(number is not None for number in report.slot_block_numbers)
                    else {}
                ),
                **(
                    {
                        "slot_blocks": [
                            serialize_block(block) if block is not None else None for block in report.slot_blocks
                        ],
                    }
                    if report.slot_blocks
                    else {}
                ),
                **({"empty_slot_indices": list(report.empty_slot_indices)} if report.empty_slot_indices else {}),
                **({"frame_top": report.frame_top} if report.frame_top is not None else {}),
                **({"unknown_slots": report.unknown_slots} if report.unknown_slots else {}),
                **({"missing_slots": report.missing_slots} if report.missing_slots else {}),
                **({"bad_checksum_slots": report.bad_checksum_slots} if report.bad_checksum_slots else {}),
                **({"out_of_range_slots": report.out_of_range_slots} if report.out_of_range_slots else {}),
                **({"out_of_order_slots": report.out_of_order_slots} if report.out_of_order_slots else {}),
                **({"non_data_slots": report.non_data_slots} if report.non_data_slots else {}),
                **({"empty_slots": report.empty_slots} if report.empty_slots else {}),
                **({"tracksync_slots": report.tracksync_slots} if report.tracksync_slots else {}),
                **(
                    {
                        "slot_errors": [
                            {
                                "category": error.category,
                                "slot_index": error.slot_index,
                                **({"block_number": error.block_number} if error.block_number is not None else {}),
                            }
                            for error in report.slot_errors
                        ],
                    }
                    if report.slot_errors
                    else {}
                ),
            }
            for report in track.frame_reports
        ]
    return result


def track_dump_from_dict(payload: dict[str, object]) -> VbsTrackDump:
    block_table_payload = payload.get("block_table")
    block_table = (
        tuple(block_from_dict(dict(block_payload)) for block_payload in block_table_payload)
        if block_table_payload is not None
        else None
    )

    def deserialize_block(block_payload: object) -> DecodedBlock:
        if isinstance(block_payload, int):
            if block_table is None:
                raise ValueError("block_table is required when block references are used")
            return block_table[block_payload]
        return block_from_dict(dict(block_payload))

    frame_reports = tuple(
        VbsFrameReport(
            frame_number=int(report["frame_number"]),
            start_index=int(report["start_index"]),
            block_count=int(report["block_count"]),
            decoded_track_nr=int(report["decoded_track_nr"]) if report.get("decoded_track_nr") is not None else None,
            repeat_number=int(report["repeat_number"]) if report.get("repeat_number") is not None else None,
            slot_statuses=tuple(str(status) for status in report.get("slot_statuses", ())),
            slot_block_numbers=tuple(
                None if number is None else int(number) for number in report.get("slot_block_numbers", ())
            ),
            slot_blocks=tuple(
                None if block_payload is None else deserialize_block(block_payload)
                for block_payload in report.get("slot_blocks", ())
            ),
            empty_slot_indices=tuple(int(index) for index in report.get("empty_slot_indices", ())),
            frame_top=int(report["frame_top"]) if report.get("frame_top") is not None else None,
            unknown_slots=int(report.get("unknown_slots", 0)),
            missing_slots=int(report.get("missing_slots", 0)),
            bad_checksum_slots=int(report.get("bad_checksum_slots", 0)),
            out_of_range_slots=int(report.get("out_of_range_slots", 0)),
            out_of_order_slots=int(report.get("out_of_order_slots", 0)),
            non_data_slots=int(report.get("non_data_slots", 0)),
            empty_slots=int(report.get("empty_slots", 0)),
            tracksync_slots=int(report.get("tracksync_slots", 0)),
            slot_errors=tuple(
                VbsFrameSlotError(
                    category=str(error["category"]),
                    slot_index=int(error["slot_index"]),
                    block_number=(int(error["block_number"]) if error.get("block_number") is not None else None),
                )
                for error in report.get("slot_errors", ())
            ),
        )
        for report in payload.get("frame_reports", [])
    )
    return VbsTrackDump(
        source_track_index=int(payload["source_track_index"]),
        start_frame=int(payload["start_frame"]),
        track_nr=None if payload.get("track_nr") is None else int(payload["track_nr"]),
        present_block_count=int(payload["present_block_count"]),
        missing_block_count=int(payload["missing_block_count"]),
        selected_bad_checksum=int(payload["selected_bad_checksum"]),
        selected_sum_checksum=int(payload["selected_sum_checksum"]),
        selected_crc8_checksum=int(payload["selected_crc8_checksum"]),
        blocks=tuple(deserialize_block(block_payload) for block_payload in list(payload["blocks"])),
        extra_candidate_blocks=tuple(
            deserialize_block(block_payload) for block_payload in payload.get("extra_candidate_blocks", ())
        ),
        block_selection=str(payload.get("block_selection", "vbss")),
        block_selection_infos=tuple(
            block_selection_info_from_dict(dict(info_payload))
            for info_payload in payload.get("block_selection_infos", ())
        ),
        frame_reports=frame_reports,
        sector_numbers=tuple(None if number is None else int(number) for number in payload.get("sector_numbers", ())),
        remap_sources=tuple(
            (int(index), int(frame_number), int(slot_index))
            for index, frame_number, slot_index in payload.get("remap_sources", ())
        ),
    )


def disk_dump_to_dict(dump: VbsDiskDump) -> dict[str, object]:
    result: dict[str, object] = {
        "format": "vbsdecode-disk-dump",
        "version": dump.version,
        "backup_label": dump.backup_label,
        "resolved_label": dump.resolved_label,
        "source_path": dump.source_path,
        "first_data_frame": dump.first_data_frame,
        "detected_vbs_version": dump.detected_vbs_version,
        "invocation": dump.invocation,
        "disk_identification": dump.disk_identification,
    }
    if dump.video_geometry is not None:
        result["video_geometry"] = dump.video_geometry
    if dump.phase2_result is not None:
        result["phase2_result"] = dump.phase2_result
    if dump.report_metadata is not None:
        result["report_metadata"] = dump.report_metadata
    result["tracks"] = [track_dump_to_dict(track) for track in dump.tracks]
    return result


def disk_dump_from_dict(payload: dict[str, object]) -> VbsDiskDump:
    if payload.get("format") == "vbsdecode-file-dump":
        raise ValueError("this .vbss is a FileSystem backup dump; it can only be opened with --inspect")
    if payload.get("format") != "vbsdecode-disk-dump":
        raise ValueError("unsupported .vbss dump format")
    version = int(payload.get("version", 0))
    backup_label = payload.get("backup_label")
    if backup_label is None:
        backup_label = payload["label"]
    return VbsDiskDump(
        version=VBS_DUMP_VERSION,
        label=str(backup_label),
        source_path=str(payload["source_path"]),
        first_data_frame=None if payload.get("first_data_frame") is None else int(payload["first_data_frame"]),
        detected_vbs_version=str(payload.get("detected_vbs_version", "unknown")),
        invocation=None if payload.get("invocation") is None else dict(payload["invocation"]),
        disk_identification=None
        if payload.get("disk_identification") is None
        else dict(payload["disk_identification"]),
        resolved_label=None if payload.get("resolved_label") is None else str(payload["resolved_label"]),
        tracks=tuple(track_dump_from_dict(dict(track_payload)) for track_payload in list(payload["tracks"])),
        video_geometry=dict(payload["video_geometry"]) if payload.get("video_geometry") else None,
        phase2_result=dict(payload["phase2_result"]) if payload.get("phase2_result") is not None else None,
        report_metadata=dict(payload["report_metadata"]) if payload.get("report_metadata") is not None else None,
        source_version=None if version == VBS_DUMP_VERSION else version,
    )


def write_vbs_dump(path: Path, dump: VbsDiskDump) -> None:
    raw = json.dumps(disk_dump_to_dict(dump), separators=(",", ":")).encode()
    path.write_bytes(compress_bytes(raw))


def load_vbs_dump(path: Path) -> VbsDiskDump:
    data = path.read_bytes()
    text = decode_text_bytes(data)
    return disk_dump_from_dict(json.loads(text))
