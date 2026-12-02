from __future__ import annotations

from dataclasses import dataclass

from .amigados_verify import SECTOR_SIZE as DOS_SECTOR_SIZE
from .amigados_verify import verify_dos_sector
from .block_decode import DecodedBlock
from .constants import BLOCKS_PER_TRACK, SECTOR_SIZE, SECTORS_PER_TRACK
from .floppy_restore import (
    DecodedSector,
    _assemble_selected_track_blocks,
    _slot_overlapping_block_numbers,
    decode_sector_payload,
    inject_sector_sync_words,
)
from .vbs_dump import VbsDiskDump, VbsTrackDump


@dataclass(frozen=True)
class SectorCandidate:
    index: int
    block: DecodedBlock | None
    frame_number: int | None
    slot_index: int | None
    selected: bool
    # VBS checksum verdict stored in the dump's block selection info (None when the dump has none).
    checksum_ok: bool | None = None


@dataclass(frozen=True)
class SectorBlockRow:
    block_number: int
    candidates: tuple[SectorCandidate, ...]
    candidate_count: int
    payload_variants: int
    all_payload_same: bool
    ok_count: int
    missing: bool


@dataclass(frozen=True)
class SectorDecodeState:
    sector: DecodedSector
    header_checksum_ok: bool
    data_checksum_ok: bool
    dos_checksum_ok: bool | None
    present_blocks: tuple[int, ...]
    missing_blocks: tuple[int, ...]


@dataclass(frozen=True)
class SectorViewerModel:
    absolute_sector: int
    track_nr: int
    sector_nr: int
    sector_slot: int
    track: VbsTrackDump
    rows: tuple[SectorBlockRow, ...]
    selected_indices: dict[int, int]


def build_sector_viewer_model(dump: VbsDiskDump, absolute_sector: int) -> SectorViewerModel:
    # The dump decides which tracks exist (extended images can hold more than the 160 ADF tracks).
    if absolute_sector < 0:
        raise ValueError("sector must not be negative")
    track_nr = absolute_sector // SECTORS_PER_TRACK
    sector_nr = absolute_sector % SECTORS_PER_TRACK
    track = _find_track_dump(dump, track_nr)
    if track is None:
        raise ValueError(f"track {track_nr} not found in dump")
    if sector_nr not in track.sector_numbers:
        raise ValueError(f"sector {absolute_sector} position is unknown in dump")
    sector_slot = track.sector_numbers.index(sector_nr)

    candidates_by_block = _candidate_blocks_by_number(track)
    infos = track.block_selection_infos
    block_numbers = _slot_overlapping_block_numbers(sector_slot)

    rows: list[SectorBlockRow] = []
    selected_indices: dict[int, int] = {}
    for block_number in block_numbers:
        blocks = candidates_by_block.get(block_number, ())
        candidates = tuple(
            SectorCandidate(
                index=index,
                block=block,
                frame_number=frame_number,
                slot_index=slot_index,
                selected=block_index < len(infos) and infos[block_index].selected,
                checksum_ok=infos[block_index].checksum_ok if block_index < len(infos) else None,
            )
            for index, (block, frame_number, slot_index, block_index) in enumerate(blocks)
        )
        selected_index = next((candidate.index for candidate in candidates if candidate.selected), None)
        if selected_index is not None:
            selected_indices[block_number] = selected_index
        payloads = {block.normalized_data for block, *_rest in blocks}
        rows.append(
            SectorBlockRow(
                block_number=block_number,
                candidates=candidates,
                candidate_count=len(blocks),
                payload_variants=len(payloads),
                all_payload_same=len(payloads) <= 1,
                ok_count=sum(1 for candidate in candidates if candidate.checksum_ok),
                missing=not blocks,
            )
        )

    return SectorViewerModel(
        absolute_sector=absolute_sector,
        track_nr=track_nr,
        sector_nr=sector_nr,
        sector_slot=sector_slot,
        track=track,
        rows=tuple(rows),
        selected_indices=selected_indices,
    )


def decode_sector_selection(model: SectorViewerModel, selected_indices: dict[int, int]) -> SectorDecodeState:
    selected_blocks = _selected_blocks_by_number(model.track)
    for row in model.rows:
        selected_index = selected_indices.get(row.block_number)
        if selected_index is None or not 0 <= selected_index < len(row.candidates):
            continue  # keep the block the decoder selected, even when it is not a listed slot read
        block = row.candidates[selected_index].block
        if block is None:
            selected_blocks.pop(row.block_number, None)
        else:
            selected_blocks[row.block_number] = block

    assembled = _assemble_selected_track_blocks(selected_blocks)
    raw_sector = _raw_sector_from_track(assembled.raw_track, model.sector_slot)
    sector = decode_sector_payload(raw_sector)
    dos_verification = verify_dos_sector(model.absolute_sector, sector.payload) if sector.checksum_ok else None
    return SectorDecodeState(
        sector=sector,
        header_checksum_ok=_mfm_header_checksum_ok(raw_sector),
        data_checksum_ok=sector.checksum_ok,
        dos_checksum_ok=(
            None if dos_verification is None or not dos_verification.checked else dos_verification.checksum_ok
        ),
        present_blocks=assembled.present_blocks,
        missing_blocks=assembled.missing_blocks,
    )


def sector_disk_offset(absolute_sector: int) -> int:
    return absolute_sector * DOS_SECTOR_SIZE


def format_hex_dump(data: bytes, *, width: int = 16, base_offset: int = 0) -> str:
    lines: list[str] = []
    for offset in range(0, len(data), width):
        chunk = data[offset : offset + width]
        hex_part = " ".join(f"{value:02X}" for value in chunk)
        ascii_part = "".join(chr(value) if 32 <= value < 127 else "." for value in chunk)
        lines.append(f"{base_offset + offset:06X}: {hex_part:<{width * 3 - 1}}  {ascii_part}")
    return "\n".join(lines)


def _find_track_dump(dump: VbsDiskDump, track_nr: int) -> VbsTrackDump | None:
    for track in dump.tracks:
        if track.track_nr == track_nr:
            return track
    return None


def _candidate_blocks_by_number(
    track: VbsTrackDump,
) -> dict[int, tuple[tuple[DecodedBlock, int, int, int], ...]]:
    """Slot reads per block number as (block, frame number, slot index, index into track.blocks)."""
    candidates: dict[int, list[tuple[DecodedBlock, int, int, int]]] = {}
    for frame_report in track.frame_reports:
        for slot_offset in range(frame_report.block_count):
            block_index = frame_report.start_index + slot_offset
            if block_index >= len(track.blocks):
                continue
            block = track.blocks[block_index]
            block_number = block.normalized_block_number
            if not _is_track_block_candidate(block, block_number):
                continue
            candidates.setdefault(block_number, []).append((block, frame_report.frame_number, slot_offset, block_index))
    return {block_number: tuple(entries) for block_number, entries in candidates.items()}


def _selected_blocks_by_number(track: VbsTrackDump) -> dict[int, DecodedBlock]:
    selected: dict[int, DecodedBlock] = {}
    for block, info in zip(track.blocks, track.block_selection_infos, strict=False):
        if not info.selected:
            continue
        block_number = block.normalized_block_number
        if _is_track_block_candidate(block, block_number):
            selected[block_number] = block
    return selected


def _is_track_block_candidate(block: DecodedBlock, block_number: int | None = None) -> bool:
    resolved_block_number = block.normalized_block_number if block_number is None else block_number
    return 0 <= resolved_block_number < BLOCKS_PER_TRACK and block.normalized_header_is_expected


def _raw_sector_from_track(raw_track: bytes, sector_nr: int) -> bytes:
    track_with_sync = inject_sector_sync_words(raw_track)
    start = sector_nr * SECTOR_SIZE
    return track_with_sync[start : start + SECTOR_SIZE]


def _decode_odd_even_long(odd_bytes: bytes, even_bytes: bytes) -> int:
    odd = int.from_bytes(odd_bytes, "big")
    even = int.from_bytes(even_bytes, "big")
    return ((odd & 0x55555555) << 1) | (even & 0x55555555)


def _mfm_header_checksum_ok(raw_sector: bytes) -> bool:
    stored = _decode_odd_even_long(raw_sector[44:48], raw_sector[48:52])
    checksum = 0
    for offset in range(4, 44, 4):
        checksum ^= int.from_bytes(raw_sector[offset : offset + 4], "big")
    return (checksum & 0x55555555) == stored
