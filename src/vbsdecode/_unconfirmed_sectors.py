"""Checksum-valid sectors without independent evidence for their content.

Desperate repair builds blocks from fields, lines, or rows of several reads. Such a block can
pass both its VBS checksum and the sector checksum and still carry wrong data, so a sector that
depends on one is reported as unconfirmed unless TOSEC or the ADF-W track CRC16 confirms it.
The same holds for sectors whose payload the ``known`` repair replaced with a recognized fill
pattern, and for sectors that still have an unresolved checksum-valid alternative.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from ._disk_identification_helpers import (
    _adfw_signature_blobs_for_matches,
    _expected_adfw_track_signatures,
    _track_signature_for_disk_state,
)
from .adfw_identification import AdfwIndex, AdfwMatch
from .block_decode import DecodedBlock
from .constants import SECTORS_PER_TRACK
from .floppy_restore import (
    ADFW_BIT_REPAIR,
    BIT_VOTE_REPAIR,
    _decode_track_slot_reports,
    _slot_overlapping_block_numbers,
)

# Non-observed blocks backed by their own evidence: a majority of independent reads, or the ADF-W CRC16.
_EVIDENCE_REPAIR_ACTIONS = frozenset({BIT_VOTE_REPAIR, ADFW_BIT_REPAIR})


def synthetic_block_numbers(
    selected_blocks: dict[int, DecodedBlock] | None,
    candidate_blocks: dict[int, tuple[DecodedBlock, ...]] | None,
) -> tuple[int, ...]:
    """Selected blocks that equal no observed read of their block number."""
    selected = selected_blocks or {}
    candidates = candidate_blocks or {}
    synthetic: list[int] = []
    for block_number, block in sorted(selected.items()):
        observed = candidates.get(block_number, ())
        if any(read is block for read in observed):
            continue
        if _EVIDENCE_REPAIR_ACTIONS.intersection(getattr(block, "repair_actions", ())):
            continue
        data = getattr(block, "normalized_data", None)
        if any(getattr(read, "normalized_data", None) == data for read in observed):
            continue
        synthetic.append(block_number)
    return tuple(synthetic)


def unconfirmed_track_sector_nrs(track: Any) -> tuple[int, ...]:
    """Checksum-valid sector numbers of a merged track that overlap a synthetic block."""
    synthetic = set(
        synthetic_block_numbers(getattr(track, "selected_blocks", None), getattr(track, "candidate_blocks", None))
    )
    if not synthetic:
        return ()
    sector_nrs: set[int] = set()
    for slot_index, sector in enumerate(_decode_track_slot_reports(track.raw_track)):
        if not sector.checksum_ok or not 0 <= sector.sector_nr < SECTORS_PER_TRACK:
            continue
        if synthetic.intersection(_slot_overlapping_block_numbers(slot_index)):
            sector_nrs.add(sector.sector_nr)
    return tuple(sorted(sector_nrs))


def adfw_confirmed_track_nrs(
    adf_data: bytes | bytearray,
    track_nrs: Iterable[int],
    *,
    best_match: AdfwMatch | None,
    index: AdfwIndex | None,
) -> tuple[int, ...]:
    """Tracks whose final content has the non-zero CRC16 of the best ADF-W entry."""
    if best_match is None or index is None:
        return ()
    signature_blobs = _adfw_signature_blobs_for_matches((best_match,), index=index)
    confirmed: list[int] = []
    for track_nr in sorted(set(track_nrs)):
        expected = _expected_adfw_track_signatures(signature_blobs, track_nr=track_nr) - {0}
        if expected and _track_signature_for_disk_state(adf_data, track_nr=track_nr) in expected:
            confirmed.append(track_nr)
    return tuple(confirmed)


def unconfirmed_sectors(
    merged_tracks: Iterable[Any],
    *,
    bad_sectors: Sequence[tuple[int, int]],
    confirmed_track_nrs: Iterable[int] = (),
    ambiguous_sectors: Iterable[tuple[int, int]] = (),
) -> tuple[tuple[int, int], ...]:
    """(track_nr, sector_nr) pairs without independent evidence that are neither bad nor confirmed.

    A sector qualifies when it depends on a synthetic block, when the ``known`` repair replaced its
    payload, when its number comes from the slot position instead of a corrupted header, or when it is
    listed in ``ambiguous_sectors`` (unresolved checksum-valid alternatives).
    """
    excluded_tracks = set(confirmed_track_nrs)
    bad = set(bad_sectors)
    candidates: set[tuple[int, int]] = set(ambiguous_sectors)
    for track in merged_tracks:
        track_nr = track.group_key
        candidates.update((track_nr, sector_nr) for sector_nr in unconfirmed_track_sector_nrs(track))
        candidates.update((track_nr, sector_nr) for sector_nr in getattr(track, "known_repaired_sector_nrs", ()))
        candidates.update(
            (track_nr, sector.sector_nr)
            for sector in getattr(track, "sectors", ())
            if getattr(sector, "position_inferred", False)
        )
    return tuple(sorted(item for item in candidates if item[0] not in excluded_tracks and item not in bad))
