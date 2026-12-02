"""Tests for checksum-valid sectors without independent evidence for their content."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import vbsdecode._unconfirmed_sectors as unconfirmed
from vbsdecode._ambiguity_outputs import _problem_sector_suffix_tag, _unconfirmed_sector_suffix_tag
from vbsdecode._backup_index import _format_backup_index_bad_sectors, _read_backup_index_rows
from vbsdecode._disk_identification_helpers import _track_signature_for_disk_state
from vbsdecode.adfw_identification import AdfwMatch
from vbsdecode.block_decode import DecodedBlock, MatchResult
from vbsdecode.constants import HEADERSYNC0, SECTORS_PER_TRACK
from vbsdecode.floppy_restore import ADFW_BIT_REPAIR, BIT_VOTE_REPAIR, DecodedSector

_TRACK_SIZE = SECTORS_PER_TRACK * 512


def _block(block_number: int, fill: int, *, repair_actions: tuple[str, ...] = ()) -> DecodedBlock:
    data = bytes([fill]) * 64
    checksum = (block_number + sum(data)) & 0xFF
    return DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 0),
        checksum=MatchResult(checksum, 0),
        block_high=MatchResult(block_number >> 8, 0),
        block_low=MatchResult(block_number & 0xFF, 0),
        data=data,
        repair_actions=repair_actions,
    )


def test_synthetic_block_numbers_flags_only_blocks_without_observed_read():
    observed = _block(1, 0x10)
    observed_copy = _block(2, 0x20)
    synthetic = _block(3, 0x30)
    voted = _block(4, 0x40, repair_actions=(BIT_VOTE_REPAIR,))
    solved = _block(5, 0x50, repair_actions=(ADFW_BIT_REPAIR,))
    selected = {1: observed, 2: observed_copy, 3: synthetic, 4: voted, 5: solved}
    candidates = {
        1: (observed,),
        2: (_block(2, 0x20),),
        3: (_block(3, 0x31),),
        4: (_block(4, 0x41),),
        5: (),
    }

    assert unconfirmed.synthetic_block_numbers(selected, candidates) == (3,)


def test_unconfirmed_track_sector_nrs_maps_synthetic_blocks_to_valid_sectors(monkeypatch):
    synthetic = _block(10, 0x30)
    track = SimpleNamespace(
        raw_track=b"",
        selected_blocks={10: synthetic, 20: _block(20, 0x40)},
        candidate_blocks={10: (_block(10, 0x31),), 20: ()},
    )
    reports = tuple(
        DecodedSector(
            sector_nr=(slot_index + 3) % SECTORS_PER_TRACK,
            track_nr=7,
            payload=b"",
            checksum_ok=slot_index != 1,
        )
        for slot_index in range(SECTORS_PER_TRACK)
    )
    monkeypatch.setattr(unconfirmed, "_decode_track_slot_reports", lambda raw_track: reports)
    monkeypatch.setattr(
        unconfirmed,
        "_slot_overlapping_block_numbers",
        lambda slot_index: {0: (9, 10), 1: (10, 11), 2: (19, 20)}.get(slot_index, ()),
    )

    # Slot 0 (sector 3) is valid and overlaps the synthetic block; slot 1 is bad; block 20 is synthetic too.
    assert unconfirmed.unconfirmed_track_sector_nrs(track) == (3, 5)


def test_unconfirmed_sectors_skips_bad_and_confirmed_tracks(monkeypatch):
    tracks = [SimpleNamespace(group_key=4), SimpleNamespace(group_key=5), SimpleNamespace(group_key=6)]
    monkeypatch.setattr(unconfirmed, "unconfirmed_track_sector_nrs", lambda track: (1, 2))

    result = unconfirmed.unconfirmed_sectors(tracks, bad_sectors=((4, 2),), confirmed_track_nrs=(6,))

    assert result == ((4, 1), (5, 1), (5, 2))


def test_unconfirmed_sectors_include_known_repairs_and_ambiguous_sectors(monkeypatch):
    tracks = [
        SimpleNamespace(group_key=4, known_repaired_sector_nrs=(7,)),
        SimpleNamespace(group_key=5),
        SimpleNamespace(group_key=6, known_repaired_sector_nrs=(1,)),
    ]
    monkeypatch.setattr(unconfirmed, "unconfirmed_track_sector_nrs", lambda track: ())

    result = unconfirmed.unconfirmed_sectors(
        tracks,
        bad_sectors=((5, 3),),
        confirmed_track_nrs=(6,),
        ambiguous_sectors=((5, 2), (5, 3), (6, 4)),
    )

    # Bad sectors and ADF-W-confirmed tracks never stay unconfirmed, whatever the source.
    assert result == ((4, 7), (5, 2))


def test_unconfirmed_sectors_include_sectors_numbered_from_slot_position(monkeypatch):
    sectors = (
        DecodedSector(sector_nr=0, track_nr=3, payload=b"", checksum_ok=True),
        DecodedSector(sector_nr=1, track_nr=3, payload=b"", checksum_ok=True, position_inferred=True),
    )
    monkeypatch.setattr(unconfirmed, "unconfirmed_track_sector_nrs", lambda track: ())

    result = unconfirmed.unconfirmed_sectors([SimpleNamespace(group_key=3, sectors=sectors)], bad_sectors=())

    assert result == ((3, 1),)


def test_unconfirmed_sector_list_adds_unresolved_alternatives_by_header_sector_number(monkeypatch):
    from vbsdecode import _phase2_output as phase2_output
    from vbsdecode.floppy_restore import ChecksumTrackVariant

    monkeypatch.setattr(unconfirmed, "unconfirmed_track_sector_nrs", lambda track: ())
    sectors = tuple(
        DecodedSector(sector_nr=(slot_index + 3) % SECTORS_PER_TRACK, track_nr=2, payload=b"", checksum_ok=True)
        for slot_index in range(SECTORS_PER_TRACK)
    )
    variant = ChecksumTrackVariant(raw_track=b"", sectors=sectors, changed_blocks=((1, 1),), changed_slot_indices=(2,))
    request = SimpleNamespace(merged_tracks=(SimpleNamespace(group_key=2),), adf_data=bytearray(4 * _TRACK_SIZE))
    common = dict(
        bad_sector_list=(), adfw_best_match=None, adfw_index=None, ambiguity_variants_by_track={2: (variant,)}
    )

    assert phase2_output._unconfirmed_sector_list(request, disk_identification=None, **common) == ((2, 5),)
    tosec = {"selected_source": "tosec"}
    assert phase2_output._unconfirmed_sector_list(request, disk_identification=tosec, **common) == ()


def test_adfw_confirmed_track_nrs_requires_matching_non_zero_crc16():
    adf_data = bytearray(3 * _TRACK_SIZE)
    for track_nr in range(3):
        adf_data[track_nr * _TRACK_SIZE : (track_nr + 1) * _TRACK_SIZE] = bytes([track_nr + 1]) * _TRACK_SIZE
    crc = [_track_signature_for_disk_state(adf_data, track_nr=track_nr) for track_nr in range(3)]
    signatures = np.array([[crc[0], crc[1] ^ 1, 0]], dtype=np.uint16)
    index = SimpleNamespace(disk_signatures_np=signatures)
    match = AdfwMatch(disk_id=0, name="entry", matched_tracks=1, total_tracks=3, similarity_ratio=0.5)

    assert unconfirmed.adfw_confirmed_track_nrs(adf_data, (0, 1, 2), best_match=match, index=index) == (0,)
    assert unconfirmed.adfw_confirmed_track_nrs(adf_data, (0, 1, 2), best_match=None, index=index) == ()


@pytest.mark.parametrize(
    ("bad_sectors", "missing_tracks", "interrupted", "compact_suffix", "expected"),
    (
        ((), (), False, False, ""),
        (((0, 4),), (), False, False, " [b 4]"),
        (((0, 4),), (), False, True, "[b 4]"),
        ((), (0, 1), False, False, " [b 0-21]"),
        ((), (), True, False, " [interrupted]"),
        (((0, 4),), (), True, False, " [interrupted][b 4]"),
        ((), (0, 1), True, True, "[interrupted][b 0-21]"),
        (((0, 4),), (1, 2), True, True, "[interrupted][b 4,11-32]"),
        ((), tuple(range(1, 160)), False, False, " [b 11-1759]"),
        ((), (0, 2), False, False, " [b 0-10,22-32]"),
        (tuple((index // 11, index % 11) for index in range(1749)), (), False, False, " [b 0-1748]"),
        (tuple((index, 0) for index in range(16)), (), False, False, " [b 16 sectors]"),
    ),
)
def test_adf_quality_suffix_excludes_unconfirmed_sectors(
    bad_sectors, missing_tracks, interrupted, compact_suffix, expected
):
    from vbsdecode._phase2_output import _output_quality_suffix_tag

    request = SimpleNamespace(
        interrupted=interrupted,
        finalized=SimpleNamespace(total_bad_sectors=len(bad_sectors), all_bad_sectors=bad_sectors),
        summary_state=SimpleNamespace(total_missing_sectors=len(missing_tracks) * 11, missing_track_nrs=missing_tracks),
    )

    assert _output_quality_suffix_tag(request, compact_suffix=compact_suffix) == expected


def test_unconfirmed_tag_precedes_compact_bad_sector_tag():
    unconfirmed_tag = _unconfirmed_sector_suffix_tag(((1, 0), (1, 1), (1, 2), (3, 5)), compact_suffix=False)
    bad_tag = _problem_sector_suffix_tag(
        all_bad_sectors=((0, 4),), missing_track_nrs=(), interrupted=False, compact_suffix=True
    )

    assert unconfirmed_tag + bad_tag == " [nc 11-13,38][b 4]"
    assert _unconfirmed_sector_suffix_tag(tuple((0, index % 11) for index in range(16)), compact_suffix=True) == (
        "[nc 16 sectors]"
    )
    assert _unconfirmed_sector_suffix_tag((), compact_suffix=False) == ""


def test_adf_ident_drops_unconfirmed_and_preserves_bad_sector_tags():
    from vbsdecode.cli_adf_ident import _existing_bad_sector_tag, _final_output_label

    label = "Civ [ADF-W 85.0%][nc 33][b 99 sectors]"
    assert _existing_bad_sector_tag(label) == "[b 99 sectors]"
    assert _existing_bad_sector_tag("Civ [nc 33]") is None
    assert _existing_bad_sector_tag("Civ [ADF-W 85.0%]") is None
    assert _final_output_label(label, (), preserved_bad_tag=_existing_bad_sector_tag(label)) == (
        "Civ [ADF-W 85.0%][b 99 sectors]"
    )
    assert _final_output_label("Civ [nc 33]", ()) == "Civ"


def test_backup_index_status_cell_reports_unconfirmed_sectors_and_json_keeps_counts(tmp_path: Path):
    assert _format_backup_index_bad_sectors(0) == "✅"
    assert _format_backup_index_bad_sectors(0, 3) == "⚠️ 3"
    assert _format_backup_index_bad_sectors(2, 3) == "❌ 2 ⚠️ 3"
    assert _format_backup_index_bad_sectors(2) == "❌ 2"

    path = tmp_path / "index.json"
    path.write_text(
        json.dumps(
            {
                "backups": [
                    {"backup_number": 1, "bad_sectors": 0, "unconfirmed_sectors": 3},
                    {"backup_number": 2, "bad_sectors": 2, "unconfirmed_sectors": 3},
                ]
            }
        ),
        encoding="utf-8",
    )
    assert [row.bad_sectors for row in _read_backup_index_rows([path])] == [0, 2]
