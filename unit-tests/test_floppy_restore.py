"""
Unit tests for floppy_restore.py.

Covers:
- build_decodetab: property-based check
- inject_sector_sync_words: sync words at correct offsets
- decode_sector_payload: crafted sector bytes → correct payload + checksum_ok
- decode_sector_payload: mangled checksum → checksum_ok=False
- select_best_track_blocks: picks highest-score block, ignores out-of-range
- assemble_track_from_blocks: missing/present tracking, raw_track size
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from vbsdecode.block_decode import DecodedBlock, MatchResult
from vbsdecode.constants import BLOCKS_PER_TRACK, HEADERSYNC0, SECTOR_SIZE, SECTORS_PER_TRACK
from vbsdecode.floppy_restore import (
    BYTES_PER_BLOCK,
    DecodedSector,
    _bad_slot_count_after_updates,
    _generate_field_splice_candidates,
    _generate_line_diff_candidates,
    _trial_breaks_good_slot,
    assemble_track_from_blocks,
    bad_sector_marker_bytes,
    build_decodetab,
    collect_track_block_candidates,
    decode_sector_payload,
    decode_track_sectors,
    detect_track_nr_from_raw,
    inject_sector_sync_words,
    select_best_track_blocks,
)

SYNC_WORD = b"\x44\x89\x44\x89"
RAW_TRACK_SIZE = BLOCKS_PER_TRACK * BYTES_PER_BLOCK + 4  # 12036


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _to_odd_even_4(val: int) -> tuple[bytes, bytes]:
    odd = ((val >> 1) & 0x55555555).to_bytes(4, "big")
    even = (val & 0x55555555).to_bytes(4, "big")
    return odd, even


def make_sector_bytes(track_nr: int, sector_nr: int, payload: bytes) -> bytes:
    """Build a valid raw Amiga MFM sector (1088 B) from a 512-byte payload."""
    assert len(payload) == 512

    info = (0xFF << 24) | (track_nr << 16) | (sector_nr << 8) | (SECTORS_PER_TRACK - 1 - sector_nr)
    info_odd, info_even = _to_odd_even_4(info)

    # Label: 4 zero longwords
    label_odd = b"\x00" * 16
    label_even = b"\x00" * 16

    # Data odd/even + actual checksum
    data_odd_parts: list[bytes] = []
    data_even_parts: list[bytes] = []
    actual_checksum = 0
    for i in range(128):
        lw = int.from_bytes(payload[i * 4 : (i + 1) * 4], "big")
        o_int = (lw >> 1) & 0x55555555
        e_int = lw & 0x55555555
        data_odd_parts.append(o_int.to_bytes(4, "big"))
        data_even_parts.append(e_int.to_bytes(4, "big"))
        actual_checksum ^= o_int ^ e_int
    actual_checksum &= 0x55555555

    # Encode the stored checksum: decode_odd_even_long(A, B) == actual_checksum
    # → A = (actual_checksum >> 1) & 0x55555555, B = actual_checksum & 0x55555555
    data_ck_odd = ((actual_checksum >> 1) & 0x55555555).to_bytes(4, "big")
    data_ck_even = (actual_checksum & 0x55555555).to_bytes(4, "big")

    sector = (
        SYNC_WORD
        + info_odd
        + info_even
        + label_odd
        + label_even
        + b"\x00" * 8  # header checksum (not verified by decode_sector_payload)
        + data_ck_odd
        + data_ck_even
        + b"".join(data_odd_parts)
        + b"".join(data_even_parts)
    )
    # Pad to SECTOR_SIZE
    sector += b"\x00" * (SECTOR_SIZE - len(sector))
    assert len(sector) == SECTOR_SIZE
    return sector


def _make_decoded_block(
    block_number: int,
    data: bytes | None = None,
    checksum_ok: bool = True,
    header_sync: int = HEADERSYNC0,
    hsync_distance: int = 0,
    ck_distance: int = 0,
) -> DecodedBlock:
    """Build a minimal DecodedBlock for testing selection logic."""
    if data is None:
        data = bytes(64)
    block_high = block_number >> 8
    block_low = block_number & 0xFF
    checksum_val = (block_high + block_low + sum(data)) & 0xFF
    if not checksum_ok:
        checksum_val ^= 0xFF  # intentionally wrong
    return DecodedBlock(
        header_sync=MatchResult(header_sync, hsync_distance),
        checksum=MatchResult(checksum_val, ck_distance),
        block_high=MatchResult(block_high, 0),
        block_low=MatchResult(block_low, 0),
        data=data,
    )


# ---------------------------------------------------------------------------
# build_decodetab
# ---------------------------------------------------------------------------


class TestBuildDecodetab:
    def test_length(self):
        tab = build_decodetab()
        assert len(tab) == 65536

    def test_zero_maps_to_zero(self):
        tab = build_decodetab()
        assert tab[0] == 0

    def test_sample_values(self):
        tab = build_decodetab()
        # Formula: ((i >> 7) & 0xAA) | (i & 0x55)
        for i in [1, 128, 255, 1000, 32768, 65535]:
            expected = ((i >> 7) & 0xAA) | (i & 0x55)
            assert tab[i] == expected


def test_detect_track_nr_from_raw_requires_valid_header_checksum():
    payload = bytes(512)
    raw_track = b"".join(make_sector_bytes(track_nr=7, sector_nr=sector_nr, payload=payload) for sector_nr in range(11))
    raw_track += b"\x00" * 4

    assert detect_track_nr_from_raw(raw_track) is None


# ---------------------------------------------------------------------------
# inject_sector_sync_words
# ---------------------------------------------------------------------------


class TestInjectSectorSyncWords:
    def test_sync_at_every_slot(self):
        raw = b"\xff" * RAW_TRACK_SIZE
        patched = inject_sector_sync_words(raw)
        for slot in range(SECTORS_PER_TRACK):
            offset = slot * SECTOR_SIZE
            assert patched[offset : offset + 4] == SYNC_WORD, f"slot {slot} missing sync"

    def test_non_sync_bytes_outside_slots_pass_through(self):
        raw = b"\xff" * RAW_TRACK_SIZE
        patched = inject_sector_sync_words(raw)
        # Byte at offset 10 (inside slot 0 data area) should still be 0xFF
        assert patched[10] == 0xFF

    def test_too_short_raises(self):
        with pytest.raises(ValueError):
            inject_sector_sync_words(b"\x00" * 10)


# ---------------------------------------------------------------------------
# decode_sector_payload
# ---------------------------------------------------------------------------


class TestDecodeSectorPayload:
    def test_known_payload_round_trips(self):
        payload = bytes(range(256)) * 2  # 512 bytes
        raw = make_sector_bytes(track_nr=0, sector_nr=3, payload=payload)
        result = decode_sector_payload(raw)
        assert result.track_nr == 0
        assert result.sector_nr == 3
        assert result.payload == payload
        assert result.checksum_ok is True

    def test_all_zeros_payload(self):
        payload = bytes(512)
        raw = make_sector_bytes(track_nr=5, sector_nr=0, payload=payload)
        result = decode_sector_payload(raw)
        assert result.payload == payload
        assert result.checksum_ok is True

    def test_all_ones_payload(self):
        payload = b"\xff" * 512
        raw = make_sector_bytes(track_nr=1, sector_nr=10, payload=payload)
        result = decode_sector_payload(raw)
        assert result.payload == payload
        assert result.checksum_ok is True

    def test_mangled_checksum_fails(self):
        payload = bytes(range(256)) * 2
        raw = bytearray(make_sector_bytes(track_nr=0, sector_nr=0, payload=payload))
        # Flip a bit in the stored data checksum area (odd longword at [52])
        raw[52] ^= 0x01
        result = decode_sector_payload(bytes(raw))
        assert result.checksum_ok is False

    def test_too_short_raises(self):
        with pytest.raises(ValueError):
            decode_sector_payload(b"\x00" * 10)


class TestRepairValidation:
    def test_duplicate_logical_sector_counts_as_new_bad_slot(self):
        base_slot_reports = tuple(
            DecodedSector(sector_nr=sector_nr, track_nr=52, payload=b"", checksum_ok=True)
            for sector_nr in range(SECTORS_PER_TRACK)
        )
        updated_slot_reports = {
            5: DecodedSector(sector_nr=5, track_nr=20, payload=b"", checksum_ok=True),
        }

        assert _bad_slot_count_after_updates(base_slot_reports, updated_slot_reports) == 1
        assert _trial_breaks_good_slot(base_slot_reports, updated_slot_reports) is True


# ---------------------------------------------------------------------------
# select_best_track_blocks
# ---------------------------------------------------------------------------


class TestSelectBestTrackBlocks:
    def test_picks_checksum_ok_over_bad(self):
        good = _make_decoded_block(5, checksum_ok=True)
        bad = _make_decoded_block(5, checksum_ok=False)
        result = select_best_track_blocks((bad, good))
        assert len(result) == 1
        assert result[0].normalized_checksum_matches is True

    def test_ignores_out_of_range_block_number(self):
        too_high = _make_decoded_block(BLOCKS_PER_TRACK)  # == 94, out of range
        valid = _make_decoded_block(BLOCKS_PER_TRACK - 1)  # == 93, valid
        result = select_best_track_blocks((too_high, valid))
        assert all(b.normalized_block_number < BLOCKS_PER_TRACK for b in result)

    def test_deduplicates_same_block_number(self):
        a = _make_decoded_block(0, checksum_ok=True, ck_distance=5)
        b = _make_decoded_block(0, checksum_ok=True, ck_distance=0)  # better
        result = select_best_track_blocks((a, b))
        assert len(result) == 1
        assert result[0] is b

    def test_empty_input_returns_empty(self):
        assert select_best_track_blocks(()) == ()

    def test_returns_sorted_by_block_number(self):
        blocks = tuple(_make_decoded_block(i) for i in [3, 1, 0, 2])
        result = select_best_track_blocks(blocks)
        numbers = [b.normalized_block_number for b in result]
        assert numbers == sorted(numbers)

    def test_collect_track_block_candidates_sorts_by_score(self):
        best = _make_decoded_block(7, checksum_ok=True, ck_distance=0)
        worse = _make_decoded_block(7, checksum_ok=True, ck_distance=3)
        candidates = collect_track_block_candidates((worse, best))
        assert tuple(block.checksum.distance for block in candidates[7]) == (0, 3)

    def test_vbs_mode_keeps_first_checksum_valid_candidate(self):
        first = _make_decoded_block(7, checksum_ok=True, ck_distance=5)
        better_late = _make_decoded_block(7, checksum_ok=True, ck_distance=0)

        vbss_result = select_best_track_blocks((first, better_late))
        vbs_result = select_best_track_blocks((first, better_late), block_selection="vbs")

        assert vbss_result == (better_late,)
        assert vbs_result == (first,)

    def test_vbs_mode_drops_block_when_all_candidates_are_bad(self):
        bad_a = _make_decoded_block(7, checksum_ok=False, ck_distance=0)
        bad_b = _make_decoded_block(7, checksum_ok=False, ck_distance=3)

        vbss_result = select_best_track_blocks((bad_a, bad_b))
        vbs_result = select_best_track_blocks((bad_a, bad_b), block_selection="vbs")

        assert vbss_result == (bad_a,)
        assert vbs_result == ()


# ---------------------------------------------------------------------------
# assemble_track_from_blocks
# ---------------------------------------------------------------------------


class TestAssembleTrackFromBlocks:
    def test_raw_track_correct_size(self):
        blocks = tuple(_make_decoded_block(i) for i in range(BLOCKS_PER_TRACK))
        result = assemble_track_from_blocks(blocks)
        assert len(result.raw_track) == RAW_TRACK_SIZE

    def test_present_and_missing_are_complementary(self):
        present_ids = [0, 5, 10, 93]
        blocks = tuple(_make_decoded_block(i) for i in present_ids)
        result = assemble_track_from_blocks(blocks)
        assert set(result.present_blocks) == set(present_ids)
        assert set(result.missing_blocks) == set(range(BLOCKS_PER_TRACK)) - set(present_ids)

    def test_all_blocks_present(self):
        blocks = tuple(_make_decoded_block(i) for i in range(BLOCKS_PER_TRACK))
        result = assemble_track_from_blocks(blocks)
        assert result.missing_blocks == ()
        assert len(result.present_blocks) == BLOCKS_PER_TRACK

    def test_empty_input_all_missing(self):
        result = assemble_track_from_blocks(())
        assert result.present_blocks == ()
        assert len(result.missing_blocks) == BLOCKS_PER_TRACK

    def test_repairs_bad_mfm_slot_with_local_alternative(self, monkeypatch):
        import vbsdecode.floppy_restore as floppy_restore

        track_size = BLOCKS_PER_TRACK * 128 + 4

        regular_blocks = [_make_decoded_block(i, data=bytes([i & 0xFF]) * 64) for i in range(BLOCKS_PER_TRACK)]
        bad_block = _make_decoded_block(47, data=b"\xff" * 64, ck_distance=1)
        good_block = _make_decoded_block(47, data=bytes([0x2A]) * 64, ck_distance=0)
        blocks = tuple(bad_block if block.normalized_block_number == 47 else block for block in regular_blocks) + (
            good_block,
        )

        def fake_assemble_selected(selected_blocks):
            marker_byte = selected_blocks[47].normalized_data[0]
            raw = bytes([marker_byte]) * track_size
            return floppy_restore.AssembledTrack(
                raw_track=raw,
                present_blocks=tuple(sorted(selected_blocks)),
                missing_blocks=(),
            )

        def fake_decode_slot_reports(raw_track):
            # Block 47 occupies bytes [6016:6144].  When the good block is decoded
            # into the trial buffer, those bytes change from all-0xFF.
            block_47_region = raw_track[47 * 128 : (47 + 1) * 128]
            checksum_ok = block_47_region != b"\xff" * 128
            sectors = [
                DecodedSector(sector_nr=index, track_nr=7, payload=b"", checksum_ok=True)
                for index in range(SECTORS_PER_TRACK)
            ]
            sectors[5] = DecodedSector(sector_nr=5, track_nr=7, payload=b"", checksum_ok=checksum_ok)
            return tuple(sectors)

        def fake_partial_decode(raw_track, slot_indices):
            sectors = fake_decode_slot_reports(raw_track)
            return {slot_index: sectors[slot_index] for slot_index in slot_indices}

        monkeypatch.setattr(floppy_restore, "_assemble_selected_track_blocks", fake_assemble_selected)
        monkeypatch.setattr(floppy_restore, "_decode_track_slot_reports", fake_decode_slot_reports)
        monkeypatch.setattr(floppy_restore, "_profiled_decode_track_slot_reports_for_indices", fake_partial_decode)
        monkeypatch.setattr(
            floppy_restore, "_slot_overlapping_block_numbers", lambda slot_index: (47,) if slot_index == 5 else ()
        )

        result = assemble_track_from_blocks(blocks)

        assert result.raw_track[0] == 0x2A  # good_block's marker byte

    def test_repairs_checksum_valid_sparse_zero_sector_with_zero_neighbors(self, monkeypatch):
        import vbsdecode.floppy_restore as floppy_restore

        sparse_payload = bytearray(512)
        sparse_payload[75] = 0x80
        sparse_payload[83] = 0x80
        sparse_payload = bytes(sparse_payload)
        reports = [
            DecodedSector(
                sector_nr=index,
                track_nr=7,
                payload=sparse_payload if index == 5 else bytes(512),
                checksum_ok=True,
                stored_data_checksum=0,
            )
            for index in range(SECTORS_PER_TRACK)
        ]
        current = _make_decoded_block(47, data=b"\x40" * 64)
        zero_alternative = _make_decoded_block(47, data=bytes(64))

        def fake_decode_block_into_track(raw_track, block):
            raw_track[0] = block.normalized_data[0]
            return True

        def fake_partial_decode(raw_track, slot_indices):
            target = reports[5] if raw_track[0] else replace(reports[5], payload=bytes(512))
            return {slot_index: target for slot_index in slot_indices}

        monkeypatch.setattr(floppy_restore, "_profiled_decode_block_into_track", fake_decode_block_into_track)
        monkeypatch.setattr(floppy_restore, "_profiled_decode_track_slot_reports_for_indices", fake_partial_decode)

        repair = floppy_restore._find_sparse_zero_repair_for_slot(
            slot_index=5,
            slot_reports=tuple(reports),
            selected_blocks={47: current},
            candidate_blocks={47: (current, zero_alternative)},
            base_raw_track=bytes([0x40]) + bytes(RAW_TRACK_SIZE - 1),
            repair_budget=floppy_restore.RepairBudget(),
        )

        assert repair is not None
        assert repair.replacements[47] is zero_alternative
        assert repair.changed_blocks == ((47, 1),)

    def test_keeps_checksum_valid_sparse_sector_without_zero_neighbors(self, monkeypatch):
        import vbsdecode.floppy_restore as floppy_restore

        sparse_payload = bytearray(512)
        sparse_payload[75] = 0x80
        sparse_payload[83] = 0x80
        reports = [
            DecodedSector(
                sector_nr=index,
                track_nr=7,
                payload=bytes([1]) * 512 if index == 4 else bytes(sparse_payload) if index == 5 else bytes(512),
                checksum_ok=True,
                stored_data_checksum=0,
            )
            for index in range(SECTORS_PER_TRACK)
        ]
        current = _make_decoded_block(47, data=b"\x40" * 64)
        zero_alternative = _make_decoded_block(47, data=bytes(64))

        monkeypatch.setattr(floppy_restore, "_profiled_decode_block_into_track", lambda raw_track, block: True)

        repair = floppy_restore._find_sparse_zero_repair_for_slot(
            slot_index=5,
            slot_reports=tuple(reports),
            selected_blocks={47: current},
            candidate_blocks={47: (current, zero_alternative)},
            base_raw_track=bytes(RAW_TRACK_SIZE),
            repair_budget=floppy_restore.RepairBudget(),
        )

        assert repair is None

    def test_finds_checksum_valid_alternative_track_variant(self, monkeypatch):
        import vbsdecode.floppy_restore as floppy_restore

        regular_blocks = [_make_decoded_block(i, data=bytes([i & 0xFF]) * 64) for i in range(BLOCKS_PER_TRACK)]
        selected = _make_decoded_block(47, data=b"\x10" * 64, checksum_ok=True, ck_distance=0)
        alternate = _make_decoded_block(47, data=b"\x20" * 64, checksum_ok=True, ck_distance=0)
        blocks = tuple(selected if block.normalized_block_number == 47 else block for block in regular_blocks) + (
            alternate,
            alternate,
        )

        def fake_assemble_selected(selected_blocks):
            raw = bytearray(RAW_TRACK_SIZE)
            raw[47 * BYTES_PER_BLOCK] = selected_blocks[47].normalized_data[0]
            return floppy_restore.AssembledTrack(
                raw_track=bytes(raw),
                present_blocks=tuple(sorted(selected_blocks)),
                missing_blocks=(),
            )

        def fake_decode_slot_reports(raw_track):
            marker = raw_track[47 * BYTES_PER_BLOCK]
            sectors = [
                DecodedSector(sector_nr=index, track_nr=7, payload=bytes([index]) * 512, checksum_ok=True)
                for index in range(SECTORS_PER_TRACK)
            ]
            sectors[5] = DecodedSector(
                sector_nr=5,
                track_nr=7,
                payload=(b"A" if marker == 0x10 else b"B") * 512,
                checksum_ok=True,
            )
            return tuple(sectors)

        def fake_decode_slot_reports_for_indices(raw_track, slot_indices):
            sectors = fake_decode_slot_reports(raw_track)
            return {slot_index: sectors[slot_index] for slot_index in slot_indices}

        def fake_decode_block_into_track(raw_track, block):
            raw_track[47 * BYTES_PER_BLOCK] = block.normalized_data[0]
            return True

        monkeypatch.setattr(floppy_restore, "_assemble_selected_track_blocks", fake_assemble_selected)
        monkeypatch.setattr(floppy_restore, "_decode_track_slot_reports", fake_decode_slot_reports)
        monkeypatch.setattr(
            floppy_restore,
            "_decode_track_slot_reports_for_indices",
            fake_decode_slot_reports_for_indices,
        )
        monkeypatch.setattr(floppy_restore, "_decode_block_into_track", fake_decode_block_into_track)
        monkeypatch.setattr(
            floppy_restore, "_slot_overlapping_block_numbers", lambda slot_index: (47,) if slot_index == 5 else ()
        )

        candidate_blocks = floppy_restore.collect_track_block_candidates(blocks)
        selected_blocks = {block_number: entries[0] for block_number, entries in candidate_blocks.items()}
        assembled = floppy_restore._assemble_selected_track_blocks(selected_blocks)

        variants = floppy_restore.find_checksum_valid_track_variants(
            assembled.raw_track,
            selected_blocks,
            candidate_blocks,
            track_nr=7,
        )

        assert len(variants) == 1
        assert variants[0].changed_blocks == ((47, 1),)
        assert variants[0].changed_slot_indices == (5,)
        assert variants[0].sectors[5].payload == b"B" * 512

    def test_ignores_bad_checksum_block_candidates_when_finding_track_variants(self, monkeypatch):
        import vbsdecode.floppy_restore as floppy_restore

        selected = _make_decoded_block(47, data=b"\x10" * 64, checksum_ok=True, ck_distance=0)
        bad_alternate = _make_decoded_block(47, data=b"\x20" * 64, checksum_ok=False, ck_distance=1)

        def fake_decode_slot_reports(raw_track):
            marker = raw_track[47 * BYTES_PER_BLOCK]
            sectors = [
                DecodedSector(sector_nr=index, track_nr=7, payload=bytes([index]) * 512, checksum_ok=True)
                for index in range(SECTORS_PER_TRACK)
            ]
            sectors[5] = DecodedSector(
                sector_nr=5,
                track_nr=7,
                payload=(b"A" if marker == 0x10 else b"B") * 512,
                checksum_ok=True,
            )
            return tuple(sectors)

        def fake_decode_block_into_track(raw_track, block):
            raw_track[47 * BYTES_PER_BLOCK] = block.normalized_data[0]
            return True

        monkeypatch.setattr(floppy_restore, "_decode_track_slot_reports", fake_decode_slot_reports)
        monkeypatch.setattr(floppy_restore, "_decode_block_into_track", fake_decode_block_into_track)
        monkeypatch.setattr(
            floppy_restore, "_slot_overlapping_block_numbers", lambda slot_index: (47,) if slot_index == 5 else ()
        )

        raw_track = bytearray(RAW_TRACK_SIZE)
        raw_track[47 * BYTES_PER_BLOCK] = selected.normalized_data[0]
        variants = floppy_restore.find_checksum_valid_track_variants(
            bytes(raw_track),
            {47: selected},
            {47: (selected, bad_alternate)},
            track_nr=7,
        )

        assert variants == ()

    def test_ignores_weaker_good_checksum_block_candidates_when_finding_track_variants(self, monkeypatch):
        import vbsdecode.floppy_restore as floppy_restore

        selected = _make_decoded_block(47, data=b"\x10" * 64, checksum_ok=True, ck_distance=0)
        weaker_alternate = _make_decoded_block(47, data=b"\x20" * 64, checksum_ok=True, ck_distance=1)

        def fake_decode_slot_reports(raw_track):
            marker = raw_track[47 * BYTES_PER_BLOCK]
            sectors = [
                DecodedSector(sector_nr=index, track_nr=7, payload=bytes([index]) * 512, checksum_ok=True)
                for index in range(SECTORS_PER_TRACK)
            ]
            sectors[5] = DecodedSector(
                sector_nr=5,
                track_nr=7,
                payload=(b"A" if marker == 0x10 else b"B") * 512,
                checksum_ok=True,
            )
            return tuple(sectors)

        def fake_decode_block_into_track(raw_track, block):
            raw_track[47 * BYTES_PER_BLOCK] = block.normalized_data[0]
            return True

        monkeypatch.setattr(floppy_restore, "_decode_track_slot_reports", fake_decode_slot_reports)
        monkeypatch.setattr(floppy_restore, "_decode_block_into_track", fake_decode_block_into_track)
        monkeypatch.setattr(
            floppy_restore, "_slot_overlapping_block_numbers", lambda slot_index: (47,) if slot_index == 5 else ()
        )

        raw_track = bytearray(RAW_TRACK_SIZE)
        raw_track[47 * BYTES_PER_BLOCK] = selected.normalized_data[0]
        variants = floppy_restore.find_checksum_valid_track_variants(
            bytes(raw_track),
            {47: selected},
            {47: (selected, weaker_alternate)},
            track_nr=7,
        )

        assert variants == ()

    def test_ignores_single_observation_alternatives_when_finding_track_variants(self, monkeypatch):
        import vbsdecode.floppy_restore as floppy_restore

        selected = _make_decoded_block(47, data=b"\x10" * 64, checksum_ok=True, ck_distance=0)
        single_alternate = _make_decoded_block(47, data=b"\x20" * 64, checksum_ok=True, ck_distance=0)

        def fake_decode_slot_reports(raw_track):
            marker = raw_track[47 * BYTES_PER_BLOCK]
            sectors = [
                DecodedSector(sector_nr=index, track_nr=7, payload=bytes([index]) * 512, checksum_ok=True)
                for index in range(SECTORS_PER_TRACK)
            ]
            sectors[5] = DecodedSector(
                sector_nr=5,
                track_nr=7,
                payload=(b"A" if marker == 0x10 else b"B") * 512,
                checksum_ok=True,
            )
            return tuple(sectors)

        def fake_decode_block_into_track(raw_track, block):
            raw_track[47 * BYTES_PER_BLOCK] = block.normalized_data[0]
            return True

        monkeypatch.setattr(floppy_restore, "_decode_track_slot_reports", fake_decode_slot_reports)
        monkeypatch.setattr(floppy_restore, "_decode_block_into_track", fake_decode_block_into_track)
        monkeypatch.setattr(
            floppy_restore, "_slot_overlapping_block_numbers", lambda slot_index: (47,) if slot_index == 5 else ()
        )

        raw_track = bytearray(RAW_TRACK_SIZE)
        raw_track[47 * BYTES_PER_BLOCK] = selected.normalized_data[0]
        variants = floppy_restore.find_checksum_valid_track_variants(
            bytes(raw_track),
            {47: selected},
            {47: (selected, selected, single_alternate)},
            track_nr=7,
        )

        assert variants == ()

    def test_keeps_repair_permutations_even_when_all_candidates_have_bad_vbs_checksum(self):
        import vbsdecode.floppy_restore as floppy_restore

        selected = _make_decoded_block(12, data=b"\x01" * 64, checksum_ok=False, ck_distance=0)
        alternate = _make_decoded_block(12, data=b"\x02" * 64, checksum_ok=False, ck_distance=1)

        entries = floppy_restore._repair_candidates_for_block(
            selected,
            (selected, alternate),
            max_candidates_per_block=floppy_restore.SELECTION_REPAIR_MAX_CANDIDATES_PER_BLOCK,
        )

        assert entries == (selected, alternate)

    @pytest.mark.parametrize("splice_vbs_checksum_ok", (True, False))
    def test_desperate_repair_splices_bad_block_versions_when_normal_repair_fails(
        self, monkeypatch, splice_vbs_checksum_ok
    ):
        import vbsdecode.floppy_restore as floppy_restore

        # Build data with uniform bytes per field column (stride 4 through the 64-byte block).
        # current:  field 0=0x11, field 1=0x22, field 2=0x33, field 3=0x44
        # alternate: field 0=0xAA, field 1=0xBB, field 2=0xCC, field 3=0xDD
        current_data = bytes([0x11, 0x22, 0x33, 0x44] * 16)
        alternate_data = bytes([0xAA, 0xBB, 0xCC, 0xDD] * 16)
        # repaired = fields 0,1 from current + fields 2,3 from alternate — a valid field-splice
        repaired_data = bytes([0x11, 0x22, 0xCC, 0xDD] * 16)

        regular_blocks = [_make_decoded_block(i, data=bytes([i & 0xFF]) * 64) for i in range(BLOCKS_PER_TRACK)]
        # The splice keeps the current block's stored VBS checksum; it proves the splice only when it matches.
        current = replace(
            _make_decoded_block(47, data=repaired_data, checksum_ok=splice_vbs_checksum_ok, ck_distance=0),
            data=current_data,
        )
        alternate = _make_decoded_block(47, data=alternate_data, checksum_ok=False, ck_distance=1)
        blocks = tuple(current if block.normalized_block_number == 47 else block for block in regular_blocks) + (
            alternate,
        )

        def fake_assemble_selected(selected_blocks):
            marker = selected_blocks[47].normalized_data
            return floppy_restore.AssembledTrack(
                raw_track=marker,
                present_blocks=tuple(sorted(selected_blocks)),
                missing_blocks=(),
            )

        def fake_decode_slot_reports(raw_track):
            checksum_ok = raw_track == repaired_data
            sectors = [
                DecodedSector(sector_nr=index, track_nr=7, payload=b"", checksum_ok=True)
                for index in range(SECTORS_PER_TRACK)
            ]
            sectors[5] = DecodedSector(sector_nr=5, track_nr=7, payload=b"", checksum_ok=checksum_ok)
            return tuple(sectors)

        def fake_partial_decode(raw_track, slot_indices):
            sectors = fake_decode_slot_reports(raw_track)
            return {slot_index: sectors[slot_index] for slot_index in slot_indices}

        def fake_decode_block_into_track(raw_track, block):
            raw_track[: len(block.normalized_data)] = block.normalized_data
            return True

        monkeypatch.setattr(floppy_restore, "_assemble_selected_track_blocks", fake_assemble_selected)
        monkeypatch.setattr(floppy_restore, "_decode_track_slot_reports", fake_decode_slot_reports)
        monkeypatch.setattr(floppy_restore, "_profiled_decode_track_slot_reports_for_indices", fake_partial_decode)
        monkeypatch.setattr(floppy_restore, "_decode_block_into_track", fake_decode_block_into_track)
        monkeypatch.setattr(
            floppy_restore, "_slot_overlapping_block_numbers", lambda slot_index: (47,) if slot_index == 5 else ()
        )

        regular_result = assemble_track_from_blocks(blocks)
        disabled_result = assemble_track_from_blocks(blocks, desperate_repair=True, repair_blocks=())
        desperate_result = assemble_track_from_blocks(blocks, desperate_repair=True)
        column_mix_result = assemble_track_from_blocks(
            blocks,
            desperate_repair=True,
            repair_blocks=("column-mix",),
        )

        assert regular_result.raw_track == current_data
        assert disabled_result.raw_track == current_data
        if not splice_vbs_checksum_ok:
            assert desperate_result.raw_track == current_data
            assert column_mix_result.raw_track == current_data
            return
        assert desperate_result.raw_track == repaired_data
        assert column_mix_result.raw_track == repaired_data
        assert desperate_result.repair_report is not None
        assert desperate_result.repair_report.applied_passes[0].slot_index == 5

    @pytest.mark.parametrize("repair_mode", ("column-mix", "line-mix", "sparse-line-mix"))
    @pytest.mark.parametrize(
        ("checksum_states", "repairable_blocks", "expected_block", "expected_attempts"),
        (
            ((True, False), (0, 1), 1, (1,)),
            ((False, True), (0, 1), 0, (0,)),
            ((False, False), (0, 1), 0, (0,)),
            ((True, True), (0, 1), 0, (0,)),
            ((True, False), (0,), 0, (1, 0)),
            ((True, False), (), None, (1, 0)),
        ),
    )
    def test_desperate_repair_prioritizes_bad_vbs_checksums(
        self, monkeypatch, repair_mode, checksum_states, repairable_blocks, expected_block, expected_attempts
    ):
        import vbsdecode.floppy_restore as floppy_restore

        selected = {
            block_number: _make_decoded_block(block_number, checksum_ok=checksum_ok)
            for block_number, checksum_ok in enumerate(checksum_states)
        }
        candidates = {
            block_number: (block, _make_decoded_block(block_number, data=b"\x01" * 64))
            for block_number, block in selected.items()
        }
        attempts = []

        def fake_best_candidate(*, block_number, **kwargs):
            attempts.append(block_number)
            if block_number not in repairable_blocks:
                return None
            return floppy_restore._SelectionRepairCandidate(
                slot_index=0,
                key=(0, 1, 1),
                replacements={block_number: candidates[block_number][1]},
                changed_blocks=((block_number, 1),),
                total_combinations=1,
                tried_combinations=1,
                bad_slots_before=1,
                bad_slots_after=0,
            )

        monkeypatch.setattr(floppy_restore, "_slot_overlapping_block_numbers", lambda slot_index: (0, 1, 2))
        monkeypatch.setattr(floppy_restore, "_generate_field_splice_candidates", lambda sources: sources)
        monkeypatch.setattr(floppy_restore, "_generate_line_diff_candidates", lambda sources: sources)
        monkeypatch.setattr(floppy_restore, "_generate_sparse_line_diff_candidates", lambda sources: sources)
        monkeypatch.setattr(floppy_restore, "_best_desperate_candidate_for_block", fake_best_candidate)

        repair = floppy_restore._find_desperate_repair_for_slot(
            slot_index=0,
            slot_reports=(DecodedSector(sector_nr=0, track_nr=7, payload=b"", checksum_ok=False),),
            selected_blocks=selected,
            candidate_blocks=candidates,
            base_raw_track=b"",
            repair_budget=floppy_restore.RepairBudget(),
            repair_blocks=(repair_mode,),
        )

        assert tuple(attempts) == expected_attempts
        if expected_block is None:
            assert repair is None
        else:
            assert repair is not None
            assert repair.changed_blocks == ((expected_block, 1),)

    def test_desperate_repair_rejects_splice_that_adds_bad_slots(self, monkeypatch):
        import vbsdecode.floppy_restore as floppy_restore

        current_data = bytes([0x11, 0x22, 0x33, 0x44] * 16)
        alternate_data = bytes([0xAA, 0xBB, 0xCC, 0xDD] * 16)

        regular_blocks = [_make_decoded_block(i, data=bytes([i & 0xFF]) * 64) for i in range(BLOCKS_PER_TRACK)]
        current = _make_decoded_block(47, data=current_data, checksum_ok=False, ck_distance=0)
        alternate = _make_decoded_block(47, data=alternate_data, checksum_ok=False, ck_distance=1)
        blocks = tuple(current if block.normalized_block_number == 47 else block for block in regular_blocks) + (
            alternate,
        )

        def fake_assemble_selected(selected_blocks):
            marker = selected_blocks[47].normalized_data
            return floppy_restore.AssembledTrack(
                raw_track=marker,
                present_blocks=tuple(sorted(selected_blocks)),
                missing_blocks=(),
            )

        def fake_decode_slot_reports(raw_track):
            sectors = [
                DecodedSector(sector_nr=index, track_nr=7, payload=b"", checksum_ok=True)
                for index in range(SECTORS_PER_TRACK)
            ]
            if raw_track == alternate_data:
                sectors[5] = DecodedSector(sector_nr=6, track_nr=7, payload=b"", checksum_ok=True)
            else:
                sectors[5] = DecodedSector(sector_nr=5, track_nr=7, payload=b"", checksum_ok=False)
            return tuple(sectors)

        def fake_partial_decode(raw_track, slot_indices):
            sectors = fake_decode_slot_reports(raw_track)
            return {slot_index: sectors[slot_index] for slot_index in slot_indices}

        def fake_decode_block_into_track(raw_track, block):
            raw_track[: len(block.normalized_data)] = block.normalized_data
            return True

        monkeypatch.setattr(floppy_restore, "_assemble_selected_track_blocks", fake_assemble_selected)
        monkeypatch.setattr(floppy_restore, "_decode_track_slot_reports", fake_decode_slot_reports)
        monkeypatch.setattr(floppy_restore, "_profiled_decode_track_slot_reports_for_indices", fake_partial_decode)
        monkeypatch.setattr(floppy_restore, "_decode_block_into_track", fake_decode_block_into_track)
        monkeypatch.setattr(
            floppy_restore, "_slot_overlapping_block_numbers", lambda slot_index: (47,) if slot_index == 5 else ()
        )

        result = assemble_track_from_blocks(blocks, desperate_repair=True)

        assert result.raw_track == current_data
        if result.repair_report is not None:
            assert result.repair_report.applied_passes == ()

    def test_field_splice_candidates_deduplicate_identical_columns(self):
        current_data = bytes([0x10, 0x20, 0x30, 0x40] * 16)
        alternate_a_data = bytes([0xAA, 0x20, 0x30, 0x40] * 16)
        alternate_b_data = bytes([0xAA, 0x20, 0x30, 0x40] * 16)

        current = _make_decoded_block(47, data=current_data, checksum_ok=False, ck_distance=0)
        alternate_a = _make_decoded_block(47, data=alternate_a_data, checksum_ok=False, ck_distance=1)
        alternate_b = _make_decoded_block(47, data=alternate_b_data, checksum_ok=False, ck_distance=2)

        candidates = _generate_field_splice_candidates((current, alternate_a, alternate_b))

        assert len(candidates) == 1
        assert candidates[0].normalized_data == alternate_a_data

    def test_line_diff_candidates_mix_only_differing_rows(self):
        current_rows = [bytes([0x11, 0x22, 0x33, 0x44]) for _ in range(16)]
        alt_a_rows = list(current_rows)
        alt_b_rows = list(current_rows)
        alt_a_rows[3] = bytes([0xAA, 0xBB, 0xCC, 0xDD])
        alt_b_rows[12] = bytes([0x55, 0x66, 0x77, 0x88])

        current = _make_decoded_block(47, data=b"".join(current_rows), checksum_ok=False, ck_distance=0)
        alternate_a = _make_decoded_block(47, data=b"".join(alt_a_rows), checksum_ok=False, ck_distance=1)
        alternate_b = _make_decoded_block(47, data=b"".join(alt_b_rows), checksum_ok=False, ck_distance=2)

        candidates = _generate_line_diff_candidates((current, alternate_a, alternate_b))
        candidate_payloads = {candidate.normalized_data for candidate in candidates}
        expected = bytearray(current.normalized_data)
        expected[12:16] = alt_a_rows[3]
        expected[48:52] = alt_b_rows[12]

        assert bytes(expected) in candidate_payloads

    def test_desperate_repair_uses_line_diff_rows_when_column_splice_fails(self, monkeypatch):
        import vbsdecode.floppy_restore as floppy_restore

        current_rows = [bytes([0x11, 0x22, 0x33, 0x44]) for _ in range(16)]
        alt_a_rows = list(current_rows)
        alt_b_rows = list(current_rows)
        alt_a_rows[3] = bytes([0xAA, 0xBB, 0xCC, 0xDD])
        alt_b_rows[12] = bytes([0x55, 0x66, 0x77, 0x88])

        current_data = b"".join(current_rows)
        alternate_a_data = b"".join(alt_a_rows)
        alternate_b_data = b"".join(alt_b_rows)
        repaired = bytearray(current_data)
        repaired[12:16] = alt_a_rows[3]
        repaired[48:52] = alt_b_rows[12]
        repaired_data = bytes(repaired)

        regular_blocks = [_make_decoded_block(i, data=bytes([i & 0xFF]) * 64) for i in range(BLOCKS_PER_TRACK)]
        current = replace(_make_decoded_block(47, data=repaired_data, ck_distance=0), data=current_data)
        alternate_a = _make_decoded_block(47, data=alternate_a_data, checksum_ok=False, ck_distance=1)
        alternate_b = _make_decoded_block(47, data=alternate_b_data, checksum_ok=False, ck_distance=2)
        blocks = tuple(current if block.normalized_block_number == 47 else block for block in regular_blocks) + (
            alternate_a,
            alternate_b,
        )

        def fake_assemble_selected(selected_blocks):
            marker = selected_blocks[47].normalized_data
            return floppy_restore.AssembledTrack(
                raw_track=marker,
                present_blocks=tuple(sorted(selected_blocks)),
                missing_blocks=(),
            )

        def fake_decode_slot_reports(raw_track):
            checksum_ok = raw_track == repaired_data
            sectors = [
                DecodedSector(sector_nr=index, track_nr=7, payload=b"", checksum_ok=True)
                for index in range(SECTORS_PER_TRACK)
            ]
            sectors[5] = DecodedSector(sector_nr=5, track_nr=7, payload=b"", checksum_ok=checksum_ok)
            return tuple(sectors)

        def fake_partial_decode(raw_track, slot_indices):
            sectors = fake_decode_slot_reports(raw_track)
            return {slot_index: sectors[slot_index] for slot_index in slot_indices}

        def fake_decode_block_into_track(raw_track, block):
            raw_track[: len(block.normalized_data)] = block.normalized_data
            return True

        monkeypatch.setattr(floppy_restore, "_assemble_selected_track_blocks", fake_assemble_selected)
        monkeypatch.setattr(floppy_restore, "_decode_track_slot_reports", fake_decode_slot_reports)
        monkeypatch.setattr(floppy_restore, "_profiled_decode_track_slot_reports_for_indices", fake_partial_decode)
        monkeypatch.setattr(floppy_restore, "_decode_block_into_track", fake_decode_block_into_track)
        monkeypatch.setattr(
            floppy_restore,
            "_slot_overlapping_block_numbers",
            lambda slot_index: (47,) if slot_index == 5 else (),
        )

        regular_result = assemble_track_from_blocks(blocks)
        desperate_result = assemble_track_from_blocks(blocks, desperate_repair=True)

        assert regular_result.raw_track == current_data
        assert desperate_result.raw_track == repaired_data
        assert desperate_result.repair_report is not None
        assert desperate_result.repair_report.applied_passes[0].slot_index == 5

    def test_find_repair_for_bad_slot_uses_partial_slot_decode(self, monkeypatch):
        import vbsdecode.floppy_restore as floppy_restore

        current = _make_decoded_block(47, data=b"\x10" * 64, checksum_ok=True, ck_distance=1)
        alternate = _make_decoded_block(47, data=b"\x20" * 64, checksum_ok=True, ck_distance=0)
        slot_reports = tuple(
            DecodedSector(sector_nr=index, track_nr=7, payload=b"", checksum_ok=index != 5)
            for index in range(SECTORS_PER_TRACK)
        )

        def fail_full_decode(_raw_track):
            raise AssertionError("full track decode should not run for local repair trials")

        def fake_partial_decode(_raw_track, slot_indices):
            assert slot_indices == (5,)
            return {5: DecodedSector(sector_nr=5, track_nr=7, payload=b"", checksum_ok=True)}

        monkeypatch.setattr(floppy_restore, "_profiled_decode_track_slot_reports", fail_full_decode)
        monkeypatch.setattr(floppy_restore, "_profiled_decode_track_slot_reports_for_indices", fake_partial_decode)
        monkeypatch.setattr(floppy_restore, "_profiled_decode_block_into_track", lambda raw_track, block: True)
        monkeypatch.setattr(
            floppy_restore,
            "_slot_overlapping_block_numbers",
            lambda slot_index: (47,) if slot_index == 5 else (),
        )

        repair = floppy_restore._find_repair_for_bad_slot(
            slot_index=5,
            slot_reports=slot_reports,
            selected_blocks={47: current},
            candidate_blocks={47: (current, alternate)},
            base_raw_track=bytes(RAW_TRACK_SIZE),
            repair_budget=floppy_restore.RepairBudget(),
        )

        assert repair is not None
        assert repair.changed_blocks == ((47, 1),)

    def test_find_repair_for_bad_slot_ignores_replacements_with_bad_vbs_checksum(self, monkeypatch):
        import vbsdecode.floppy_restore as floppy_restore

        current = _make_decoded_block(47, data=b"\x10" * 64, checksum_ok=False, ck_distance=1)
        bad_alternate = _make_decoded_block(47, data=b"\x20" * 64, checksum_ok=False, ck_distance=0)
        good_alternate = _make_decoded_block(47, data=b"\x30" * 64, checksum_ok=True, ck_distance=1)
        slot_reports = tuple(
            DecodedSector(sector_nr=index, track_nr=7, payload=b"", checksum_ok=index != 5)
            for index in range(SECTORS_PER_TRACK)
        )

        def fake_partial_decode(raw_track, slot_indices):
            return {5: DecodedSector(sector_nr=5, track_nr=7, payload=b"", checksum_ok=raw_track[0] != 0)}

        def fake_decode_block_into_track(raw_track, block):
            raw_track[0] = block.normalized_data[0]
            return True

        monkeypatch.setattr(floppy_restore, "_profiled_decode_track_slot_reports_for_indices", fake_partial_decode)
        monkeypatch.setattr(floppy_restore, "_profiled_decode_block_into_track", fake_decode_block_into_track)
        monkeypatch.setattr(
            floppy_restore,
            "_slot_overlapping_block_numbers",
            lambda slot_index: (47,) if slot_index == 5 else (),
        )

        def find(candidates):
            return floppy_restore._find_repair_for_bad_slot(
                slot_index=5,
                slot_reports=slot_reports,
                selected_blocks={47: current},
                candidate_blocks={47: candidates},
                base_raw_track=bytes(RAW_TRACK_SIZE),
                repair_budget=floppy_restore.RepairBudget(),
            )

        assert find((current, bad_alternate)) is None
        repair = find((current, bad_alternate, good_alternate))
        assert repair is not None
        assert repair.replacements[47] is good_alternate

    def test_find_repair_for_bad_slot_rejects_trial_that_changes_good_sector_content(self, monkeypatch):
        import vbsdecode.floppy_restore as floppy_restore

        current = _make_decoded_block(47, data=b"\x10" * 64, checksum_ok=False, ck_distance=1)
        alternate = _make_decoded_block(47, data=b"\x20" * 64, checksum_ok=True, ck_distance=0)
        slot_reports = tuple(
            DecodedSector(sector_nr=index, track_nr=7, payload=b"old", checksum_ok=index != 5)
            for index in range(SECTORS_PER_TRACK)
        )

        def fake_partial_decode(_raw_track, slot_indices):
            assert slot_indices == (4, 5)
            return {
                4: DecodedSector(sector_nr=4, track_nr=7, payload=b"new", checksum_ok=True),
                5: DecodedSector(sector_nr=5, track_nr=7, payload=b"old", checksum_ok=True),
            }

        monkeypatch.setattr(floppy_restore, "_profiled_decode_track_slot_reports_for_indices", fake_partial_decode)
        monkeypatch.setattr(floppy_restore, "_profiled_decode_block_into_track", lambda raw_track, block: True)
        monkeypatch.setattr(floppy_restore, "_slot_indices_overlapping_blocks", lambda block_numbers: (4, 5))
        monkeypatch.setattr(
            floppy_restore,
            "_slot_overlapping_block_numbers",
            lambda slot_index: (47,) if slot_index == 5 else (),
        )

        repair = floppy_restore._find_repair_for_bad_slot(
            slot_index=5,
            slot_reports=slot_reports,
            selected_blocks={47: current},
            candidate_blocks={47: (current, alternate)},
            base_raw_track=bytes(RAW_TRACK_SIZE),
            repair_budget=floppy_restore.RepairBudget(),
        )

        assert repair is None

    def test_find_repair_for_bad_slot_accepts_mfm_proven_score_tie_swap(self, monkeypatch):
        import vbsdecode.floppy_restore as floppy_restore

        current = _make_decoded_block(47, data=b"\x10" * 64, checksum_ok=True, ck_distance=0)
        alternate = _make_decoded_block(47, data=b"\x20" * 64, checksum_ok=True, ck_distance=0)
        slot_reports = tuple(
            DecodedSector(sector_nr=index, track_nr=7, payload=b"", checksum_ok=index != 5)
            for index in range(SECTORS_PER_TRACK)
        )

        def fake_partial_decode(_raw_track, slot_indices):
            assert slot_indices == (5,)
            return {5: DecodedSector(sector_nr=5, track_nr=7, payload=b"", checksum_ok=True)}

        monkeypatch.setattr(floppy_restore, "_profiled_decode_track_slot_reports_for_indices", fake_partial_decode)
        monkeypatch.setattr(floppy_restore, "_profiled_decode_block_into_track", lambda raw_track, block: True)
        monkeypatch.setattr(
            floppy_restore,
            "_slot_overlapping_block_numbers",
            lambda slot_index: (47,) if slot_index == 5 else (),
        )

        repair = floppy_restore._find_repair_for_bad_slot(
            slot_index=5,
            slot_reports=slot_reports,
            selected_blocks={47: current},
            candidate_blocks={47: (current, alternate)},
            base_raw_track=bytes(RAW_TRACK_SIZE),
            repair_budget=floppy_restore.RepairBudget(),
        )

        assert repair is not None
        assert repair.changed_blocks == ((47, 1),)

    def test_find_repair_for_bad_slot_tries_low_rank_repairs_even_when_search_space_is_large(self, monkeypatch):
        import vbsdecode.floppy_restore as floppy_restore

        block_numbers = tuple(range(42, 51))
        selected_blocks = {
            block_number: _make_decoded_block(block_number, data=bytes([block_number]) * 64, checksum_ok=True)
            for block_number in block_numbers
        }
        candidate_blocks = {}
        for block_number in block_numbers:
            current = selected_blocks[block_number]
            candidate_blocks[block_number] = (
                current,
                _make_decoded_block(block_number, data=bytes([(block_number + 1) & 0xFF]) * 64, checksum_ok=True),
                _make_decoded_block(block_number, data=bytes([(block_number + 2) & 0xFF]) * 64, checksum_ok=True),
            )

        fix_block_number = 45
        fix_marker = candidate_blocks[fix_block_number][1].normalized_data[0]
        slot_reports = tuple(
            DecodedSector(sector_nr=index, track_nr=7, payload=b"", checksum_ok=index != 5)
            for index in range(SECTORS_PER_TRACK)
        )

        def fake_partial_decode(raw_track, slot_indices):
            assert slot_indices in ((5,), (4, 5))
            return {
                5: DecodedSector(
                    sector_nr=5,
                    track_nr=7,
                    payload=b"",
                    checksum_ok=raw_track[fix_block_number] == fix_marker,
                )
            }

        def fake_decode_block_into_track(raw_track, block):
            raw_track[block.normalized_block_number] = block.normalized_data[0]
            return True

        monkeypatch.setattr(floppy_restore, "_profiled_decode_track_slot_reports_for_indices", fake_partial_decode)
        monkeypatch.setattr(floppy_restore, "_profiled_decode_block_into_track", fake_decode_block_into_track)
        monkeypatch.setattr(
            floppy_restore,
            "_slot_overlapping_block_numbers",
            lambda slot_index: block_numbers if slot_index == 5 else (),
        )

        repair_budget = floppy_restore.RepairBudget()
        repair = floppy_restore._find_repair_for_bad_slot(
            slot_index=5,
            slot_reports=slot_reports,
            selected_blocks=selected_blocks,
            candidate_blocks=candidate_blocks,
            base_raw_track=bytes(RAW_TRACK_SIZE),
            repair_budget=repair_budget,
        )

        assert repair is not None
        assert repair.changed_blocks == ((45, 1),)
        assert repair.total_combinations > repair_budget.max_combinations
        assert repair.tried_combinations <= repair_budget.max_combinations

    def test_repair_does_not_shift_bad_slot_by_breaking_good_slot(self, monkeypatch):
        import vbsdecode.floppy_restore as floppy_restore

        current_47 = _make_decoded_block(47, data=b"\x47" * 64, checksum_ok=True, ck_distance=0)
        current_48 = _make_decoded_block(48, data=b"\x48" * 64, checksum_ok=True, ck_distance=0)
        current_49 = _make_decoded_block(49, data=b"\x49" * 64, checksum_ok=True, ck_distance=0)
        alternate_47 = _make_decoded_block(47, data=b"\xa7" * 64, checksum_ok=True, ck_distance=1)
        alternate_48 = _make_decoded_block(48, data=b"\xb8" * 64, checksum_ok=True, ck_distance=1)
        alternate_49 = _make_decoded_block(49, data=b"\xc9" * 64, checksum_ok=True, ck_distance=1)

        regular_blocks = [_make_decoded_block(i, data=bytes([i & 0xFF]) * 64) for i in range(BLOCKS_PER_TRACK)]
        selected_blocks = {47: current_47, 48: current_48, 49: current_49}
        blocks = tuple(selected_blocks.get(block.normalized_block_number, block) for block in regular_blocks) + (
            alternate_47,
            alternate_48,
            alternate_49,
        )

        def fake_assemble_selected(track_blocks):
            raw_track = bytearray(RAW_TRACK_SIZE)
            for block_number in (47, 48, 49):
                raw_track[block_number * BYTES_PER_BLOCK] = track_blocks[block_number].normalized_data[0]
            return floppy_restore.AssembledTrack(
                raw_track=bytes(raw_track),
                present_blocks=tuple(sorted(track_blocks)),
                missing_blocks=(),
            )

        def fake_decode_slot_reports(raw_track):
            marker_47 = raw_track[47 * BYTES_PER_BLOCK]
            marker_48 = raw_track[48 * BYTES_PER_BLOCK]
            marker_49 = raw_track[49 * BYTES_PER_BLOCK]
            slot_5_ok = marker_47 == 0xA7 and marker_48 == 0xB8
            slot_6_ok = not (marker_48 == 0xB8 and marker_49 == 0x49)
            sectors = [
                DecodedSector(sector_nr=index, track_nr=7, payload=b"", checksum_ok=True)
                for index in range(SECTORS_PER_TRACK)
            ]
            sectors[5] = DecodedSector(sector_nr=5, track_nr=7, payload=b"", checksum_ok=slot_5_ok)
            sectors[6] = DecodedSector(sector_nr=6, track_nr=7, payload=b"", checksum_ok=slot_6_ok)
            return tuple(sectors)

        def fake_partial_decode(raw_track, slot_indices):
            sectors = fake_decode_slot_reports(raw_track)
            return {slot_index: sectors[slot_index] for slot_index in slot_indices}

        def fake_decode_block_into_track(raw_track, block):
            raw_track[block.normalized_block_number * BYTES_PER_BLOCK] = block.normalized_data[0]
            return True

        def fake_slot_overlapping_block_numbers(slot_index):
            if slot_index == 5:
                return (47, 48)
            if slot_index == 6:
                return (48, 49)
            return ()

        def fake_slot_indices_overlapping_blocks(block_numbers):
            slot_indices: set[int] = set()
            if 47 in block_numbers or 48 in block_numbers:
                slot_indices.add(5)
            if 48 in block_numbers or 49 in block_numbers:
                slot_indices.add(6)
            return tuple(sorted(slot_indices))

        monkeypatch.setattr(floppy_restore, "_assemble_selected_track_blocks", fake_assemble_selected)
        monkeypatch.setattr(floppy_restore, "_decode_track_slot_reports", fake_decode_slot_reports)
        monkeypatch.setattr(floppy_restore, "_profiled_decode_track_slot_reports_for_indices", fake_partial_decode)
        monkeypatch.setattr(floppy_restore, "_decode_block_into_track", fake_decode_block_into_track)
        monkeypatch.setattr(floppy_restore, "_slot_overlapping_block_numbers", fake_slot_overlapping_block_numbers)
        monkeypatch.setattr(floppy_restore, "_slot_indices_overlapping_blocks", fake_slot_indices_overlapping_blocks)

        unrepaired = assemble_track_from_blocks(blocks, repair=False)
        repaired = assemble_track_from_blocks(blocks)

        assert unrepaired.raw_track[47 * BYTES_PER_BLOCK] == 0x47
        assert unrepaired.raw_track[48 * BYTES_PER_BLOCK] == 0x48
        assert unrepaired.raw_track[49 * BYTES_PER_BLOCK] == 0x49
        assert repaired.raw_track == unrepaired.raw_track
        assert repaired.repair_report is None

    def test_auto_expands_default_pass_budget_after_progress(self, monkeypatch):
        import vbsdecode.floppy_restore as floppy_restore

        current = _make_decoded_block(0, data=b"\x00" * 64)
        alternates = tuple(_make_decoded_block(0, data=bytes([index]) * 64) for index in range(1, 6))
        selected_blocks = {0: current}
        candidate_blocks = {0: (current,) + alternates}

        def fake_assemble_selected(track_blocks):
            marker = track_blocks[0].normalized_data[0]
            raw_track = bytearray(RAW_TRACK_SIZE)
            raw_track[0] = marker
            return floppy_restore.AssembledTrack(
                raw_track=bytes(raw_track),
                present_blocks=(0,),
                missing_blocks=(),
            )

        def fake_evaluate_track_slot_repairs(repaired):
            marker = repaired[0].normalized_data[0]
            bad_slots = list(range(marker, 5))
            slot_reports = tuple(
                DecodedSector(
                    sector_nr=index,
                    track_nr=7,
                    payload=b"",
                    checksum_ok=index not in bad_slots,
                )
                for index in range(SECTORS_PER_TRACK)
            )
            return floppy_restore._TrackSlotRepairState(
                assembled=fake_assemble_selected(repaired),
                slot_reports=slot_reports,
                bad_slots=bad_slots,
            )

        def fake_find_best_selected_track_repair(**kwargs):
            repaired = kwargs["repaired"]
            marker = repaired[0].normalized_data[0]
            if marker >= 5:
                return None
            bad_slots = kwargs["bad_slots"]
            return floppy_restore._SelectionRepairCandidate(
                slot_index=bad_slots[0],
                key=(len(bad_slots) - 1, 1, 1),
                replacements={0: alternates[marker]},
                changed_blocks=((0, marker + 1),),
                total_combinations=1,
                tried_combinations=1,
                bad_slots_before=len(bad_slots),
                bad_slots_after=len(bad_slots) - 1,
            )

        monkeypatch.setattr(
            floppy_restore,
            "_apply_ghost_sector_repair_pass",
            lambda *args, **kwargs: (kwargs["assembled"], kwargs["slot_reports"], kwargs["bad_slots"]),
        )
        monkeypatch.setattr(floppy_restore, "_evaluate_track_slot_repairs", fake_evaluate_track_slot_repairs)
        monkeypatch.setattr(floppy_restore, "_find_best_selected_track_repair", fake_find_best_selected_track_repair)
        monkeypatch.setattr(floppy_restore, "_assemble_selected_track_blocks", fake_assemble_selected)
        monkeypatch.setattr(
            floppy_restore,
            "_slot_overlapping_block_numbers",
            lambda slot_index: (0,),
        )

        repaired, _, report = floppy_restore._repair_selected_track_blocks(
            selected_blocks,
            candidate_blocks,
            quiet_repair=True,
            repair_budget=floppy_restore.RepairBudget(),
        )

        assert repaired[0].normalized_data[0] == 5
        assert report is not None
        assert len(report.applied_passes) == 5
        assert report.budget.max_passes == floppy_restore.SELECTION_REPAIR_AUTO_EXPANDED_MAX_PASSES

    def test_find_dos_crc_repair_for_slot_uses_partial_slot_decode(self, monkeypatch):
        import vbsdecode.floppy_restore as floppy_restore

        current = _make_decoded_block(47, data=b"\x10" * 64, checksum_ok=True, ck_distance=0)
        alternate = _make_decoded_block(47, data=b"\x20" * 64, checksum_ok=True, ck_distance=1)
        slot_reports = tuple(
            DecodedSector(sector_nr=index, track_nr=7, payload=bytes([index]) * 512, checksum_ok=True)
            for index in range(SECTORS_PER_TRACK)
        )

        def fail_full_decode(_raw_track):
            raise AssertionError("full track decode should not run for DOS-CRC repair trials")

        def fake_partial_decode(_raw_track, slot_indices):
            assert slot_indices == (5,)
            return {
                5: DecodedSector(
                    sector_nr=5,
                    track_nr=7,
                    payload=b"good" * 128,
                    checksum_ok=True,
                )
            }

        def fake_verify(_block_index, payload):
            class Result:
                def __init__(self, checked, checksum_ok):
                    self.checked = checked
                    self.checksum_ok = checksum_ok

            if payload == bytes([5]) * 512:
                return Result(True, False)
            if payload == b"good" * 128:
                return Result(True, True)
            raise AssertionError("unexpected payload for DOS verification")

        monkeypatch.setattr(floppy_restore, "_profiled_decode_track_slot_reports", fail_full_decode)
        monkeypatch.setattr(floppy_restore, "_profiled_decode_track_slot_reports_for_indices", fake_partial_decode)
        monkeypatch.setattr(floppy_restore, "_profiled_decode_block_into_track", lambda raw_track, block: True)
        monkeypatch.setattr(floppy_restore, "verify_dos_sector", fake_verify)
        monkeypatch.setattr(
            floppy_restore,
            "_slot_overlapping_block_numbers",
            lambda slot_index: (47,) if slot_index == 5 else (),
        )

        repair = floppy_restore._find_dos_crc_repair_for_slot(
            slot_index=5,
            selected_blocks={47: current},
            candidate_blocks={47: (current, alternate)},
            base_raw_track=bytes(RAW_TRACK_SIZE),
            base_slot_reports=slot_reports,
            track_nr=7,
            base_dos_bad_slots=frozenset({5}),
            repair_budget=floppy_restore.RepairBudget(),
        )

        assert repair is not None
        assert repair.changed_blocks == ((47, 1),)

    def test_find_dos_crc_repair_for_slot_rejects_logical_sector_regression(self, monkeypatch):
        import vbsdecode.floppy_restore as floppy_restore

        current = _make_decoded_block(47, data=b"\x10" * 64, checksum_ok=True, ck_distance=0)
        alternate = _make_decoded_block(47, data=b"\x20" * 64, checksum_ok=True, ck_distance=1)
        slot_reports = tuple(
            DecodedSector(sector_nr=index, track_nr=7, payload=bytes([index]) * 512, checksum_ok=True)
            for index in range(SECTORS_PER_TRACK)
        )

        def fail_full_decode(_raw_track):
            raise AssertionError("full track decode should not run for DOS-CRC repair trials")

        def fake_partial_decode(_raw_track, slot_indices):
            assert slot_indices == (5,)
            return {
                5: DecodedSector(
                    sector_nr=0,
                    track_nr=6,
                    payload=b"good" * 128,
                    checksum_ok=True,
                )
            }

        def fake_verify(_block_index, payload):
            class Result:
                def __init__(self, checked, checksum_ok):
                    self.checked = checked
                    self.checksum_ok = checksum_ok

            if payload == bytes([5]) * 512:
                return Result(True, False)
            if payload == b"good" * 128:
                return Result(True, True)
            raise AssertionError("unexpected payload for DOS verification")

        monkeypatch.setattr(floppy_restore, "_profiled_decode_track_slot_reports", fail_full_decode)
        monkeypatch.setattr(floppy_restore, "_profiled_decode_track_slot_reports_for_indices", fake_partial_decode)
        monkeypatch.setattr(floppy_restore, "_profiled_decode_block_into_track", lambda raw_track, block: True)
        monkeypatch.setattr(floppy_restore, "verify_dos_sector", fake_verify)
        monkeypatch.setattr(
            floppy_restore,
            "_slot_overlapping_block_numbers",
            lambda slot_index: (47,) if slot_index == 5 else (),
        )

        repair = floppy_restore._find_dos_crc_repair_for_slot(
            slot_index=5,
            selected_blocks={47: current},
            candidate_blocks={47: (current, alternate)},
            base_raw_track=bytes(RAW_TRACK_SIZE),
            base_slot_reports=slot_reports,
            track_nr=7,
            base_dos_bad_slots=frozenset({5}),
            repair_budget=floppy_restore.RepairBudget(),
        )

        assert repair is None

    def test_find_desperate_repair_skips_sparse_row_mix_pairs_over_budget(self, monkeypatch):
        import vbsdecode.floppy_restore as floppy_restore

        current_a = _make_decoded_block(10, data=b"\x10" * 64, checksum_ok=True, ck_distance=0)
        current_b = _make_decoded_block(11, data=b"\x11" * 64, checksum_ok=True, ck_distance=0)
        alternate = _make_decoded_block(10, data=b"\x20" * 64, checksum_ok=True, ck_distance=1)
        sparse_candidates = tuple(
            _make_decoded_block(10, data=bytes([index]) * 64, checksum_ok=True, ck_distance=index)
            for index in range(30)
        )
        slot_reports = tuple(
            DecodedSector(sector_nr=index, track_nr=7, payload=b"", checksum_ok=index != 5)
            for index in range(SECTORS_PER_TRACK)
        )

        monkeypatch.setattr(floppy_restore, "_slot_overlapping_block_numbers", lambda slot_index: (10, 11))
        monkeypatch.setattr(
            floppy_restore,
            "_distinct_repair_candidates_for_block",
            lambda current, _entries, max_candidates_per_block: (current, alternate),
        )
        monkeypatch.setattr(
            floppy_restore,
            "_generate_sparse_row_mix_candidates",
            lambda sources: sparse_candidates,
        )
        monkeypatch.setattr(floppy_restore, "_best_desperate_candidate_for_block", lambda **kwargs: None)

        def fail_partial_decode(_raw_track, _slot_indices):
            raise AssertionError("sparse row pair search should skip over-budget combinations")

        monkeypatch.setattr(floppy_restore, "_profiled_decode_track_slot_reports_for_indices", fail_partial_decode)

        repair = floppy_restore._find_desperate_repair_for_slot(
            slot_index=5,
            slot_reports=slot_reports,
            selected_blocks={10: current_a, 11: current_b},
            candidate_blocks={10: (current_a, alternate), 11: (current_b, alternate)},
            base_raw_track=bytes(RAW_TRACK_SIZE),
            repair_budget=floppy_restore.RepairBudget(max_combinations=512),
        )

        assert repair is None

    def test_partial_slot_decode_cache_reuses_identical_local_variant(self, monkeypatch):
        import vbsdecode.floppy_restore as floppy_restore

        calls = 0

        def fake_decode(_raw_track, slot_indices):
            nonlocal calls
            calls += 1
            assert slot_indices == (5,)
            return {5: DecodedSector(sector_nr=5, track_nr=7, payload=b"", checksum_ok=True)}

        monkeypatch.setattr(floppy_restore, "_decode_track_slot_reports_for_indices", fake_decode)
        monkeypatch.setattr(floppy_restore, "_ACTIVE_PARTIAL_SLOT_DECODE_CACHE", {})

        raw_track = bytes(RAW_TRACK_SIZE)
        first = floppy_restore._profiled_decode_track_slot_reports_for_indices(raw_track, (5,))
        second = floppy_restore._profiled_decode_track_slot_reports_for_indices(raw_track, (5,))

        assert calls == 1
        assert first is second

    def test_skips_candidates_with_duplicate_normalized_data(self):
        import vbsdecode.floppy_restore as floppy_restore

        data_a = b"\x01" * 64
        data_b = b"\x02" * 64

        selected = _make_decoded_block(12, data=data_a, ck_distance=0)
        same_as_selected = _make_decoded_block(12, data=data_a, ck_distance=1)
        different = _make_decoded_block(12, data=data_b, ck_distance=2)

        entries = floppy_restore._repair_candidates_for_block(
            selected,
            (selected, same_as_selected, different),
            max_candidates_per_block=floppy_restore.SELECTION_REPAIR_MAX_CANDIDATES_PER_BLOCK,
        )

        assert len(entries) == 2
        assert entries[0] is selected
        assert entries[1] is different

    def test_returns_empty_when_all_candidates_share_same_data_as_current(self):
        import vbsdecode.floppy_restore as floppy_restore

        data_a = b"\xab" * 64
        selected = _make_decoded_block(5, data=data_a, ck_distance=0)
        clone = _make_decoded_block(5, data=data_a, ck_distance=1)

        entries = floppy_restore._repair_candidates_for_block(
            selected,
            (selected, clone),
            max_candidates_per_block=floppy_restore.SELECTION_REPAIR_MAX_CANDIDATES_PER_BLOCK,
        )

        assert entries == ()

    def test_ghost_sector_repaired_when_alternative_produces_correct_sector_nr(self, monkeypatch):
        """A slot with valid MFM but sector_nr >= SECTORS_PER_TRACK is replaced by an
        alternative block candidate that produces the missing sector_nr."""
        import vbsdecode.floppy_restore as floppy_restore

        GHOST_MARKER = 0xEE  # block data → slot 3 gets sector_nr=64 (out of range)
        GOOD_MARKER = 0xAA  # block data → slot 3 gets sector_nr=3  (correct, was missing)

        regular_blocks = [_make_decoded_block(i, data=bytes([i & 0xFF]) * 64) for i in range(BLOCKS_PER_TRACK)]
        ghost_block = _make_decoded_block(37, data=bytes([GHOST_MARKER]) * 64)
        good_block = _make_decoded_block(37, data=bytes([GOOD_MARKER]) * 64)
        blocks = tuple(ghost_block if b.normalized_block_number == 37 else b for b in regular_blocks) + (
            good_block,
        )  # good_block is the only alternative candidate for block 37

        def fake_assemble_selected(selected_blocks):
            raw = bytearray(RAW_TRACK_SIZE)
            raw[37 * BYTES_PER_BLOCK] = selected_blocks[37].normalized_data[0]
            return floppy_restore.AssembledTrack(
                raw_track=bytes(raw),
                present_blocks=tuple(sorted(selected_blocks)),
                missing_blocks=(),
            )

        def fake_decode_slot_reports(raw_track):
            marker = raw_track[37 * BYTES_PER_BLOCK]
            sectors = []
            for i in range(SECTORS_PER_TRACK):
                if i == 3:
                    if marker == GHOST_MARKER:
                        sectors.append(DecodedSector(sector_nr=64, track_nr=1, payload=b"", checksum_ok=True))
                    else:
                        sectors.append(DecodedSector(sector_nr=3, track_nr=7, payload=b"", checksum_ok=True))
                else:
                    sectors.append(DecodedSector(sector_nr=i, track_nr=7, payload=b"", checksum_ok=True))
            return tuple(sectors)

        def fake_partial_decode(raw_track, slot_indices):
            sectors = fake_decode_slot_reports(raw_track)
            return {slot_index: sectors[slot_index] for slot_index in slot_indices}

        def fake_decode_block_into_track(raw_track, block):
            raw_track[37 * BYTES_PER_BLOCK] = block.normalized_data[0]
            return True

        monkeypatch.setattr(floppy_restore, "_assemble_selected_track_blocks", fake_assemble_selected)
        monkeypatch.setattr(floppy_restore, "_decode_track_slot_reports", fake_decode_slot_reports)
        monkeypatch.setattr(floppy_restore, "_profiled_decode_track_slot_reports_for_indices", fake_partial_decode)
        monkeypatch.setattr(floppy_restore, "_decode_block_into_track", fake_decode_block_into_track)
        monkeypatch.setattr(floppy_restore, "_block_overlapping_slot_indices", lambda block_number: (3,))
        monkeypatch.setattr(
            floppy_restore, "_slot_overlapping_block_numbers", lambda slot_index: (37,) if slot_index == 3 else ()
        )

        result = assemble_track_from_blocks(blocks, repair=True)

        assert result.raw_track[37 * BYTES_PER_BLOCK] == GOOD_MARKER, "ghost block should be replaced by good block"
        assert result.repair_report is not None
        assert len(result.repair_report.applied_passes) >= 1
        first_pass = result.repair_report.applied_passes[0]
        assert first_pass.slot_index == 3
        assert first_pass.kind in (
            floppy_restore.REPAIR_KIND_MISSING_SECTOR,
            floppy_restore.REPAIR_KIND_GHOST,
        )

    def test_ghost_sector_not_repaired_when_repair_blocks_excludes_ghost(self, monkeypatch):
        """With ghost repair opt-in, an empty repair_blocks list skips the ghost pass."""
        import vbsdecode.floppy_restore as floppy_restore

        GHOST_MARKER = 0xEE
        GOOD_MARKER = 0xAA

        regular_blocks = [_make_decoded_block(i, data=bytes([i & 0xFF]) * 64) for i in range(BLOCKS_PER_TRACK)]
        ghost_block = _make_decoded_block(37, data=bytes([GHOST_MARKER]) * 64)
        good_block = _make_decoded_block(37, data=bytes([GOOD_MARKER]) * 64)
        blocks = tuple(ghost_block if b.normalized_block_number == 37 else b for b in regular_blocks) + (good_block,)

        def fake_assemble_selected(selected_blocks):
            raw = bytearray(RAW_TRACK_SIZE)
            raw[37 * BYTES_PER_BLOCK] = selected_blocks[37].normalized_data[0]
            return floppy_restore.AssembledTrack(
                raw_track=bytes(raw),
                present_blocks=tuple(sorted(selected_blocks)),
                missing_blocks=(),
            )

        def fake_decode_slot_reports(raw_track):
            marker = raw_track[37 * BYTES_PER_BLOCK]
            sectors = []
            for i in range(SECTORS_PER_TRACK):
                if i == 3 and marker == GHOST_MARKER:
                    sectors.append(DecodedSector(sector_nr=64, track_nr=1, payload=b"", checksum_ok=True))
                else:
                    sectors.append(DecodedSector(sector_nr=i, track_nr=7, payload=b"", checksum_ok=True))
            return tuple(sectors)

        monkeypatch.setattr(floppy_restore, "_assemble_selected_track_blocks", fake_assemble_selected)
        monkeypatch.setattr(floppy_restore, "_decode_track_slot_reports", fake_decode_slot_reports)

        # Empty repair_blocks (the CLI default) must NOT enable the ghost/missing-sector pass.
        result = assemble_track_from_blocks(blocks, repair=True, repair_blocks=())

        assert result.raw_track[37 * BYTES_PER_BLOCK] == GHOST_MARKER, "ghost pass must be gated behind opt-in"

    def test_ghost_sector_not_repaired_when_repair_is_false(self, monkeypatch):
        """Ghost sector repair must be skipped when repair=False."""
        import vbsdecode.floppy_restore as floppy_restore

        GHOST_MARKER = 0xEE
        GOOD_MARKER = 0xAA

        regular_blocks = [_make_decoded_block(i, data=bytes([i & 0xFF]) * 64) for i in range(BLOCKS_PER_TRACK)]
        ghost_block = _make_decoded_block(37, data=bytes([GHOST_MARKER]) * 64)
        good_block = _make_decoded_block(37, data=bytes([GOOD_MARKER]) * 64)
        blocks = tuple(ghost_block if b.normalized_block_number == 37 else b for b in regular_blocks) + (good_block,)

        def fake_assemble_selected(selected_blocks):
            raw = bytearray(RAW_TRACK_SIZE)
            raw[37 * BYTES_PER_BLOCK] = selected_blocks[37].normalized_data[0]
            return floppy_restore.AssembledTrack(
                raw_track=bytes(raw),
                present_blocks=tuple(sorted(selected_blocks)),
                missing_blocks=(),
            )

        monkeypatch.setattr(floppy_restore, "_assemble_selected_track_blocks", fake_assemble_selected)

        result = assemble_track_from_blocks(blocks, repair=False)

        assert result.raw_track[37 * BYTES_PER_BLOCK] == GHOST_MARKER, "no repair should be attempted"
        assert result.repair_report is None

    def test_extra_candidate_blocks_are_repair_only(self):
        base_block = _make_decoded_block(7, data=b"a" * 64)
        extra_block = _make_decoded_block(7, data=b"b" * 64)

        result = assemble_track_from_blocks(
            (base_block,),
            extra_candidate_blocks=(extra_block,),
            repair=False,
        )

        assert result.selected_blocks == {7: base_block}
        assert result.candidate_blocks == {7: (base_block, extra_block)}


# ---------------------------------------------------------------------------
# decode_track_sectors — full pipeline with crafted raw_track
# ---------------------------------------------------------------------------


class TestDecodeTrackSectors:
    def _build_raw_track(self, payloads: list[bytes], track_nr: int = 7) -> bytes:
        """Assemble a valid raw_track from 11 sector payloads."""
        sectors = [
            make_sector_bytes(track_nr, sector_nr, p)[4:]  # strip injected SYNC (not in raw_track slot)
            for sector_nr, p in enumerate(payloads)
        ]
        raw = b"".join(sectors)
        # Pad to RAW_TRACK_SIZE
        raw += b"\xff" * (RAW_TRACK_SIZE - len(raw))
        return raw

    def test_full_pipeline_correct_track_nr(self):
        payloads = [bytes([(i * 37 + j) & 0xFF for j in range(512)]) for i in range(SECTORS_PER_TRACK)]
        sector_bytes_list = [
            make_sector_bytes(track_nr=3, sector_nr=i, payload=payloads[i]) for i in range(SECTORS_PER_TRACK)
        ]
        # Build raw_track: each sector occupies SECTOR_SIZE bytes starting at i * SECTOR_SIZE.
        # The first 4 bytes of each slot are reserved for inject_sector_sync_words;
        # the remaining 1084 bytes carry info, label, checksum, and data.
        raw = bytearray(b"\xff" * RAW_TRACK_SIZE)
        for i, s in enumerate(sector_bytes_list):
            slot_start = i * SECTOR_SIZE
            raw[slot_start + 4 : slot_start + SECTOR_SIZE] = s[4:]  # skip SYNC of make_sector_bytes
        from vbsdecode.floppy_restore import inject_sector_sync_words

        with_sync = inject_sector_sync_words(bytes(raw))
        sectors = [
            decode_sector_payload(with_sync[i * SECTOR_SIZE : (i + 1) * SECTOR_SIZE]) for i in range(SECTORS_PER_TRACK)
        ]
        track_nrs = {s.track_nr for s in sectors}
        assert 3 in track_nrs

    def test_orders_by_mfm_sector_headers(self):
        payloads = [bytes([sector_nr]) * 512 for sector_nr in range(SECTORS_PER_TRACK)]
        raw = bytearray(b"\xff" * RAW_TRACK_SIZE)

        for slot_index, sector_nr in enumerate(reversed(range(SECTORS_PER_TRACK))):
            sector = make_sector_bytes(track_nr=4, sector_nr=sector_nr, payload=payloads[sector_nr])
            slot_start = slot_index * SECTOR_SIZE
            raw[slot_start + 4 : slot_start + SECTOR_SIZE] = sector[4:]

        sectors = decode_track_sectors(bytes(raw))

        assert [sector.sector_nr for sector in sectors] == list(range(SECTORS_PER_TRACK))
        assert [sector.payload for sector in sectors] == payloads

    def test_prefers_checksum_valid_duplicate_sector(self):
        good_payload = b"G" * 512
        bad_payload = b"B" * 512
        bad_sector = bytearray(make_sector_bytes(track_nr=4, sector_nr=0, payload=bad_payload))
        bad_sector[100] ^= 0x01
        good_sector = make_sector_bytes(track_nr=4, sector_nr=0, payload=good_payload)
        raw = bytearray(b"\xff" * RAW_TRACK_SIZE)
        raw[4:SECTOR_SIZE] = bad_sector[4:]
        raw[SECTOR_SIZE + 4 : 2 * SECTOR_SIZE] = good_sector[4:]

        sectors = decode_track_sectors(bytes(raw))

        assert sectors[0].checksum_ok is True
        assert sectors[0].payload == good_payload

    def test_missing_sector_uses_marker_but_bad_checksum_keeps_decoded_payload(self):
        missing_sector_nr = 4
        bad_checksum_sector_nr = 7
        expected_payloads: dict[int, bytes] = {}
        raw = bytearray(b"\xff" * RAW_TRACK_SIZE)

        for sector_nr in range(SECTORS_PER_TRACK):
            if sector_nr == missing_sector_nr:
                continue
            payload = bytes([sector_nr]) * 512
            expected_payloads[sector_nr] = payload
            sector_bytes = bytearray(make_sector_bytes(track_nr=9, sector_nr=sector_nr, payload=payload))
            if sector_nr == bad_checksum_sector_nr:
                sector_bytes[52] ^= 0x01
            slot_start = sector_nr * SECTOR_SIZE
            raw[slot_start + 4 : slot_start + SECTOR_SIZE] = sector_bytes[4:]

        sectors = decode_track_sectors(bytes(raw))

        assert sectors[missing_sector_nr].sector_nr == missing_sector_nr
        assert sectors[missing_sector_nr].track_nr == 9
        assert sectors[missing_sector_nr].checksum_ok is False
        assert sectors[missing_sector_nr].payload == bad_sector_marker_bytes(512)

        assert sectors[bad_checksum_sector_nr].sector_nr == bad_checksum_sector_nr
        assert sectors[bad_checksum_sector_nr].track_nr == 9
        assert sectors[bad_checksum_sector_nr].checksum_ok is False
        assert sectors[bad_checksum_sector_nr].payload == expected_payloads[bad_checksum_sector_nr]


def _header_checked_raw_sector(
    track_nr: int, sector_nr: int, payload: bytes, *, header_sector_nr=None, bad_header_checksum=False
) -> bytes:
    """Raw MFM sector with valid data and header checksums.

    ``header_sector_nr`` rewrites the header number after summing; ``bad_header_checksum`` breaks the stored sum.
    """

    def odd_even(value: int) -> bytes:
        return ((value >> 1) & 0x55555555).to_bytes(4, "big") + (value & 0x55555555).to_bytes(4, "big")

    odd = bytearray()
    even = bytearray()
    data_checksum = 0
    for offset in range(0, 512, 4):
        value = int.from_bytes(payload[offset : offset + 4], "big")
        odd += ((value >> 1) & 0x55555555).to_bytes(4, "big")
        even += (value & 0x55555555).to_bytes(4, "big")
        data_checksum ^= ((value >> 1) & 0x55555555) ^ (value & 0x55555555)
    info = (0xFF << 24) | (track_nr << 16) | (sector_nr << 8) | (SECTORS_PER_TRACK - sector_nr)
    header = odd_even(info) + bytes(32)
    header_checksum = 0
    for offset in range(0, len(header), 4):
        header_checksum ^= int.from_bytes(header[offset : offset + 4], "big")
    if header_sector_nr is not None:
        header = odd_even((info & ~0xFF00) | (header_sector_nr << 8)) + bytes(32)
    if bad_header_checksum:
        header_checksum ^= 0x1
    sector = b"\x44\x89\x44\x89" + header + odd_even(header_checksum & 0x55555555) + odd_even(data_checksum)
    sector += bytes(odd) + bytes(even)
    return sector + bytes(SECTOR_SIZE - len(sector))


def _header_checked_track(
    track_nr: int, payloads: list[bytes], corrupted: dict[int, int], *, bad_header_slots=()
) -> bytes:
    raw = b"".join(
        _header_checked_raw_sector(
            track_nr,
            slot,
            payloads[slot],
            header_sector_nr=corrupted.get(slot),
            bad_header_checksum=slot in bad_header_slots,
        )
        for slot in range(SECTORS_PER_TRACK)
    )
    return raw + bytes(BLOCKS_PER_TRACK * 128 - len(raw))


def test_decode_track_sectors_takes_the_slot_position_for_a_corrupted_header_number():
    payloads = [bytes([slot + 1]) * 512 for slot in range(SECTORS_PER_TRACK)]
    # Slot 3 claims sector 7 with a failing header checksum but valid data: the data belongs to sector 3.
    raw_track = _header_checked_track(12, payloads, {3: 7})
    sectors = decode_track_sectors(raw_track, position_numbers=True)

    assert sectors[3].payload == payloads[3]
    assert sectors[3].checksum_ok is True
    assert sectors[3].position_inferred is True
    assert sectors[3].track_nr == 12
    assert sectors[7].payload == payloads[7]
    assert sectors[7].position_inferred is False
    # Phase 1 window decoding keeps the header numbers.
    assert not any(sector.position_inferred for sector in decode_track_sectors(raw_track))


def test_decode_track_sectors_keeps_header_numbers_without_position_evidence():
    payloads = [bytes([slot + 1]) * 512 for slot in range(SECTORS_PER_TRACK)]

    # A failing header checksum alone does not move a sector whose number matches its position.
    consistent = decode_track_sectors(
        _header_checked_track(12, payloads, {}, bad_header_slots=(3,)), position_numbers=True
    )
    assert consistent[3].payload == payloads[3]
    assert consistent[3].position_inferred is False

    # Without any header-valid slot there is no position to trust.
    all_corrupted = decode_track_sectors(
        _header_checked_track(12, payloads, {3: 7}, bad_header_slots=range(11)), position_numbers=True
    )
    assert not any(sector.position_inferred for sector in all_corrupted)
    assert all_corrupted[7].payload in (payloads[3], payloads[7])
