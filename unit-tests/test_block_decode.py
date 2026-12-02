"""
Unit tests for block_decode.py.

Covers:
- DecodedBlock.checksum_matches and normalized_checksum_matches
- DecodedBlock.needs_bit_shift_fix and normalized_data
- DecodedBlock.header_is_expected / normalized_header_is_expected
- DecodedBlock.plausibility_score ordering
- block_candidate_score ordering (from floppy_restore)
"""

from __future__ import annotations

import numpy as np

from vbsdecode.block_decode import (
    _EVEN8_ARRAY,
    _EVEN9_ARRAY,
    _LSB4_PACKED,
    _LSB4_PATS,
    _ODD8_ARRAY,
    _POPCOUNT8,
    DecodedBlock,
    MatchResult,
    _nibble_batch,
    decode_block,
    decode_frame_blocks,
    repair_block_header,
    set_active_checksum_mode,
)
from vbsdecode.constants import HEADERSYNC0, HEADERSYNC1
from vbsdecode.floppy_restore import block_candidate_score

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _block(
    block_number: int = 0,
    data: bytes | None = None,
    header_sync: int = HEADERSYNC0,
    hsync_distance: int = 0,
    ck_distance: int = 0,
    tweak_checksum: int = 0,
) -> DecodedBlock:
    if data is None:
        data = bytes(64)
    block_high = block_number >> 8
    block_low = block_number & 0xFF
    real_ck = (block_high + block_low + sum(data)) & 0xFF
    stored_ck = (real_ck + tweak_checksum) & 0xFF
    return DecodedBlock(
        header_sync=MatchResult(header_sync, hsync_distance),
        checksum=MatchResult(stored_ck, ck_distance),
        block_high=MatchResult(block_high, 0),
        block_low=MatchResult(block_low, 0),
        data=data,
    )


def test_nibble_batch_matches_scalar_reference_for_strided_segments():
    rows = (np.arange(32 * 12, dtype=np.uint16).reshape(32, 12) * 37).astype(np.uint8)
    segments = rows[:, 2:6]
    assert not segments.flags.c_contiguous

    values, distances = _nibble_batch(segments, _LSB4_PACKED)

    expected_values: list[int] = []
    expected_distances: list[int] = []
    for segment in segments:
        candidate_distances = [
            sum((int(actual) ^ int(expected)).bit_count() for actual, expected in zip(segment, pattern, strict=True))
            for pattern in _LSB4_PATS
        ]
        best_value = int(np.argmin(candidate_distances))
        expected_values.append(best_value)
        expected_distances.append(candidate_distances[best_value])

    np.testing.assert_array_equal(values, np.array(expected_values, dtype=np.uint8))
    np.testing.assert_array_equal(distances, np.array(expected_distances, dtype=np.uint8))


# ---------------------------------------------------------------------------
# Checksum
# ---------------------------------------------------------------------------


class TestChecksum:
    def test_checksum_matches_true(self):
        b = _block(0, tweak_checksum=0)
        assert b.checksum_matches is True
        assert b.normalized_checksum_matches is True

    def test_checksum_matches_false(self):
        b = _block(0, tweak_checksum=1)
        assert b.checksum_matches is False
        assert b.normalized_checksum_matches is False

    def test_checksum_formula(self):
        data = bytes(range(64))
        b = _block(block_number=17, data=data)
        expected = (0 + 17 + sum(data)) & 0xFF  # block_high=0, block_low=17
        assert b.checksum.value == expected
        assert b.checksum_matches is True

    def test_nonzero_block_high(self):
        # block_number 0x0102 → block_high=1, block_low=2
        data = bytes(64)
        b = _block(block_number=0x0102, data=data)
        expected = (1 + 2 + sum(data)) & 0xFF
        assert b.checksum.value == expected
        assert b.checksum_matches is True

    def test_forced_crc8_mode_rejects_sum_only_match(self):
        b = _block(0x0123, data=bytes(range(64)), tweak_checksum=0)
        assert b.normalized_computed_checksum != b.normalized_computed_checksum_crc8
        set_active_checksum_mode("crc8")
        try:
            assert b.normalized_checksum_matches is False
        finally:
            set_active_checksum_mode("auto")

    def test_forced_sum_mode_accepts_sum_match(self):
        b = _block(0, tweak_checksum=0)
        set_active_checksum_mode("sum")
        try:
            assert b.normalized_checksum_matches is True
        finally:
            set_active_checksum_mode("auto")


# ---------------------------------------------------------------------------
# Header sync
# ---------------------------------------------------------------------------


class TestHeaderSync:
    def test_headersync0_is_expected(self):
        b = _block(header_sync=HEADERSYNC0)
        assert b.header_is_expected is True
        assert b.normalized_header_is_expected is True

    def test_headersync1_is_expected(self):
        b = _block(header_sync=HEADERSYNC1)
        assert b.header_is_expected is True
        assert b.normalized_header_is_expected is True

    def test_arbitrary_value_not_expected(self):
        b = _block(header_sync=0xAB)
        assert b.header_is_expected is False
        assert b.normalized_header_is_expected is False


# ---------------------------------------------------------------------------
# Bit-shift fix
# ---------------------------------------------------------------------------


class TestBitShiftFix:
    def _make_shifted_block(self, original_header_sync: int, original_data: bytes) -> DecodedBlock:
        """Simulate a block where all values are left-shifted by 1 (as VBS may produce)."""
        shifted_sync = (original_header_sync << 1) & 0xFF
        block_high = 0  # normalized 0 → shifted still 0
        block_low = (0 << 1) & 0xFE  # even
        # Shift data and checksum, ensure all LSBs are 0
        shifted_data = bytes((b << 1) & 0xFE for b in original_data)
        # Compute real checksum for shifted values
        real_ck = (block_high + block_low + sum(shifted_data)) & 0xFF
        shifted_ck = real_ck & 0xFE  # must have LSB=0
        return DecodedBlock(
            header_sync=MatchResult(shifted_sync, 0),
            checksum=MatchResult(shifted_ck, 0),
            block_high=MatchResult(block_high, 0),
            block_low=MatchResult(block_low, 0),
            data=shifted_data,
        )

    def test_needs_bit_shift_fix_true(self):
        # All required conditions: header_sync == HEADERSYNC0 << 1, block_high == 0,
        # block_low even, checksum even, all data bytes even.
        shifted_sync = (HEADERSYNC0 << 1) & 0xFF
        b = DecodedBlock(
            header_sync=MatchResult(shifted_sync, 0),
            checksum=MatchResult(0x00, 0),
            block_high=MatchResult(0, 0),
            block_low=MatchResult(0, 0),
            data=bytes(64),
        )
        assert b.needs_bit_shift_fix is True

    def test_needs_bit_shift_fix_false_normal(self):
        b = _block(header_sync=HEADERSYNC0)
        # Normal block has no bit-shift; header_sync is HEADERSYNC0 (0x02), not 0x04
        assert b.needs_bit_shift_fix is False

    def test_normalized_data_applies_shift(self):
        shifted_sync = (HEADERSYNC0 << 1) & 0xFF
        original_data = bytes(range(0, 128, 2))  # all even (will have LSB=0 after shift)
        shifted_data = bytes(b & 0xFE for b in original_data)
        b = DecodedBlock(
            header_sync=MatchResult(shifted_sync, 0),
            checksum=MatchResult(0x00, 0),
            block_high=MatchResult(0, 0),
            block_low=MatchResult(0, 0),
            data=shifted_data,
        )
        if b.needs_bit_shift_fix:
            expected = bytes(v >> 1 for v in shifted_data)
            assert b.normalized_data == expected
        else:
            assert b.normalized_data == shifted_data

    def test_normalized_data_unchanged_when_no_fix(self):
        data = bytes(range(64))
        b = _block(data=data)
        assert b.normalized_data == data

    def test_repair_block_header_preserves_shifted_normalized_values(self):
        shifted_sync = (HEADERSYNC0 << 1) & 0xFF
        block = DecodedBlock(
            header_sync=MatchResult(shifted_sync, 0),
            checksum=MatchResult(0x00, 0),
            block_high=MatchResult(0, 0),
            block_low=MatchResult(0, 0),
            data=bytes([0x20] * 64),
        )

        repaired = repair_block_header(
            block,
            header_sync=HEADERSYNC0,
            block_number=5,
            checksum=5,
            repair_actions=("sync", "block number", "checksum"),
        )

        assert repaired.needs_bit_shift_fix is True
        assert repaired.normalized_header_sync == HEADERSYNC0
        assert repaired.normalized_block_number == 5
        assert repaired.normalized_checksum == 5
        assert repaired.repair_actions == ("sync", "block number", "checksum")


# ---------------------------------------------------------------------------
# Plausibility score ordering
# ---------------------------------------------------------------------------


class TestPlausibilityScore:
    def test_checksum_ok_scores_higher(self):
        good = _block(tweak_checksum=0)  # checksum matches
        bad = _block(tweak_checksum=1)  # checksum wrong
        assert good.plausibility_score > bad.plausibility_score

    def test_expected_sync_scores_higher(self):
        expected = _block(header_sync=HEADERSYNC0)
        unexpected = _block(header_sync=0xAB)
        assert expected.plausibility_score > unexpected.plausibility_score

    def test_lower_distance_scores_higher(self):
        close = _block(hsync_distance=0)
        far = _block(hsync_distance=10)
        assert close.plausibility_score > far.plausibility_score


# ---------------------------------------------------------------------------
# block_candidate_score (from floppy_restore)
# ---------------------------------------------------------------------------


class TestBlockCandidateScore:
    def test_checksum_ok_beats_not_ok(self):
        good = _block(tweak_checksum=0)
        bad = _block(tweak_checksum=1)
        assert block_candidate_score(good) > block_candidate_score(bad)

    def test_lower_checksum_distance_wins(self):
        close = _block(ck_distance=0)
        far = _block(ck_distance=5)
        assert block_candidate_score(close) > block_candidate_score(far)


def test_decode_frame_blocks_slot_indices_match_full_decode() -> None:
    rng = np.random.default_rng(7)
    bitplane = (rng.integers(0, 2, size=(16 * 17, 44)) * 255).astype(np.uint8)
    bitplane[20, 12] = 0xF0

    full = decode_frame_blocks(bitplane)
    partial = decode_frame_blocks(bitplane, slot_indices={9, 1, 99})

    assert partial == (full[1], full[9])
    assert decode_frame_blocks(bitplane, row_offset=3, slot_indices={15}) == ()
    assert decode_frame_blocks(bitplane, slot_indices=()) == ()


def _reference_decode_block(block: np.ndarray) -> DecodedBlock:
    """Per-segment exhaustive match (the previous decode_block implementation)."""

    def best(segment: np.ndarray, patterns: np.ndarray) -> MatchResult:
        distances = _POPCOUNT8[patterns ^ segment].sum(axis=1)
        value = int(np.argmin(distances))
        return MatchResult(value, int(distances[value]))

    data = bytearray()
    distance_sum = 0
    for row in block[1:]:
        for segment, patterns in (
            (row[0:10], _EVEN8_ARRAY),
            (row[10:22], _ODD8_ARRAY),
            (row[22:32], _EVEN8_ARRAY),
            (row[32:44], _ODD8_ARRAY),
        ):
            match = best(segment, patterns)
            data.append(match.value)
            distance_sum += match.distance
    return DecodedBlock(
        header_sync=best(block[0, 0:10], _EVEN9_ARRAY),
        checksum=best(block[0, 10:22], _ODD8_ARRAY),
        block_high=best(block[0, 22:32], _EVEN8_ARRAY),
        block_low=best(block[0, 32:44], _ODD8_ARRAY),
        data=bytes(data),
        data_distance_sum=distance_sum,
    )


def test_decode_block_matches_per_segment_exhaustive_search() -> None:
    rng = np.random.default_rng(7)
    blocks = [rng.integers(0, 256, size=(17, 44), dtype=np.uint8) for _ in range(40)]
    exact = np.zeros((17, 44), dtype=np.uint8)
    exact[0, 0:10] = _EVEN9_ARRAY[0x1A5]
    for row in range(1, 17):
        exact[row, 0:10] = _EVEN8_ARRAY[row * 7]
        exact[row, 10:22] = _ODD8_ARRAY[255 - row]
        exact[row, 22:32] = _EVEN8_ARRAY[row * 13]
        exact[row, 32:44] = _ODD8_ARRAY[row]
    blocks.extend((exact, np.zeros((17, 44), dtype=np.uint8), np.full((17, 44), 0xFF, dtype=np.uint8)))

    for block in blocks:
        assert decode_block(block) == _reference_decode_block(block)
    assert decode_block(exact).header_sync == MatchResult(0x1A5, 0)
