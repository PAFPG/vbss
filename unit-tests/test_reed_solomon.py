"""
Unit tests for reed_solomon.py.

Covers:
- GF(256) arithmetic: multiply, inverse, power tables
- rs_encode_codeword: encoded codeword has zero syndromes
- rs_compute_syndromes: all-zero for a valid codeword
- rs_correct_errors: corrects 1 to 8 errors; returns -1 for 9 errors
- rs_deinterleave_chunk / rs_reinterleave_chunk: round-trip identity
- rs_correct_chunk: smoke test on a chunk with injected errors
"""

from __future__ import annotations

import random

import pytest

from vbsdecode.reed_solomon import (
    RS_K,
    RS_N,
    RS_NUMCW,
    build_rs_context,
    rs_compute_syndromes,
    rs_correct_chunk,
    rs_correct_errors,
    rs_deinterleave_chunk,
    rs_reinterleave_chunk,
)


@pytest.fixture(scope="module")
def ctx():
    return build_rs_context()


def rs_encode_codeword(data: bytes, context) -> bytes:
    assert len(data) == RS_K, f"data must be {RS_K} bytes, got {len(data)}"
    parity_size = RS_N - RS_K
    multiply_table = context.multiply_table
    parity = bytearray(parity_size)
    for byte_value in data:
        feedback = byte_value ^ parity[0]
        if feedback:
            base = feedback * 256
            next_parity = bytearray(parity_size)
            for parity_index in range(parity_size - 1):
                coefficient = context.generator_polynomial[parity_index]
                next_parity[parity_index] = parity[parity_index + 1] ^ multiply_table[base + coefficient]
            coefficient = context.generator_polynomial[parity_size - 1]
            next_parity[parity_size - 1] = multiply_table[base + coefficient]
            parity = next_parity
        else:
            parity = parity[1:] + bytearray(1)
    return data + bytes(parity)


# ---------------------------------------------------------------------------
# GF arithmetic
# ---------------------------------------------------------------------------


class TestGFArithmetic:
    def test_multiply_by_zero(self, ctx):
        for x in range(1, 256):
            assert ctx.multiply_table[x * 256 + 0] == 0
            assert ctx.multiply_table[0 * 256 + x] == 0

    def test_multiply_by_one(self, ctx):
        for x in range(256):
            assert ctx.multiply_table[x * 256 + 1] == x
            assert ctx.multiply_table[1 * 256 + x] == x

    def test_multiply_commutative(self, ctx):
        rng = random.Random(0)
        for _ in range(200):
            a = rng.randint(0, 255)
            b = rng.randint(0, 255)
            assert ctx.multiply_table[a * 256 + b] == ctx.multiply_table[b * 256 + a]

    def test_inverse_times_self_is_one(self, ctx):
        mt = ctx.multiply_table
        for x in range(1, 256):
            inv_x = ctx.multiplicative_inverses[x]
            assert mt[x * 256 + inv_x] == 1

    def test_inverse_of_zero_is_zero(self, ctx):
        assert ctx.multiplicative_inverses[0] == 0

    def test_powers_are_cycle_of_255(self, ctx):
        # alpha^255 == alpha^0 == 1  (order of the multiplicative group)
        assert len(ctx.powers) == 255
        assert ctx.powers[0] == 1

    def test_log_and_power_are_inverse(self, ctx):
        for x in range(1, 256):
            assert ctx.powers[ctx.logarithms[x]] == x


# ---------------------------------------------------------------------------
# Encode / syndrome
# ---------------------------------------------------------------------------


class TestEncodeAndSyndromes:
    def test_encode_produces_n_bytes(self, ctx):
        data = bytes(range(RS_K))
        cw = rs_encode_codeword(data, ctx)
        assert len(cw) == RS_N

    def test_encode_starts_with_data(self, ctx):
        data = bytes(range(RS_K))
        cw = rs_encode_codeword(data, ctx)
        assert cw[:RS_K] == data

    def test_valid_codeword_has_zero_syndromes(self, ctx):
        data = bytes(range(RS_K))
        cw = rs_encode_codeword(data, ctx)
        syndromes = rs_compute_syndromes(cw, ctx)
        assert all(s == 0 for s in syndromes)

    def test_all_zero_data_has_zero_syndromes(self, ctx):
        cw = rs_encode_codeword(bytes(RS_K), ctx)
        assert all(s == 0 for s in rs_compute_syndromes(cw, ctx))

    def test_corrupted_codeword_has_nonzero_syndromes(self, ctx):
        cw = bytearray(rs_encode_codeword(bytes(range(RS_K)), ctx))
        cw[0] ^= 0xFF
        syndromes = rs_compute_syndromes(bytes(cw), ctx)
        assert any(s != 0 for s in syndromes)


# ---------------------------------------------------------------------------
# Error correction
# ---------------------------------------------------------------------------


class TestCorrectErrors:
    def _make_codeword_with_errors(self, ctx, rng: random.Random, num_errors: int) -> tuple[bytearray, list[int]]:
        data = bytes(rng.randint(0, 255) for _ in range(RS_K))
        cw = bytearray(rs_encode_codeword(data, ctx))
        positions = rng.sample(range(RS_N), num_errors)
        for pos in positions:
            cw[pos] ^= rng.randint(1, 255)
        return cw, positions

    def test_no_errors_returns_zero(self, ctx):
        data = bytes(range(RS_K))
        cw = bytearray(rs_encode_codeword(data, ctx))
        assert rs_correct_errors(cw, ctx) == 0

    def test_single_error_corrected(self, ctx):
        rng = random.Random(42)
        for _ in range(20):
            cw, _ = self._make_codeword_with_errors(ctx, rng, 1)
            count = rs_correct_errors(cw, ctx)
            assert count == 1
            assert rs_compute_syndromes(bytes(cw), ctx) == tuple([0] * 16)

    @pytest.mark.parametrize(("erased", "unknown"), [(1, 7), (4, 6), (8, 4), (16, 0)])
    def test_known_erasures_and_unknown_errors(self, ctx, erased, unknown):
        rng = random.Random(erased * 100 + unknown)
        original = rs_encode_codeword(bytes(rng.randrange(256) for _ in range(RS_K)), ctx)
        positions = rng.sample(range(RS_N), erased + unknown)
        damaged = bytearray(original)
        for position in positions:
            damaged[position] ^= rng.randrange(1, 256)
        assert rs_correct_errors(damaged, ctx, erasures=tuple(positions[:erased])) == len(positions)
        assert damaged == original

    def test_erasures_and_errors_over_capacity_are_rejected(self, ctx):
        rng = random.Random(12345)
        original = rs_encode_codeword(bytes(rng.randrange(256) for _ in range(RS_K)), ctx)
        positions = rng.sample(range(RS_N), 12)
        damaged = bytearray(original)
        for position in positions:
            damaged[position] ^= rng.randrange(1, 256)
        assert rs_correct_errors(damaged, ctx, erasures=tuple(positions[:4])) == -1

    @pytest.mark.parametrize("num_errors", range(2, 9))
    def test_up_to_eight_errors_corrected(self, ctx, num_errors):
        rng = random.Random(100 + num_errors)
        for _ in range(10):
            cw, _ = self._make_codeword_with_errors(ctx, rng, num_errors)
            count = rs_correct_errors(cw, ctx)
            assert count == num_errors
            assert rs_compute_syndromes(bytes(cw), ctx) == tuple([0] * 16)

    def test_nine_errors_uncorrectable(self, ctx):
        rng = random.Random(999)
        failures = 0
        for _ in range(20):
            cw, _ = self._make_codeword_with_errors(ctx, rng, 9)
            result = rs_correct_errors(cw, ctx)
            if result == -1:
                failures += 1
        # With 9 errors all 20 attempts should be uncorrectable
        assert failures == 20

    def test_wrong_length_raises(self, ctx):
        with pytest.raises(ValueError):
            rs_correct_errors(bytearray(100), ctx)


# ---------------------------------------------------------------------------
# Interleaving round-trip
# ---------------------------------------------------------------------------


class TestInterleaving:
    def test_deinterleave_reinterleave_identity(self, ctx):
        rng = random.Random(7)
        raw = bytes(rng.randint(0, 255) for _ in range(RS_NUMCW * RS_N))
        codewords = rs_deinterleave_chunk(raw, RS_NUMCW)
        reconstructed = rs_reinterleave_chunk(codewords, RS_NUMCW)
        assert raw == reconstructed

    def test_deinterleave_produces_numcw_codewords(self, ctx):
        raw = bytes(RS_NUMCW * RS_N)
        cws = rs_deinterleave_chunk(raw, RS_NUMCW)
        assert len(cws) == RS_NUMCW
        assert all(len(cw) == RS_N for cw in cws)

    def test_deinterleave_wrong_length_raises(self):
        with pytest.raises(ValueError):
            rs_deinterleave_chunk(bytes(100), RS_NUMCW)


class TestCorrectChunk:
    def test_uncertain_sample_erasures_recover_interleaved_codeword(self, ctx):
        codewords = [bytearray(rs_encode_codeword(bytes(range(RS_K)), ctx)) for _ in range(2)]
        original = rs_reinterleave_chunk(codewords, 2)
        damaged = bytearray(original)
        uncertainty = bytearray(len(damaged))
        for position in range(9):
            offset = position * 2 + 1
            damaged[offset] ^= position + 1
            if position < 4:
                uncertainty[offset] = 5

        with pytest.raises(ValueError, match="Uncorrectable"):
            rs_correct_chunk(bytes(damaged), 2)
        stats = []
        corrected, count = rs_correct_chunk(
            bytes(damaged),
            2,
            uncertainty=bytes(uncertainty),
            codeword_callback=lambda index, errors, erasures: stats.append((index, errors, erasures)),
        )
        assert corrected == original
        assert count == 9
        assert stats == [(0, 0, 0), (1, 9, 2)]

    def test_uncertainty_length_must_match_chunk(self):
        with pytest.raises(ValueError, match="uncertainty length"):
            rs_correct_chunk(bytes(RS_N), 1, uncertainty=b"x")

    def test_standard_correction_succeeds_with_many_erasure_hints(self, ctx):
        original = rs_encode_codeword(bytes(range(RS_K)), ctx)
        damaged = bytearray(original)
        damaged[1] ^= 0x55
        damaged[2] ^= 0xAA
        corrected, _ = rs_correct_chunk(bytes(damaged), 1, erased_ranges=((0, 17),))
        assert corrected == original

    def test_interleaved_missing_ranges_are_corrected_as_erasures(self, ctx):
        codewords = [bytearray(rs_encode_codeword(bytes(range(RS_K)), ctx)) for _ in range(4)]
        original = rs_reinterleave_chunk(codewords, 4)
        damaged = bytearray(original)
        erased_ranges = tuple((position * 4, position * 4 + 4) for position in range(10, 20))
        for start, end in erased_ranges:
            damaged[start:end] = bytes(end - start)
        corrected, _ = rs_correct_chunk(bytes(damaged), 4, erased_ranges=erased_ranges)
        assert corrected == original

    def test_valid_chunk_unchanged(self, ctx):
        rng = random.Random(13)
        # Build RS_NUMCW valid codewords
        codewords = [
            bytearray(rs_encode_codeword(bytes(rng.randint(0, 255) for _ in range(RS_K)), ctx)) for _ in range(RS_NUMCW)
        ]
        raw = rs_reinterleave_chunk(codewords, RS_NUMCW)
        corrected, total = rs_correct_chunk(raw, RS_NUMCW)
        assert total == 0
        assert corrected == raw

    def test_chunk_with_errors_corrected(self, ctx):
        rng = random.Random(77)
        codewords = [
            bytearray(rs_encode_codeword(bytes(rng.randint(0, 255) for _ in range(RS_K)), ctx)) for _ in range(RS_NUMCW)
        ]
        # Inject 1 error into first 10 codewords
        for i in range(10):
            codewords[i][0] ^= 0xAB
        raw = rs_reinterleave_chunk(codewords, RS_NUMCW)
        corrected, total = rs_correct_chunk(raw, RS_NUMCW)
        assert total >= 10

    def test_uncorrectable_chunk_raises(self, ctx):
        rng = random.Random(55)
        # Build a single-codeword chunk with 9 errors (guaranteed uncorrectable)
        numcw = 1
        cw = bytearray(rs_encode_codeword(bytes(rng.randint(0, 255) for _ in range(RS_K)), ctx))
        positions = rng.sample(range(RS_N), 9)
        for p in positions:
            cw[p] ^= rng.randint(1, 255)
        raw = bytes(cw)  # numcw=1, so no real interleaving
        with pytest.raises(ValueError):
            rs_correct_chunk(raw, numcw)
