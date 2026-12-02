from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

HIGHBIT = 256
RS_N = 255
RS_K = 239
RS_PARITY_BYTES = RS_N - RS_K
RS_POLY = 0x171
RS_GENERATOR_POLY = (
    0x81,
    0xE7,
    0xF4,
    0xBA,
    0x72,
    0x1E,
    0xCF,
    0xB2,
    0xD4,
    0x62,
    0x5F,
    0x1B,
    0x6C,
    0xF3,
    0x01,
    0x54,
)


@dataclass(frozen=True)
class RSContext:
    powers: tuple[int, ...]
    logarithms: tuple[int, ...]
    multiplicative_inverses: tuple[int, ...]
    multiply_table: bytes
    shift_register_table: bytes
    generator_polynomial: tuple[int, ...]


def _gf_multiply(left: int, right: int) -> int:
    result = 0
    shifted = right
    bit = 1
    while bit < HIGHBIT:
        if shifted & HIGHBIT:
            shifted ^= RS_POLY
        if left & bit:
            result ^= shifted
        bit <<= 1
        shifted <<= 1
    return result & 0xFF


def _build_context() -> RSContext:
    powers = [0] * (HIGHBIT - 1)
    logarithms = [0] * HIGHBIT
    multiplicative_inverses = [0] * HIGHBIT

    value = 1
    for index in range(HIGHBIT - 1):
        powers[index] = value
        logarithms[value] = index
        value <<= 1
        if value & HIGHBIT:
            value ^= RS_POLY

    multiply_table = bytearray(HIGHBIT * HIGHBIT)
    for left in range(HIGHBIT):
        if left != 0:
            inverse_index = (HIGHBIT - 1 - logarithms[left]) % (HIGHBIT - 1)
            multiplicative_inverses[left] = powers[inverse_index]
        base = left * HIGHBIT
        for right in range(HIGHBIT):
            multiply_table[base + right] = _gf_multiply(left, right)

    shift_register_table = bytearray(16 * HIGHBIT * 16)
    for shift in range(16):
        for value in range(HIGHBIT):
            base = value * HIGHBIT
            for index, coefficient in enumerate(RS_GENERATOR_POLY):
                offset = ((index + shift) & 0x0F) + (value << 4) + (shift << 12)
                shift_register_table[offset] = multiply_table[base + coefficient]

    return RSContext(
        powers=tuple(powers),
        logarithms=tuple(logarithms),
        multiplicative_inverses=tuple(multiplicative_inverses),
        multiply_table=bytes(multiply_table),
        shift_register_table=bytes(shift_register_table),
        generator_polynomial=RS_GENERATOR_POLY,
    )


@lru_cache(maxsize=1)
def build_rs_context() -> RSContext:
    return _build_context()


# ---------------------------------------------------------------------------
# Interleaved encode / decode helpers
# ---------------------------------------------------------------------------


def rs_compute_syndromes(codeword: bytes, context: RSContext) -> tuple[int, ...]:
    """Compute 16 syndromes S[i] = codeword(alpha^i) for i=0..15 via Horner's method.

    Mirrors CalcSyndrome in the VBS assembly (b=0, roots alpha^0 … alpha^15).
    Returns a tuple of 16 ints. All-zero means no errors detected.
    """
    assert len(codeword) == RS_N, f"codeword must be {RS_N} bytes, got {len(codeword)}"
    mt = context.multiply_table
    powers = context.powers
    syndromes = []
    for i in range(RS_PARITY_BYTES):
        alpha_i = powers[i] if i > 0 else 1  # alpha^0 = 1
        acc = 0
        for byte in codeword:
            acc = mt[alpha_i * HIGHBIT + acc] ^ byte
        syndromes.append(acc)
    return tuple(syndromes)


def _berlekamp_massey_locator(
    syndromes: tuple[int, ...],
    *,
    multiply_table: bytes,
    multiplicative_inverses: tuple[int, ...],
) -> list[int] | None:
    count = len(syndromes)
    t = count // 2
    current = [0] * (count + 1)
    previous = [0] * (count + 1)
    current[0] = 1
    previous[0] = 1
    locator_degree = 0
    shift = 1
    discrepancy_scale = 1

    for n in range(count):
        discrepancy = syndromes[n]
        for index in range(1, locator_degree + 1):
            discrepancy ^= multiply_table[current[index] * HIGHBIT + syndromes[n - index]]

        if discrepancy == 0:
            shift += 1
            continue

        coeff = multiply_table[discrepancy * HIGHBIT + multiplicative_inverses[discrepancy_scale]]
        if n >= 2 * locator_degree:
            updated = current[:]
            for index in range(shift, count + 1):
                updated[index] ^= multiply_table[coeff * HIGHBIT + previous[index - shift]]
            previous = current[:]
            current = updated
            locator_degree = n + 1 - locator_degree
            discrepancy_scale = discrepancy
            shift = 1
            continue

        for index in range(shift, count + 1):
            current[index] ^= multiply_table[coeff * HIGHBIT + previous[index - shift]]
        shift += 1

    if locator_degree > t:
        return None
    return current[: locator_degree + 1]


def _find_error_roots_and_positions(
    lam: list[int],
    *,
    powers: tuple[int, ...],
    logarithms: tuple[int, ...],
    multiply_table: bytes,
) -> tuple[list[int], list[int]]:
    error_positions: list[int] = []
    error_roots: list[int] = []
    for beta_index in range(RS_N):
        beta = powers[beta_index] if beta_index > 0 else 1
        acc = lam[-1]
        for coeff in reversed(lam[:-1]):
            acc = multiply_table[beta * HIGHBIT + acc] ^ coeff
        if acc != 0:
            continue
        pos = (logarithms[beta] - 1) % RS_N
        error_positions.append(pos)
        error_roots.append(beta)
    return error_roots, error_positions


def _apply_forney_corrections(
    codeword: bytearray,
    *,
    syndromes: tuple[int, ...],
    lam: list[int],
    error_roots: list[int],
    error_positions: list[int],
    multiply_table: bytes,
    multiplicative_inverses: tuple[int, ...],
) -> int:
    omega: list[int] = []
    for omega_index in range(len(lam) - 1):
        value = 0
        for lam_index in range(omega_index + 1):
            value ^= multiply_table[lam[lam_index] * HIGHBIT + syndromes[omega_index - lam_index]]
        omega.append(value)

    errors_corrected = 0
    for beta, pos in zip(error_roots, error_positions, strict=True):
        omega_value = omega[-1]
        for coeff in reversed(omega[:-1]):
            omega_value = multiply_table[beta * HIGHBIT + omega_value] ^ coeff

        lam_prime_value = 0
        beta_power = 1
        for index in range(1, len(lam)):
            if index % 2 == 1:
                lam_prime_value ^= multiply_table[lam[index] * HIGHBIT + beta_power]
            beta_power = multiply_table[beta * HIGHBIT + beta_power]

        if lam_prime_value == 0:
            return -1

        error_value = multiply_table[
            multiplicative_inverses[lam_prime_value] * HIGHBIT
            + multiply_table[multiplicative_inverses[beta] * HIGHBIT + omega_value]
        ]
        codeword[pos] ^= error_value
        errors_corrected += 1

    return errors_corrected


def rs_correct_errors(codeword: bytearray, context: RSContext, *, erasures: tuple[int, ...] = ()) -> int:
    """Correct errors in a received N-byte codeword in-place using Berlekamp-Massey + Chien + Forney.

    Returns the number of errors corrected, or -1 if uncorrectable.
    Raises ValueError if the codeword length is wrong.
    The algorithm mirrors _VWG_CorrectErrs / CalcSyndrome / Berlekamp / FindRoots in the VBS assembly.
    """
    if len(codeword) != RS_N:
        raise ValueError(f"codeword must be {RS_N} bytes, got {len(codeword)}")
    if len(erasures) > RS_PARITY_BYTES or len(set(erasures)) != len(erasures):
        raise ValueError("invalid RS erasure positions")
    if any(position < 0 or position >= RS_N for position in erasures):
        raise ValueError("invalid RS erasure positions")

    syndromes = rs_compute_syndromes(bytes(codeword), context)
    if all(s == 0 for s in syndromes):
        return 0

    reduced = list(syndromes)
    erasure_locator = [1]
    for position in erasures:
        factor = context.powers[RS_N - 1 - position]
        for index in range(len(reduced) - 1):
            reduced[index] = reduced[index + 1] ^ context.multiply_table[factor * HIGHBIT + reduced[index]]
        reduced.pop()
        updated = erasure_locator + [0]
        for index, coefficient in enumerate(erasure_locator):
            updated[index + 1] ^= context.multiply_table[factor * HIGHBIT + coefficient]
        erasure_locator = updated
    unknown_locator = _berlekamp_massey_locator(
        tuple(reduced),
        multiply_table=context.multiply_table,
        multiplicative_inverses=context.multiplicative_inverses,
    )
    if unknown_locator is None:
        return -1
    lam = [0] * (len(unknown_locator) + len(erasure_locator) - 1)
    for i, left in enumerate(unknown_locator):
        for j, right in enumerate(erasure_locator):
            lam[i + j] ^= context.multiply_table[left * HIGHBIT + right]

    error_roots, error_positions = _find_error_roots_and_positions(
        lam,
        powers=context.powers,
        logarithms=context.logarithms,
        multiply_table=context.multiply_table,
    )
    if len(error_positions) != len(lam) - 1:
        return -1  # uncorrectable
    corrected = _apply_forney_corrections(
        codeword,
        syndromes=syndromes,
        lam=lam,
        error_roots=error_roots,
        error_positions=error_positions,
        multiply_table=context.multiply_table,
        multiplicative_inverses=context.multiplicative_inverses,
    )
    if corrected < 0 or (erasures and any(rs_compute_syndromes(bytes(codeword), context))):
        return -1
    return corrected


# ---------------------------------------------------------------------------
# Interleaved-block encode / decode (matching VBS WriteMemRS / ReadMemRS)
# ---------------------------------------------------------------------------

RS_LOG_NUMCW = 10  # lognumcw from backup.c: VBS_WriteMemRS(..., 10, ...)
RS_NUMCW = 1 << RS_LOG_NUMCW  # 1024 codewords per RS block


def rs_deinterleave_chunk(raw_chunk: bytes, numcw: int = RS_NUMCW) -> list[bytearray]:
    """Convert a flat interleaved RS chunk into a list of ``numcw`` codewords.

    The VBS interleaving is column-major: byte position ``j * numcw + cw_idx`` in
    the raw stream belongs to codeword ``cw_idx`` at byte index ``j``.
    ``raw_chunk`` must be exactly ``numcw * RS_N`` bytes long.
    """
    expected = numcw * RS_N
    if len(raw_chunk) != expected:
        raise ValueError(f"raw_chunk must be {expected} bytes, got {len(raw_chunk)}")
    codewords = [bytearray(RS_N) for _ in range(numcw)]
    for j in range(RS_N):
        base = j * numcw
        for cw in range(numcw):
            codewords[cw][j] = raw_chunk[base + cw]
    return codewords


def rs_reinterleave_chunk(codewords: list[bytearray], numcw: int = RS_NUMCW) -> bytes:
    """Inverse of :func:`rs_deinterleave_chunk` — reassemble codewords into a flat chunk."""
    result = bytearray(numcw * RS_N)
    for j in range(RS_N):
        base = j * numcw
        for cw in range(numcw):
            result[base + cw] = codewords[cw][j]
    return bytes(result)


def rs_correct_chunk(
    raw_chunk: bytes,
    numcw: int = RS_NUMCW,
    *,
    progress_callback=None,
    erased_ranges: tuple[tuple[int, int], ...] = (),
    uncertainty: bytes | None = None,
    codeword_callback=None,
) -> tuple[bytes, int]:
    """Correct errors in a full interleaved RS chunk.

    *raw_chunk* is ``numcw * RS_N`` bytes (e.g. 1024 × 255 = 261 120 bytes).
    Returns ``(corrected_chunk, total_errors_corrected)``.
    Raises ``ValueError`` if any codeword is uncorrectable.

    Optional *progress_callback(done, total)* is called every 64 codewords.
    """
    ctx = build_rs_context()
    if uncertainty is not None and len(uncertainty) != len(raw_chunk):
        raise ValueError("invalid RS uncertainty length")
    codewords = rs_deinterleave_chunk(raw_chunk, numcw)
    erasures_by_codeword: list[list[int]] = [[] for _ in range(numcw)]
    for start, end in erased_ranges:
        if start < 0 or end < start or end > len(raw_chunk):
            raise ValueError("invalid RS erased byte range")
        for offset in range(start, end):
            erasures_by_codeword[offset % numcw].append(offset // numcw)
    total = 0
    for index, cw in enumerate(codewords):
        erasures = tuple(erasures_by_codeword[index])
        used_erasures = 0
        original = cw[:] if erasures else None
        n = rs_correct_errors(cw, ctx)
        if n < 0 and erasures and len(erasures) <= RS_PARITY_BYTES:
            cw[:] = original
            n = rs_correct_errors(cw, ctx, erasures=erasures)
            used_erasures = len(erasures)
        if n < 0 and uncertainty is not None:
            cw[:] = raw_chunk[index::numcw]
            ranked = sorted(
                (pos for pos in range(RS_N) if uncertainty[pos * numcw + index] and pos not in erasures),
                key=lambda pos: uncertainty[pos * numcw + index],
                reverse=True,
            )
            # Avoid consuming every parity byte as an erasure: that fits any received codeword.
            for count in range(1, min(len(ranked), RS_PARITY_BYTES - len(erasures) - 4) + 1):
                cw[:] = raw_chunk[index::numcw]
                n = rs_correct_errors(cw, ctx, erasures=erasures + tuple(ranked[:count]))
                if n >= 0:
                    used_erasures = len(erasures) + count
                    break
        if n < 0:
            raise ValueError("Uncorrectable RS errors in chunk")
        total += n
        if codeword_callback is not None:
            codeword_callback(index, n, used_erasures)
        if progress_callback is not None and (index & 63) == 63:
            progress_callback(index + 1, numcw)
    if progress_callback is not None:
        progress_callback(numcw, numcw)
    return rs_reinterleave_chunk(codewords, numcw), total
