from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

import numpy as np

from . import constants as _constants
from .constants import HEADERSYNC0, HEADERSYNC1
from .tables import load_tables

if TYPE_CHECKING:
    from .png_input import LoadedFrame


ChecksumMode = Literal["auto", "sum", "crc8"]
_ACTIVE_CHECKSUM_MODE: ChecksumMode = "auto"
BLOCK_NUMBER_REMAP_REPAIR = "block number remap"


def set_active_checksum_mode(mode: ChecksumMode) -> None:
    global _ACTIVE_CHECKSUM_MODE
    if mode not in ("auto", "sum", "crc8"):
        raise ValueError(f"unsupported checksum mode: {mode}")
    _ACTIVE_CHECKSUM_MODE = mode


def get_active_checksum_mode() -> ChecksumMode:
    return _ACTIVE_CHECKSUM_MODE


@dataclass(frozen=True)
class MatchResult:
    value: int
    distance: int


@dataclass(frozen=True)
class DecodedBlock:
    header_sync: MatchResult
    checksum: MatchResult
    block_high: MatchResult
    block_low: MatchResult
    data: bytes
    data_distances: tuple[int, ...] = ()
    data_distance_sum: int = 0
    repair_actions: tuple[str, ...] = ()
    # Bits whose carrier cell was neither clearly black nor clearly white, least certain first.
    # Index = byte * 8 + bit over the 64 raw data bytes followed by the raw checksum byte.
    uncertain_bits: tuple[int, ...] = ()

    # Cached derived values (computed once in __post_init__).
    _needs_fix: bool = False
    _norm_data: bytes = b""
    _norm_hs: int = 0
    _norm_ck: int = 0
    _norm_bh: int = 0
    _norm_bl: int = 0
    _ck_sum: int = 0  # normalized sum checksum
    _ck_crc8: int = 0  # normalized crc8 checksum
    _ck_sum_raw: int = 0  # raw sum checksum
    _ck_crc8_raw: int = 0  # raw crc8 checksum

    def __post_init__(self) -> None:
        hs = self.header_sync.value
        bh = self.block_high.value
        bl = self.block_low.value
        ck = self.checksum.value
        data = self.data

        fix = (
            hs == (HEADERSYNC0 << 1) and bh == 0 and (bl & 1) == 0 and (ck & 1) == 0 and all((v & 1) == 0 for v in data)
        )
        object.__setattr__(self, "_needs_fix", fix)

        # Precompute raw checksums.
        data_sum = sum(data)
        raw_sum_ck = (bh + bl + data_sum) & 0xFF
        crc = _CRCTAB8[bh]
        crc = _CRCTAB8[crc ^ bl]
        for b in data:
            crc = _CRCTAB8[crc ^ b]
        raw_crc8_ck = crc

        data_distance_sum = sum(self.data_distances) if self.data_distances else self.data_distance_sum
        object.__setattr__(self, "data_distance_sum", data_distance_sum)

        object.__setattr__(self, "_ck_sum_raw", raw_sum_ck)
        object.__setattr__(self, "_ck_crc8_raw", raw_crc8_ck)

        if fix:
            nbh = bh >> 1
            nbl = bl >> 1
            nck = ck >> 1
            nhs = hs >> 1
            nd = bytes(v >> 1 for v in data)
            object.__setattr__(self, "_norm_data", nd)
            object.__setattr__(self, "_norm_hs", nhs)
            object.__setattr__(self, "_norm_ck", nck)
            object.__setattr__(self, "_norm_bh", nbh)
            object.__setattr__(self, "_norm_bl", nbl)
            object.__setattr__(self, "_ck_sum", (nbh + nbl + sum(nd)) & 0xFF)
            crc = _CRCTAB8[nbh]
            crc = _CRCTAB8[crc ^ nbl]
            for b in nd:
                crc = _CRCTAB8[crc ^ b]
            object.__setattr__(self, "_ck_crc8", crc)
        else:
            object.__setattr__(self, "_norm_data", data)
            object.__setattr__(self, "_norm_hs", hs)
            object.__setattr__(self, "_norm_ck", ck)
            object.__setattr__(self, "_norm_bh", bh)
            object.__setattr__(self, "_norm_bl", bl)
            object.__setattr__(self, "_ck_sum", raw_sum_ck)
            object.__setattr__(self, "_ck_crc8", raw_crc8_ck)

    @property
    def needs_bit_shift_fix(self) -> bool:
        return self._needs_fix

    @staticmethod
    def _normalize_byte(value: int, needs_fix: bool) -> int:
        return (value >> 1) if needs_fix else value

    @property
    def normalized_header_sync(self) -> int:
        return self._norm_hs

    @property
    def normalized_checksum(self) -> int:
        return self._norm_ck

    @property
    def normalized_block_high(self) -> int:
        return self._norm_bh

    @property
    def normalized_block_low(self) -> int:
        return self._norm_bl

    @property
    def normalized_data(self) -> bytes:
        return self._norm_data

    @property
    def block_number(self) -> int:
        return (self.block_high.value << 8) | self.block_low.value

    @property
    def normalized_block_number(self) -> int:
        return (self._norm_bh << 8) | self._norm_bl

    @property
    def computed_checksum(self) -> int:
        return self._ck_sum_raw

    @property
    def normalized_computed_checksum(self) -> int:
        return self._ck_sum

    @property
    def computed_checksum_crc8(self) -> int:
        return self._ck_crc8_raw

    @property
    def normalized_computed_checksum_crc8(self) -> int:
        return self._ck_crc8

    def checksum_match_kind(self, *, normalized: bool = True, mode: ChecksumMode | None = None) -> str:
        resolved_mode = _ACTIVE_CHECKSUM_MODE if mode is None else mode
        if normalized:
            stored = self._norm_ck
            sum_value = self._ck_sum
            crc8_value = self._ck_crc8
        else:
            stored = self.checksum.value
            sum_value = self._ck_sum_raw
            crc8_value = self._ck_crc8_raw

        if resolved_mode == "sum":
            return "sum" if stored == sum_value else "bad"
        if resolved_mode == "crc8":
            return "crc8" if stored == crc8_value else "bad"
        if stored == sum_value:
            return "sum"
        if stored == crc8_value:
            return "crc8"
        return "bad"

    @property
    def checksum_matches(self) -> bool:
        return self.checksum_match_kind(normalized=False) != "bad"

    @property
    def normalized_checksum_matches(self) -> bool:
        return self.checksum_match_kind(normalized=True) != "bad"

    @property
    def header_is_expected(self) -> bool:
        return self.header_sync.value in (HEADERSYNC0, HEADERSYNC1)

    @property
    def normalized_header_is_expected(self) -> bool:
        return self.normalized_header_sync in (HEADERSYNC0, HEADERSYNC1)

    @property
    def average_data_distance(self) -> float:
        if self.data_distance_sum <= 0 or not self.data:
            return 0.0
        return self.data_distance_sum / len(self.data)

    @property
    def plausibility_score(self) -> float:
        score = 0.0
        if self.normalized_header_is_expected:
            score += 100.0
        if self.normalized_checksum_matches:
            score += 100.0
        score -= self.header_sync.distance * 2.0
        score -= self.checksum.distance * 2.0
        score -= self.average_data_distance
        return score


def _encode_normalized_byte(value: int, *, needs_fix: bool) -> int:
    if not 0 <= value <= 0xFF:
        raise ValueError(f"byte value out of range: {value}")
    if not needs_fix:
        return value
    return (value << 1) & 0xFF


def repair_block_header(
    block: DecodedBlock,
    *,
    header_sync: int | None = None,
    block_number: int | None = None,
    checksum: int | None = None,
    repair_actions: tuple[str, ...] = (),
) -> DecodedBlock:
    needs_fix = block.needs_bit_shift_fix
    repaired = block

    if header_sync is not None:
        repaired = replace(
            repaired,
            header_sync=replace(
                repaired.header_sync,
                value=_encode_normalized_byte(header_sync, needs_fix=needs_fix),
                distance=max(repaired.header_sync.distance, 10),
            ),
        )

    if block_number is not None:
        block_high = (block_number >> 8) & 0xFF
        block_low = block_number & 0xFF
        repaired = replace(
            repaired,
            block_high=replace(
                repaired.block_high,
                value=_encode_normalized_byte(block_high, needs_fix=needs_fix),
            ),
            block_low=replace(
                repaired.block_low,
                value=_encode_normalized_byte(block_low, needs_fix=needs_fix),
            ),
        )

    if checksum is not None:
        repaired = replace(
            repaired,
            checksum=replace(
                repaired.checksum,
                value=_encode_normalized_byte(checksum, needs_fix=needs_fix),
                distance=max(repaired.checksum.distance, 12),
            ),
        )

    if repair_actions:
        repaired = replace(repaired, repair_actions=tuple(dict.fromkeys(repair_actions)))

    return repaired


def preferred_repair_checksum(block: DecodedBlock) -> int:
    if _ACTIVE_CHECKSUM_MODE == "crc8":
        return block.normalized_computed_checksum_crc8
    return block.normalized_computed_checksum


def _patterns_to_array(patterns: list[bytes]) -> np.ndarray:
    row_len = len(patterns[0])
    combined = b"".join(patterns)
    return np.frombuffer(combined, dtype=np.uint8).reshape(len(patterns), row_len).copy()


def _build_even8_patterns() -> list[bytes]:
    tables = load_tables()
    lsb4 = tables["lsb4table"]
    msb4 = tables["msb4table"]
    patterns: list[bytes] = []
    for value in range(256):
        offset = ((value << 1) & 0xFF) * 4
        # `scc` stores 0xFF when the carry flag is clear, so the marker byte is white for msb=0.
        carry = 0x00 if value & 0x80 else 0xFF
        patterns.append(lsb4[offset : offset + 4] + msb4[offset : offset + 4] + bytes([carry, 0x00]))
    return patterns


def _build_odd8_patterns() -> list[bytes]:
    tables = load_tables()
    lsb4 = tables["lsb4table"]
    msb4 = tables["msb4table"]
    patterns: list[bytes] = []
    for value in range(256):
        offset = value * 4
        patterns.append(bytes([0x00, 0xFF]) + lsb4[offset : offset + 4] + msb4[offset : offset + 4] + b"\x00\x00")
    return patterns


def _build_even9_patterns() -> list[bytes]:
    tables = load_tables()
    lsb4 = tables["lsb4table"]
    msb4 = tables["msb4table"]
    patterns: list[bytes] = []
    for value in range(512):
        shifted = value >> 1
        offset = shifted * 4
        # `lsr.w #1` moves bit0 into carry; `scc` writes 0xFF when that carry is clear.
        second = 0x00 if value & 0x01 else 0xFF
        patterns.append(bytes([0xFF, second]) + lsb4[offset : offset + 4] + msb4[offset : offset + 4])
    return patterns


EVEN8_PATTERNS = _build_even8_patterns()
ODD8_PATTERNS = _build_odd8_patterns()
EVEN9_PATTERNS = _build_even9_patterns()

_POPCOUNT8: np.ndarray = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
_EVEN8_ARRAY: np.ndarray = _patterns_to_array(EVEN8_PATTERNS)  # (256, 10)
_ODD8_ARRAY: np.ndarray = _patterns_to_array(ODD8_PATTERNS)  # (256, 12)
_EVEN9_ARRAY: np.ndarray = _patterns_to_array(EVEN9_PATTERNS)  # (512, 10)


def _build_nibble_arrays() -> tuple[np.ndarray, np.ndarray]:
    """Return (LSB4_PATS, MSB4_PATS) each shape (16, 4).

    Both tables store patterns for nibbles 0..15.
    lsb4 pattern for nibble k  → lsb4table[k*4 : k*4+4]   (indexed by v & 0x0F)
    msb4 pattern for nibble k  → msb4table[k*16*4 : k*16*4+4]  (indexed by v >> 4)
    """
    tables = load_tables()
    lsb4 = tables["lsb4table"]
    msb4 = tables["msb4table"]
    lsb4_pats = np.array([list(lsb4[k * 4 : k * 4 + 4]) for k in range(16)], dtype=np.uint8)
    msb4_pats = np.array([list(msb4[k * 16 * 4 : k * 16 * 4 + 4]) for k in range(16)], dtype=np.uint8)
    return lsb4_pats, msb4_pats


_LSB4_PATS: np.ndarray
_MSB4_PATS: np.ndarray
_LSB4_PATS, _MSB4_PATS = _build_nibble_arrays()
_LSB4_PACKED = _LSB4_PATS.view(np.uint32).reshape(-1)
_MSB4_PACKED = _MSB4_PATS.view(np.uint32).reshape(-1)
_NIBBLE_ROW_INDICES: dict[int, np.ndarray] = {}

MAX_UNCERTAIN_BITS = 32
_CARRIER_LEVEL_MIDPOINT = 4
# Carrier cell offsets inside a segment for bits 0..7 of the encoded value.
_ODD8_BIT_CELL_OFFSETS = (2, 3, 4, 5, 6, 7, 8, 9)
_EVEN8_BIT_CELL_OFFSETS = (1, 2, 3, 4, 5, 6, 7, 8)
_DATA_SEGMENTS = (
    (0, _EVEN8_BIT_CELL_OFFSETS),
    (10, _ODD8_BIT_CELL_OFFSETS),
    (22, _EVEN8_BIT_CELL_OFFSETS),
    (32, _ODD8_BIT_CELL_OFFSETS),
)


def _build_bit_cell_map() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row, column and bit index of the carrier cell of every bit of the 64 data bytes and the checksum."""
    rows: list[int] = []
    cols: list[int] = []
    bits: list[int] = []
    for data_row in range(16):
        for segment, (start, offsets) in enumerate(_DATA_SEGMENTS):
            byte_index = data_row * 4 + segment
            for bit, offset in enumerate(offsets):
                rows.append(data_row + 1)
                cols.append(start + offset)
                bits.append(byte_index * 8 + bit)
    for bit, offset in enumerate(_ODD8_BIT_CELL_OFFSETS):
        rows.append(0)
        cols.append(10 + offset)
        bits.append(64 * 8 + bit)
    return np.array(rows, dtype=np.intp), np.array(cols, dtype=np.intp), np.array(bits, dtype=np.int16)


_BIT_CELL_ROWS, _BIT_CELL_COLS, _BIT_CELL_BITS = _build_bit_cell_map()


def _uncertain_bits_by_block(raw: np.ndarray) -> list[tuple[int, ...]] | None:
    """Uncertain bits of every block of ``raw`` (count, 17, 44); ``None`` when every cell is saturated."""
    # Thermometer bytes 0x80..0xFE are exactly the bytes with bit 7 set and bit 0 clear.
    if not np.any((raw & 0x81) == 0x80):
        return None
    levels = _POPCOUNT8[raw[:, _BIT_CELL_ROWS, _BIT_CELL_COLS]].astype(np.int8)
    uncertain = (levels > 0) & (levels < 8)
    if not uncertain.any():
        return None
    distance = np.abs(levels - _CARRIER_LEVEL_MIDPOINT)
    result: list[tuple[int, ...]] = []
    for block_uncertain, block_distance in zip(uncertain, distance, strict=True):
        positions = np.flatnonzero(block_uncertain)
        if positions.size == 0:
            result.append(())
            continue
        ordered = positions[np.argsort(block_distance[positions], kind="stable")][:MAX_UNCERTAIN_BITS]
        result.append(tuple(int(bit) for bit in _BIT_CELL_BITS[ordered]))
    return result


_CRCTAB8: bytes = load_tables()["crctab8"]


def _pack_segments(segments: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(N, 10|12) byte segments as (uint64 of bytes 0..7, uint16|uint32 of the rest) for word-wise popcounts."""
    head = np.ascontiguousarray(segments[:, :8]).view(np.uint64).reshape(-1)
    tail_dtype = np.uint16 if segments.shape[1] == 10 else np.uint32
    tail = np.ascontiguousarray(segments[:, 8:]).view(tail_dtype).reshape(-1)
    return head, tail


_EVEN9_PACKED = _pack_segments(_EVEN9_ARRAY)
_EVEN8_PACKED = _pack_segments(_EVEN8_ARRAY)
_ODD8_PACKED = _pack_segments(_ODD8_ARRAY)


def _best_matches(
    segments: np.ndarray, packed_patterns: tuple[np.ndarray, np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """Closest pattern index and its Hamming distance per segment; ties keep the lowest index."""
    head, tail = _pack_segments(segments)
    pattern_head, pattern_tail = packed_patterns
    distances = np.bitwise_count(head[:, None] ^ pattern_head[None, :]).astype(np.int32) + np.bitwise_count(
        tail[:, None] ^ pattern_tail[None, :]
    )
    values = np.argmin(distances, axis=1)
    return values, distances[np.arange(len(values)), values]


def decode_block(block: np.ndarray) -> DecodedBlock:
    """Exhaustive pattern match of one block; every segment of the block is matched in one batch per pattern set."""
    if block.shape != (17, 44):
        raise ValueError(f"expected block shape (17, 44), got {block.shape}")

    row0 = block[0:1]
    rows = block[1:]
    row_count = rows.shape[0]
    header_value, header_distance = _best_matches(row0[:, 0:10], _EVEN9_PACKED)
    # EVEN8 segments: block high, then the data columns 0..9 and 22..31 of every row.
    even_values, even_distances = _best_matches(
        np.concatenate((row0[:, 22:32], rows[:, 0:10], rows[:, 22:32])), _EVEN8_PACKED
    )
    # ODD8 segments: checksum and block low, then the data columns 10..21 and 32..43 of every row.
    odd_values, odd_distances = _best_matches(
        np.concatenate((row0[:, 10:22], row0[:, 32:44], rows[:, 10:22], rows[:, 32:44])), _ODD8_PACKED
    )

    data_columns = (
        (even_values[1 : 1 + row_count], even_distances[1 : 1 + row_count]),
        (odd_values[2 : 2 + row_count], odd_distances[2 : 2 + row_count]),
        (even_values[1 + row_count :], even_distances[1 + row_count :]),
        (odd_values[2 + row_count :], odd_distances[2 + row_count :]),
    )
    data_values = np.stack([values for values, _ in data_columns], axis=1)
    data_distances = np.stack([distances for _, distances in data_columns], axis=1)
    return DecodedBlock(
        header_sync=MatchResult(int(header_value[0]), int(header_distance[0])),
        checksum=MatchResult(int(odd_values[0]), int(odd_distances[0])),
        block_high=MatchResult(int(even_values[0]), int(even_distances[0])),
        block_low=MatchResult(int(odd_values[1]), int(odd_distances[1])),
        data=data_values.astype(np.uint8).tobytes(),
        data_distance_sum=int(data_distances.sum()),
    )


def decode_frame_blocks(
    frame: np.ndarray | LoadedFrame,
    block_count: int | None = None,
    row_offset: int = 0,
    slot_indices: Collection[int] | None = None,
) -> tuple[DecodedBlock, ...]:
    """Decode the VBS blocks of a frame; with ``slot_indices`` only those slots, in slot order.

    Slot selection happens after the usable block count is known, so a selected slot is decoded
    exactly when a full decode would have decoded it.
    """
    if row_offset < 0 or row_offset >= 17:
        raise ValueError(f"row_offset must be in range 0..16, got {row_offset}")

    if hasattr(frame, "sample_rows"):
        bitplane = getattr(frame, "bitplane", None)
        if (
            row_offset == 0
            and isinstance(bitplane, np.ndarray)
            and bitplane.ndim == 2
            and bitplane.shape[1] == 44
            and bitplane.shape[0] > 0
        ):
            usable_rows = bitplane.shape[0] - row_offset
            blocks_available = usable_rows // 17
            count = blocks_available if block_count is None else min(block_count, blocks_available)
            if count == 0:
                return ()
            raw = bitplane[row_offset : row_offset + count * 17].reshape(count, 17, 44)
        else:
            max_blocks = (
                _constants.BLOCKS_PER_FRAME if block_count is None else min(block_count, _constants.BLOCKS_PER_FRAME)
            )
            raw = None
            count = 0
            for candidate_count in range(max_blocks, 0, -1):
                try:
                    sampled = frame.sample_rows(0, candidate_count * 17, row_phase=row_offset)
                except ValueError:
                    continue
                raw = sampled.reshape(candidate_count, 17, 44)
                count = candidate_count
                break
            if raw is None:
                return ()
    else:
        bitplane = frame
        if bitplane.ndim != 2 or bitplane.shape[1] != 44:
            raise ValueError(f"expected bitplane with 44-byte rows, got {bitplane.shape}")
        usable_rows = bitplane.shape[0] - row_offset
        blocks_available = usable_rows // 17
        count = blocks_available if block_count is None else min(block_count, blocks_available)
        if count == 0:
            return ()

        # Reshape to (count, 17, 44) — all blocks at once, zero-copy view.
        raw = bitplane[row_offset : row_offset + count * 17].reshape(count, 17, 44)

    if slot_indices is not None:
        selected = sorted(slot for slot in set(slot_indices) if 0 <= slot < count)
        if not selected:
            return ()
        raw = raw[selected]
        count = len(selected)

    # ---- Header row (row 0) ----
    row0 = raw[:, 0, :]  # (count, 44)
    hs_v, hs_d = _nibble_decode_even9(row0[:, 0:10])
    ck_v, ck_d = _nibble_decode_odd8(row0[:, 10:22])
    bh_v, bh_d = _nibble_decode_even8(row0[:, 22:32])
    bl_v, bl_d = _nibble_decode_odd8(row0[:, 32:44])

    # ---- Data rows 1..16 ----
    # Flatten to (count*16, col_slice) for each segment type.
    dr = raw[:, 1:, :]  # (count, 16, 44)
    n16 = count * 16
    dv_e8a, dd_e8a = _nibble_decode_even8(dr[:, :, 0:10].reshape(n16, 10))
    dv_o8a, dd_o8a = _nibble_decode_odd8(dr[:, :, 10:22].reshape(n16, 12))
    dv_e8b, dd_e8b = _nibble_decode_even8(dr[:, :, 22:32].reshape(n16, 10))
    dv_o8b, dd_o8b = _nibble_decode_odd8(dr[:, :, 32:44].reshape(n16, 12))

    # Interleave [e8a, o8a, e8b, o8b] → (count, 16, 4) row-major
    data_vals = np.stack(
        [dv_e8a.reshape(count, 16), dv_o8a.reshape(count, 16), dv_e8b.reshape(count, 16), dv_o8b.reshape(count, 16)],
        axis=2,
    )  # (count, 16, 4)
    data_dists = np.stack(
        [dd_e8a.reshape(count, 16), dd_o8a.reshape(count, 16), dd_e8b.reshape(count, 16), dd_o8b.reshape(count, 16)],
        axis=2,
    )  # (count, 16, 4)

    flat_data_vals = data_vals.reshape(count, 64)
    flat_data_dists = data_dists.reshape(count, 64)
    uncertain_bits = _uncertain_bits_by_block(raw)

    decoded: list[DecodedBlock] = []
    for i in range(count):
        dv = flat_data_vals[i]
        dd = flat_data_dists[i]
        decoded.append(
            DecodedBlock(
                header_sync=MatchResult(int(hs_v[i]), int(hs_d[i])),
                checksum=MatchResult(int(ck_v[i]), int(ck_d[i])),
                block_high=MatchResult(int(bh_v[i]), int(bh_d[i])),
                block_low=MatchResult(int(bl_v[i]), int(bl_d[i])),
                data=dv.tobytes(),
                data_distance_sum=int(dd.sum()),
                uncertain_bits=() if uncertain_bits is None else uncertain_bits[i],
            )
        )
    return tuple(decoded)


def _nibble_batch(segs4: np.ndarray, packed_patterns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Match N×4-byte segments against 16 nibble patterns. Returns (nibbles (N,), dists (N,))."""
    packed_segments = segs4.view(np.uint32).reshape(-1)
    dists = np.bitwise_count(packed_segments[:, np.newaxis] ^ packed_patterns[np.newaxis, :])
    best = np.argmin(dists, axis=1)
    row_indices = _NIBBLE_ROW_INDICES.get(len(best))
    if row_indices is None:
        row_indices = np.arange(len(best))
        _NIBBLE_ROW_INDICES[len(best)] = row_indices
    return best.astype(np.uint8), dists[row_indices, best]


def _nibble_decode_odd8(segs12: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decode ODD8 segments (N, 12) → (values (N,), distances (N,)).

    Pattern layout: [0x00, 0xFF, lsb4×4, msb4×4, 0x00, 0x00]
    lsb4 segment encodes value & 0x0F; msb4 pattern encodes value >> 4.
    """
    lsb_nib, d_lsb = _nibble_batch(segs12[:, 2:6], _LSB4_PACKED)
    msb_nib, d_msb = _nibble_batch(segs12[:, 6:10], _MSB4_PACKED)
    values = (msb_nib << np.uint8(4)) | lsb_nib
    d_mark = (
        _POPCOUNT8[segs12[:, 0]]  # vs 0x00
        + _POPCOUNT8[segs12[:, 1] ^ 0xFF]  # vs 0xFF
        + _POPCOUNT8[segs12[:, 10]]  # vs 0x00
        + _POPCOUNT8[segs12[:, 11]]  # vs 0x00
    )
    return values, d_lsb + d_msb + d_mark


def _nibble_decode_even8(segs10: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decode EVEN8 segments (N, 10) → (values (N,), distances (N,)).

    Pattern layout: [lsb4×4, msb4×4, carry, 0x00]
    lsb4/msb4 encode x=(value*2)&0xFF; carry byte encodes value >> 7.
    """
    lsb_nib, d_lsb = _nibble_batch(segs10[:, 0:4], _LSB4_PACKED)
    msb_nib, d_msb = _nibble_batch(segs10[:, 4:8], _MSB4_PACKED)
    x = (msb_nib << np.uint8(4)) | lsb_nib  # x = (value*2) & 0xFF
    carry = segs10[:, 8]
    d_carry_low = _POPCOUNT8[carry ^ 0xFF]  # cost if value < 128
    d_carry_high = _POPCOUNT8[carry]  # cost if value >= 128
    msb_bit = (d_carry_low > d_carry_high).astype(np.uint8)
    values = (x >> np.uint8(1)) | (msb_bit << np.uint8(7))
    d_trail = _POPCOUNT8[segs10[:, 9]]  # vs 0x00
    return values, d_lsb + d_msb + np.minimum(d_carry_low, d_carry_high) + d_trail


def _nibble_decode_even9(segs10: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decode EVEN9 segments (N, 10) → (values (N,) in 0..511, distances (N,)).

    Pattern layout: [0xFF, second, lsb4×4, msb4×4]
    lsb4/msb4 encode y=value>>1; second byte encodes value & 0x01.
    """
    lsb_nib, d_lsb = _nibble_batch(segs10[:, 2:6], _LSB4_PACKED)
    msb_nib, d_msb = _nibble_batch(segs10[:, 6:10], _MSB4_PACKED)
    y = (msb_nib.astype(np.uint16) << 4) | lsb_nib  # y = value >> 1
    second = segs10[:, 1]
    d_lsb1 = _POPCOUNT8[second]  # cost if lsb=1 (second=0x00)
    d_lsb0 = _POPCOUNT8[second ^ 0xFF]  # cost if lsb=0 (second=0xFF)
    lsb_bit = (d_lsb1 < d_lsb0).astype(np.uint16)
    values = (y << 1) | lsb_bit
    d_mark = _POPCOUNT8[segs10[:, 0] ^ 0xFF]  # vs 0xFF
    return values, d_lsb + d_msb + d_mark + np.minimum(d_lsb1, d_lsb0)
