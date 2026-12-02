"""Bit-level resolution of VBS blocks against an ADF-W track CRC16.

A bad sector slot usually contains one block whose every read fails the VBS checksum.
The bits of such a block are unknowns: bits on which its reads disagree are free, and
up to ``ADFW_BIT_MAX_FLIPS`` of the remaining bits may be flipped. A slot without such a
block may hold a silent VBS error; each of its VBS-valid blocks is then a suspect whose
bits may be flipped. The internal checks (sector data checksums, VBS CRC-8) are affine over
GF(2): their response to every unknown is measured once, and all value sets passing them
are solved for. The ADF-W CRC16 then decides among at most ``ADFW_BIT_MAX_CANDIDATES`` such
sets, so an accidental CRC16 match has a probability of at most 16 / 65536 even when the
internal checks are correlated. A track is changed only when exactly one content passes.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from itertools import chain, product

from .block_decode import DecodedBlock, get_active_checksum_mode, repair_block_header
from .constants import SECTORS_PER_TRACK
from .floppy_restore import (
    ADFW_BIT_REPAIR,
    DecodedSector,
    _decode_block_into_track,
    _decode_track_slot_reports,
    _decode_track_slot_reports_for_indices,
    _logical_bad_slot_indices,
    _raw_data_from_normalized_data,
    _slot_overlapping_block_numbers,
    decode_track_sectors,
    mfm_data_checksum,
)

ADFW_BIT_MAX_FLIPS = 3
ADFW_BIT_MAX_CANDIDATES = 16
ADFW_BIT_MAX_UNCERTAIN_FLIP_BITS = 32
ADFW_BIT_MAX_PATTERNS_PER_BLOCK = 256
ADFW_BIT_MAX_PATTERN_COMBINATIONS = 4_096

NO_BROKEN_BLOCK = "no block without a checksum-valid read"

_BLOCK_VALUE_SIZE = 65  # 64 data bytes + the VBS checksum byte


@dataclass(frozen=True)
class BitSolution:
    raw_track: bytes
    sectors: tuple[DecodedSector, ...]
    blocks: dict[int, DecodedBlock]
    changed_bits: int
    evaluated: int


@dataclass(frozen=True)
class _BrokenBlock:
    block_number: int
    template: DecodedBlock
    base: bytes
    free_bits: tuple[int, ...]
    flip_bits: tuple[int, ...]


def _block_value(block: DecodedBlock) -> bytes:
    return block.normalized_data + bytes([block.normalized_checksum])


def _valid_bit_indices(template: DecodedBlock) -> tuple[int, ...]:
    bit_width = 7 if template.needs_bit_shift_fix else 8
    return tuple(byte_index * 8 + bit for byte_index in range(_BLOCK_VALUE_SIZE) for bit in range(bit_width))


def _rebuild_block(template: DecodedBlock, value: bytes) -> DecodedBlock:
    rebuilt = replace(template, data=_raw_data_from_normalized_data(template, value[:64]))
    return repair_block_header(
        rebuilt,
        checksum=value[64],
        repair_actions=(*template.repair_actions, ADFW_BIT_REPAIR),
    )


def _normalized_uncertain_bits(block: DecodedBlock) -> tuple[int, ...]:
    """``uncertain_bits`` of a read in the normalized value domain (raw bit 0 is dropped for shifted blocks)."""
    if not block.needs_bit_shift_fix:
        return block.uncertain_bits
    return tuple(bit_index - 1 for bit_index in block.uncertain_bits if bit_index % 8)


def _flip_bit_candidates(
    template: DecodedBlock,
    reads: Sequence[DecodedBlock],
    *,
    excluded: set[int],
) -> tuple[int, ...]:
    """Bits that may be flipped: the uncertain bits of the reads when probing recorded any, else every bit."""
    uncertain: dict[int, None] = {}
    for read in (template, *reads):
        for bit_index in _normalized_uncertain_bits(read):
            if bit_index not in excluded:
                uncertain.setdefault(bit_index)
    if uncertain:
        return tuple(uncertain)[:ADFW_BIT_MAX_UNCERTAIN_FLIP_BITS]
    return tuple(bit_index for bit_index in _valid_bit_indices(template) if bit_index not in excluded)


def _flip(value: bytes, bit_indices: Sequence[int]) -> bytes:
    flipped = bytearray(value)
    for bit_index in bit_indices:
        flipped[bit_index // 8] ^= 1 << (bit_index % 8)
    return bytes(flipped)


def broken_blocks_for_slots(
    slot_indices: Sequence[int],
    *,
    selected_blocks: dict[int, DecodedBlock],
    candidate_blocks: dict[int, tuple[DecodedBlock, ...]],
) -> tuple[_BrokenBlock, ...] | str:
    """Blocks of the bad slots whose every read fails the VBS checksum."""
    broken: list[_BrokenBlock] = []
    block_numbers = sorted({number for slot in slot_indices for number in _slot_overlapping_block_numbers(slot)})
    for block_number in block_numbers:
        template = selected_blocks.get(block_number)
        if template is None:
            return f"block {block_number} missing"
        if template.normalized_checksum_matches:
            continue
        reads = tuple(
            block
            for block in (template, *candidate_blocks.get(block_number, ()))
            if block.needs_bit_shift_fix == template.needs_bit_shift_fix
        )
        if any(block.normalized_checksum_matches for block in reads):
            continue
        base = _block_value(template)
        valid_bits = _valid_bit_indices(template)
        values = {_block_value(block) for block in reads}
        free_bits = tuple(
            bit_index
            for bit_index in valid_bits
            if len({(value[bit_index // 8] >> (bit_index % 8)) & 1 for value in values}) > 1
        )
        flip_bits = _flip_bit_candidates(template, reads, excluded=set(free_bits))
        broken.append(
            _BrokenBlock(
                block_number=block_number,
                template=template,
                base=base,
                free_bits=free_bits,
                flip_bits=flip_bits,
            )
        )
    if not broken:
        return NO_BROKEN_BLOCK
    return tuple(broken)


def suspect_blocks_for_slot(
    slot_index: int,
    *,
    selected_blocks: dict[int, DecodedBlock],
) -> tuple[_BrokenBlock, ...]:
    """Selected blocks of a slot that pass the VBS checksum, each a suspect of a silent VBS error.

    A VBS-valid read can still carry wrong data (VBS 1.x CRC-8 misses many same-bit pairs),
    so the suspect's value is the selected read and its bits may be flipped (only the uncertain
    ones when probing recorded any).
    """
    suspects: list[_BrokenBlock] = []
    for block_number in _slot_overlapping_block_numbers(slot_index):
        template = selected_blocks.get(block_number)
        if template is None or not template.normalized_checksum_matches:
            continue
        suspects.append(
            _BrokenBlock(
                block_number=block_number,
                template=template,
                base=_block_value(template),
                free_bits=(),
                flip_bits=_flip_bit_candidates(template, (), excluded=set()),
            )
        )
    return tuple(suspects)


class _TrackSyndrome:
    """Packed residuals of the internal checks for chosen broken-block values; zero means they all pass.

    Internal checks are the data checksums of the bad sector slots and, for VBS 1.x, the CRC-8
    of every broken block. The ADF-W CRC16 is deliberately not part of it: it only verifies the
    candidates that the internal checks leave.
    """

    def __init__(
        self,
        raw_track: bytes,
        *,
        bad_slots: tuple[int, ...],
        broken: tuple[_BrokenBlock, ...],
        use_vbs_rows: bool,
    ) -> None:
        self.raw_track = raw_track
        self.bad_slots = bad_slots
        self.broken = broken
        self.use_vbs_rows = use_vbs_rows
        self.evaluated = 0

    def evaluate(self, values: Sequence[bytes]) -> int:
        self.evaluated += 1
        trial = bytearray(self.raw_track)
        blocks = [_rebuild_block(block.template, value) for block, value in zip(self.broken, values, strict=True)]
        for block in blocks:
            _decode_block_into_track(trial, block)
        syndrome = 0
        shift = 0
        for report in _decode_track_slot_reports_for_indices(bytes(trial), self.bad_slots).values():
            syndrome |= (mfm_data_checksum(report.payload) ^ (report.stored_data_checksum or 0)) << shift
            shift += 32
        if self.use_vbs_rows:
            for block in blocks:
                syndrome |= (block.normalized_computed_checksum_crc8 ^ block.normalized_checksum) << shift
                shift += 8
        return syndrome


def _track_bytes(sectors: Sequence[DecodedSector]) -> bytes | None:
    by_sector_nr = {sector.sector_nr: sector.payload for sector in sectors if 0 <= sector.sector_nr < SECTORS_PER_TRACK}
    if len(by_sector_nr) != SECTORS_PER_TRACK:
        return None
    return b"".join(by_sector_nr[sector_nr] for sector_nr in range(SECTORS_PER_TRACK))


class _Gf2Basis:
    """Incremental GF(2) basis of column vectors with the combination that produced each pivot."""

    def __init__(self) -> None:
        self._pivots: dict[int, tuple[int, int]] = {}
        self.kernel: list[int] = []

    def add(self, vector: int, combination: int) -> None:
        while vector:
            pivot = vector.bit_length() - 1
            existing = self._pivots.get(pivot)
            if existing is None:
                self._pivots[pivot] = (vector, combination)
                return
            vector ^= existing[0]
            combination ^= existing[1]
        self.kernel.append(combination)

    def solve(self, target: int) -> int | None:
        combination = 0
        while target:
            existing = self._pivots.get(target.bit_length() - 1)
            if existing is None:
                return None
            target ^= existing[0]
            combination ^= existing[1]
        return combination

    def reduce(self, vector: int) -> int:
        """Canonical remainder of ``vector`` modulo the span: no pivot bit stays set."""
        for pivot in sorted(self._pivots, reverse=True):
            if (vector >> pivot) & 1:
                vector ^= self._pivots[pivot][0]
        return vector


def _kernel_span(kernel: Sequence[int]) -> tuple[int, ...] | None:
    if 1 << len(kernel) > ADFW_BIT_MAX_CANDIDATES:
        return None
    span = [0]
    for vector in kernel:
        span.extend(value ^ vector for value in tuple(span))
    return tuple(span)


@dataclass(frozen=True)
class _Candidate:
    changed_bits: tuple[tuple[int, ...], ...]


class BitProblem:
    """Broken blocks of one track together with the measured response of the internal checks."""

    def __init__(
        self,
        raw_track: bytes,
        *,
        track_nr: int,
        bad_slots: tuple[int, ...],
        broken: tuple[_BrokenBlock, ...],
        target_crc16: int,
        track_crc16: Callable[[bytes], int],
    ) -> None:
        self.track_nr = track_nr
        self.target_crc16 = target_crc16
        self.track_crc16 = track_crc16
        self.syndrome = _TrackSyndrome(
            raw_track,
            bad_slots=bad_slots,
            broken=broken,
            use_vbs_rows=get_active_checksum_mode() == "crc8",
        )
        self.base_values = tuple(block.base for block in broken)
        self.base_syndrome = self.syndrome.evaluate(self.base_values)
        free_vars = [(position, bit) for position, block in enumerate(broken) for bit in block.free_bits]
        columns = _measure_columns(self.syndrome, self.base_values, self.base_syndrome, free_vars)
        # A bit that changes no checksum lies outside the sector data and does not change the payload.
        self.free_vars = [var for var, column in zip(free_vars, columns, strict=True) if column]
        self.basis = _Gf2Basis()
        for index, column in enumerate(column for column in columns if column):
            self.basis.add(column, 1 << index)
        self.kernel_span = _kernel_span(self.basis.kernel)
        self._flip_columns: list[dict[int, int]] | None = None

    @property
    def evaluated(self) -> int:
        return self.syndrome.evaluated

    def _flip_columns_by_block(self) -> list[dict[int, int]]:
        if self._flip_columns is None:
            self._flip_columns = []
            for position, block in enumerate(self.syndrome.broken):
                variables = [(position, bit) for bit in block.flip_bits]
                columns = _measure_columns(self.syndrome, self.base_values, self.base_syndrome, variables)
                self._flip_columns.append(
                    {bit: column for bit, column in zip(block.flip_bits, columns, strict=True) if column}
                )
        return self._flip_columns

    def candidates(self, max_flips: int) -> list[_Candidate] | None:
        """Every value set passing the internal checks with up to ``max_flips`` flips per block.

        ``None`` means more than ``ADFW_BIT_MAX_CANDIDATES`` exist: the checks do not isolate the track.
        """
        if self.kernel_span is None:
            return None
        flip_columns = self._flip_columns_by_block() if max_flips else [{} for _ in self.syndrome.broken]
        patterns_by_block = _flip_patterns_by_block(
            basis=self.basis,
            base_syndrome=self.base_syndrome,
            flip_columns_by_block=flip_columns,
            max_flips=max_flips,
        )
        if patterns_by_block is None:
            return None
        candidates: list[_Candidate] = []
        for chosen in product(*patterns_by_block):
            target = self.base_syndrome
            for position, bits in enumerate(chosen):
                for bit_index in bits:
                    target ^= flip_columns[position][bit_index]
            solution = self.basis.solve(target)
            if solution is None:
                continue
            for kernel_value in self.kernel_span:
                candidates.append(self._candidate(solution ^ kernel_value, chosen))
                if len(candidates) > ADFW_BIT_MAX_CANDIDATES:
                    return None
        return candidates

    def _candidate(self, free_mask: int, flips: Sequence[tuple[int, ...]]) -> _Candidate:
        changed_bits: list[list[int]] = [list(bits) for bits in flips]
        for index, (position, bit_index) in enumerate(self.free_vars):
            if (free_mask >> index) & 1:
                changed_bits[position].append(bit_index)
        return _Candidate(changed_bits=tuple(tuple(sorted(bits)) for bits in changed_bits))

    def verify(self, candidate: _Candidate) -> tuple[bytes, BitSolution] | None:
        values = [_flip(value, bits) for value, bits in zip(self.base_values, candidate.changed_bits, strict=True)]
        blocks = {
            block.block_number: _rebuild_block(block.template, value)
            for block, value in zip(self.syndrome.broken, values, strict=True)
        }
        if any(not block.normalized_checksum_matches for block in blocks.values()):
            return None
        trial = bytearray(self.syndrome.raw_track)
        for block in blocks.values():
            _decode_block_into_track(trial, block)
        raw = bytes(trial)
        reports = _decode_track_slot_reports(raw)
        if _logical_bad_slot_indices(reports) or any(report.track_nr != self.track_nr for report in reports):
            return None
        sectors = decode_track_sectors(raw, position_numbers=True)
        track_bytes = _track_bytes(sectors)
        if track_bytes is None or self.track_crc16(track_bytes) != self.target_crc16:
            return None
        return track_bytes, BitSolution(
            raw_track=raw,
            sectors=sectors,
            blocks=blocks,
            changed_bits=sum(len(bits) for bits in candidate.changed_bits),
            evaluated=self.evaluated,
        )


def solve_bit_problems(problems: Sequence[BitProblem]) -> BitSolution | str:
    """Escalate flips level by level; all problems share one candidate budget before CRC16 decides."""
    for max_flips in range(ADFW_BIT_MAX_FLIPS + 1):
        not_isolated = f"not isolated at {max_flips} flips"
        if max_flips:
            not_isolated = f"no CRC16 match up to {max_flips - 1} flips; {not_isolated}"
        candidates: list[tuple[BitProblem, _Candidate]] = []
        for problem in problems:
            found = problem.candidates(max_flips)
            if found is None:
                return not_isolated
            candidates.extend((problem, candidate) for candidate in found)
        if len(candidates) > ADFW_BIT_MAX_CANDIDATES:
            return not_isolated
        verified: dict[bytes, BitSolution] = {}
        for problem, candidate in candidates:
            result = problem.verify(candidate)
            if result is not None:
                verified.setdefault(result[0], result[1])
        if len(verified) > 1:
            return "ambiguous CRC16 match"
        if verified:
            return next(iter(verified.values()))
    return "no CRC16 match"


def solve_broken_blocks(
    raw_track: bytes,
    *,
    track_nr: int,
    bad_slots: tuple[int, ...],
    broken: tuple[_BrokenBlock, ...],
    target_crc16: int,
    track_crc16: Callable[[bytes], int],
) -> BitSolution | str:
    problem = BitProblem(
        raw_track,
        track_nr=track_nr,
        bad_slots=bad_slots,
        broken=broken,
        target_crc16=target_crc16,
        track_crc16=track_crc16,
    )
    return solve_bit_problems((problem,))


def _measure_columns(
    syndrome: _TrackSyndrome,
    base_values: tuple[bytes, ...],
    base_syndrome: int,
    variables: Sequence[tuple[int, int]],
) -> list[int]:
    columns: list[int] = []
    for position, bit_index in variables:
        values = list(base_values)
        values[position] = _flip(values[position], (bit_index,))
        columns.append(syndrome.evaluate(values) ^ base_syndrome)
    return columns


def _flip_patterns(
    keyed_bits: Sequence[tuple[int, int]],
    *,
    target: int,
    max_flips: int,
) -> list[tuple[int, ...]] | None:
    """Flip patterns of up to ``max_flips`` bits whose keys XOR to ``target`` (meet in the middle)."""
    singles: dict[int, list[int]] = {}
    for bit, key in keyed_bits:
        singles.setdefault(key, []).append(bit)
    generators = (
        _weight0_patterns(target),
        _weight1_patterns(singles, target),
        _weight2_patterns(keyed_bits, singles, target),
        _weight3_patterns(keyed_bits, target),
    )
    patterns: list[tuple[int, ...]] = []
    for pattern in chain.from_iterable(generators[: max_flips + 1]):
        patterns.append(pattern)
        if len(patterns) > ADFW_BIT_MAX_PATTERNS_PER_BLOCK:
            return None
    return patterns


def _weight0_patterns(target: int) -> Iterator[tuple[int, ...]]:
    if target == 0:
        yield ()


def _weight1_patterns(singles: dict[int, list[int]], target: int) -> Iterator[tuple[int, ...]]:
    for bit in singles.get(target, ()):
        yield (bit,)


def _weight2_patterns(
    keyed_bits: Sequence[tuple[int, int]],
    singles: dict[int, list[int]],
    target: int,
) -> Iterator[tuple[int, ...]]:
    for bit, key in keyed_bits:
        for other in singles.get(target ^ key, ()):
            if other > bit:
                yield (bit, other)


def _weight3_patterns(keyed_bits: Sequence[tuple[int, int]], target: int) -> Iterator[tuple[int, ...]]:
    pairs: dict[int, list[tuple[int, int]]] = {}
    for index, (first, first_key) in enumerate(keyed_bits):
        for second, second_key in keyed_bits[index + 1 :]:
            pairs.setdefault(first_key ^ second_key, []).append((first, second))
    for bit, key in keyed_bits:
        for first, second in pairs.get(target ^ key, ()):
            if bit < first:
                yield (bit, first, second)


def _flip_patterns_by_block(
    *,
    basis: _Gf2Basis,
    base_syndrome: int,
    flip_columns_by_block: Sequence[dict[int, int]],
    max_flips: int,
) -> list[list[tuple[int, ...]]] | None:
    """Per-block flip patterns consistent with the internal checks once the free bits absorb what they can.

    Effects are reduced modulo the span of the free-bit columns. Each block is filtered on the
    reduced rows that no other block's flips reach; the combination is checked in full later.
    """
    reduced_columns = [
        {bit: basis.reduce(column) for bit, column in columns.items()} for columns in flip_columns_by_block
    ]
    reach = []
    for columns in reduced_columns:
        mask = 0
        for column in columns.values():
            mask |= column
        reach.append(mask)
    reduced_base = basis.reduce(base_syndrome)

    patterns_by_block: list[list[tuple[int, ...]]] = []
    for position, columns in enumerate(reduced_columns):
        local_rows = reach[position]
        for other, mask in enumerate(reach):
            if other != position:
                local_rows &= ~mask
        keyed_bits = sorted((bit, column & local_rows) for bit, column in columns.items())
        patterns = _flip_patterns(keyed_bits, target=reduced_base & local_rows, max_flips=max_flips)
        if patterns is None:
            return None
        patterns_by_block.append(patterns)
    combination_count = 1
    for patterns in patterns_by_block:
        combination_count *= len(patterns)
    if combination_count > ADFW_BIT_MAX_PATTERN_COMBINATIONS:
        return None
    return patterns_by_block
