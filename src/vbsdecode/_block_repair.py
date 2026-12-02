from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import combinations, permutations, product
from math import prod

from . import constants
from .block_decode import DecodedBlock, repair_block_header

bit_vote_repair = "bit vote"
bit_vote_min_reads = 3


@dataclass(frozen=True)
class BlockRepairOptions:
    methods: frozenset[str] = frozenset(
        (
            "sync",
            "number",
            "bit-vote",
            "column-mix",
            "line-mix",
            "sparse-line-mix",
            "sparse-row-mix",
        )
    )
    max_sources: int = 3
    max_combinations: int = 512


def _repair_header_candidate(
    block: DecodedBlock,
    expected_number: int,
    expected_sync: int,
    methods: frozenset[str],
) -> DecodedBlock | None:
    if block.normalized_header_sync in (
        constants.TRACKSYNC,
        constants.BACKUPSYNC,
        constants.ERRORSYNC,
        constants.FIRSTBLOCKSYNC,
    ):
        return None
    if (
        block.normalized_header_is_expected
        and block.normalized_checksum_matches
        and block.normalized_block_number == expected_number
    ):
        return None
    fix_sync = not block.normalized_header_is_expected
    fix_number = block.normalized_block_number != expected_number
    if (fix_sync and "sync" not in methods) or (fix_number and "number" not in methods):
        return None
    if not fix_sync and not fix_number:
        return None
    actions = (*block.repair_actions, *(("sync",) if fix_sync else ()), *(("block number",) if fix_number else ()))
    repaired = repair_block_header(
        block,
        header_sync=expected_sync if fix_sync else None,
        block_number=expected_number if fix_number else None,
        repair_actions=actions,
    )
    if (
        repaired.normalized_header_is_expected
        and repaired.normalized_block_number == expected_number
        and repaired.normalized_data == block.normalized_data
        and repaired.normalized_checksum == block.normalized_checksum
        and repaired.normalized_checksum_matches
    ):
        return repaired
    return None


def frame_header_reference(
    blocks: Sequence[DecodedBlock],
    *,
    slots_per_frame: int,
    max_block_number: int,
) -> tuple[int, int, int] | None:
    references = []
    for slot, block in enumerate(blocks[:slots_per_frame]):
        number = block.normalized_block_number
        if (
            block.normalized_header_is_expected
            and block.normalized_checksum_matches
            and 0 <= number <= max_block_number
        ):
            rotation = (number - slot) % slots_per_frame
            base = number - ((slot + rotation) % slots_per_frame)
            references.append((base, rotation, block.normalized_header_sync))
    if len(references) < 2 or len(set(references)) != 1:
        return None
    return references[0]


def repair_frame_headers(
    blocks: Sequence[DecodedBlock],
    methods: frozenset[str],
    *,
    slots_per_frame: int,
    max_block_number: int,
) -> dict[int, DecodedBlock]:
    if not methods.intersection(("sync", "number")):
        return {}
    reference = frame_header_reference(blocks, slots_per_frame=slots_per_frame, max_block_number=max_block_number)
    if reference is None:
        return {}
    base, rotation, sync = reference
    repairs = {}
    for slot, block in enumerate(blocks[:slots_per_frame]):
        expected_number = base + ((slot + rotation) % slots_per_frame)
        if not 0 <= expected_number <= max_block_number:
            continue
        repaired = _repair_header_candidate(block, expected_number, sync, methods)
        if repaired is not None:
            repairs[slot] = repaired
    return repairs


def _bitwise_majority(values: Sequence[bytes], fallback: bytes) -> bytes:
    voted = bytearray(fallback)
    for index in range(len(fallback)):
        byte = 0
        for bit in range(8):
            ones = sum((value[index] >> bit) & 1 for value in values)
            zeros = len(values) - ones
            if ones > zeros or (ones == zeros and (fallback[index] >> bit) & 1):
                byte |= 1 << bit
        voted[index] = byte
    return bytes(voted)


def _raw_data_from_normalized_data(template: DecodedBlock, normalized_data: bytes) -> bytes:
    if not template.needs_bit_shift_fix:
        return normalized_data
    return bytes(value << 1 for value in normalized_data)


def vote_block(reads: Sequence[DecodedBlock], template: DecodedBlock) -> DecodedBlock | None:
    compatible = [read for read in reads if read.needs_bit_shift_fix == template.needs_bit_shift_fix]
    if len(compatible) < bit_vote_min_reads:
        return None
    voted_data = _bitwise_majority([read.normalized_data for read in compatible], template.normalized_data)
    if voted_data == template.normalized_data:
        return None
    voted_checksum = _bitwise_majority(
        [bytes([read.normalized_checksum]) for read in compatible],
        bytes([template.normalized_checksum]),
    )[0]
    voted = repair_block_header(
        replace(template, data=_raw_data_from_normalized_data(template, voted_data)),
        checksum=voted_checksum,
        repair_actions=(*template.repair_actions, bit_vote_repair),
    )
    return voted if voted.normalized_checksum_matches else None


def _mix_candidate_budget(method: str, sources: tuple[DecodedBlock, ...]) -> int:
    if method == "column-mix":
        return len(sources) ** 4 - len(sources)
    _base, rows, row_sources = _collect_differing_row_sources(sources)
    if method == "line-mix":
        return prod(len(entries) for entries in row_sources) - 1 if len(rows) <= 4 else 0
    return _sparse_line_diff_candidate_budget(row_sources, max_changed_rows=4)


def _bounded_mix_candidates(
    sources: tuple[DecodedBlock, ...],
    methods: frozenset[str],
    max_combinations: int,
) -> list[tuple[str, DecodedBlock]] | None:
    results = []
    work = 0
    for method in ("column-mix", "line-mix", "sparse-line-mix", "sparse-row-mix"):
        if method not in methods:
            continue
        groups = tuple(permutations(sources, 2)) if method == "sparse-row-mix" else (sources,)
        for group in groups:
            if _mix_candidate_budget(method, group) > max_combinations - work:
                return None
            if method == "column-mix":
                generated = _generate_field_splice_candidates(group)
            elif method == "line-mix":
                generated = _generate_line_diff_candidates(group)
            elif method == "sparse-line-mix":
                generated = _generate_sparse_line_diff_candidates(group, max_candidates=max_combinations - work)
            else:
                generated = _generate_sparse_row_mix_candidates(group)
            work += len(generated)
            if work > max_combinations:
                return None
            results.extend((method, candidate) for candidate in generated)
    return results


def repair_block_candidates(
    reads: Sequence[DecodedBlock],
    template: DecodedBlock,
    methods: frozenset[str],
    *,
    max_sources: int = 3,
    max_combinations: int = 512,
) -> tuple[DecodedBlock, tuple[str, ...]] | None:
    if template.normalized_checksum_matches:
        return None
    candidates: dict[bytes, tuple[DecodedBlock, list[str]]] = {}
    if "bit-vote" in methods:
        voted = vote_block(reads, template)
        if voted is not None:
            candidates[voted.normalized_data] = (voted, ["bit-vote"])
    mix_methods = methods.intersection(("column-mix", "line-mix", "sparse-line-mix", "sparse-row-mix"))
    if mix_methods:
        distinct = {}
        for read in (template, *reads):
            if read.needs_bit_shift_fix == template.needs_bit_shift_fix:
                distinct.setdefault((read.normalized_data, read.normalized_checksum), read)
        if len(distinct) > max_sources:
            return None
        sources = tuple(distinct.values())
        generated = _bounded_mix_candidates(sources, mix_methods, max_combinations)
        if generated is None:
            return None
        for method, candidate in generated:
            if not candidate.normalized_checksum_matches:
                continue
            if candidate.normalized_data not in candidates:
                candidates[candidate.normalized_data] = (candidate, [])
            supporting_methods = candidates[candidate.normalized_data][1]
            if method not in supporting_methods:
                supporting_methods.append(method)
            if len(candidates) > 1:
                return None
    if len(candidates) != 1:
        return None
    block, supporting_methods = next(iter(candidates.values()))
    methods_text = tuple(method.replace("-", " ") for method in supporting_methods)
    actions = tuple(dict.fromkeys((*template.repair_actions, *methods_text)))
    return replace(block, repair_actions=actions), tuple(supporting_methods)


block_data_bytes = 64
block_field_byte_indices = tuple(tuple(range(column, block_data_bytes, 4)) for column in range(4))
block_row_byte_indices = tuple(tuple(range(row, row + 4)) for row in range(0, block_data_bytes, 4))
sparse_row_mix_max_changed_rows = 4
sparse_line_diff_max_changed_rows = 4
sparse_line_diff_max_candidates = 100_000


def _generate_field_splice_candidates(
    sources: tuple[DecodedBlock, ...],
) -> tuple[DecodedBlock, ...]:
    """Generate all N^4 - N field-column splice combinations from N source blocks.

    Each of the 4 byte columns (stride-4 positions in the 64-byte block) is chosen
    independently from one of the N source blocks.  The N trivial combinations (all
    fields from the same source, identical to an existing candidate) are excluded.
    """
    n = len(sources)
    if n < 2:
        return ()
    template = sources[0]
    # Only splice sources with the same bit-shift normalization as the template.
    # Mixing would produce normalized byte values that overflow (> 255) when
    # reconstructed via _raw_data_from_normalized_data (value << 1).
    sources = tuple(s for s in sources if s.needs_bit_shift_fix == template.needs_bit_shift_fix)
    n = len(sources)
    if n < 2:
        return ()
    distinct_field_sources: list[tuple[DecodedBlock, ...]] = []
    for field_idx in range(4):
        seen_field_payloads: set[bytes] = set()
        field_sources: list[DecodedBlock] = []
        field_byte_indices = block_field_byte_indices[field_idx]
        for source in sources:
            field_payload = bytes(source.normalized_data[byte_pos] for byte_pos in field_byte_indices)
            if field_payload in seen_field_payloads:
                continue
            seen_field_payloads.add(field_payload)
            field_sources.append(source)
        distinct_field_sources.append(tuple(field_sources))

    results: list[DecodedBlock] = []
    seen_normalized_data: set[bytes] = set()
    for chosen_sources in product(*distinct_field_sources):
        if len({id(source) for source in chosen_sources}) == 1:
            continue  # all fields from same source — equals an existing candidate
        synthetic_data = bytearray(block_data_bytes)
        synthetic_distances = [0] * block_data_bytes
        for field_idx, src in enumerate(chosen_sources):
            for byte_pos in block_field_byte_indices[field_idx]:
                synthetic_data[byte_pos] = src.normalized_data[byte_pos]
                if src.data_distances:
                    synthetic_distances[byte_pos] = src.data_distances[byte_pos]
        normalized = bytes(synthetic_data)
        if normalized == template.normalized_data:
            continue  # no change vs. currently selected block
        if normalized in seen_normalized_data:
            continue
        seen_normalized_data.add(normalized)
        results.append(
            DecodedBlock(
                header_sync=template.header_sync,
                checksum=template.checksum,
                block_high=template.block_high,
                block_low=template.block_low,
                data=_raw_data_from_normalized_data(template, normalized),
            )
        )
    return tuple(results)


def _generate_sparse_row_mix_candidates(
    sources: tuple[DecodedBlock, ...],
    *,
    max_changed_rows: int = sparse_row_mix_max_changed_rows,
) -> tuple[DecodedBlock, ...]:
    if len(sources) != 2:
        return ()

    template = sources[0]
    alternate = sources[1]
    if alternate.needs_bit_shift_fix != template.needs_bit_shift_fix:
        return ()

    differing_row_indices = tuple(
        row_index
        for row_index, row_byte_indices in enumerate(block_row_byte_indices)
        if any(
            template.normalized_data[byte_pos] != alternate.normalized_data[byte_pos] for byte_pos in row_byte_indices
        )
    )
    if not differing_row_indices:
        return ()

    results: list[DecodedBlock] = []
    seen_normalized_data: set[bytes] = {template.normalized_data}
    max_subset_rows = min(max_changed_rows, len(differing_row_indices))
    for changed_row_count in range(1, max_subset_rows + 1):
        for row_subset in combinations(differing_row_indices, changed_row_count):
            synthetic_data = bytearray(template.normalized_data)
            for row_index in row_subset:
                for byte_pos in block_row_byte_indices[row_index]:
                    synthetic_data[byte_pos] = alternate.normalized_data[byte_pos]
            normalized = bytes(synthetic_data)
            if normalized in seen_normalized_data:
                continue
            seen_normalized_data.add(normalized)
            results.append(
                DecodedBlock(
                    header_sync=template.header_sync,
                    checksum=template.checksum,
                    block_high=template.block_high,
                    block_low=template.block_low,
                    data=_raw_data_from_normalized_data(template, normalized),
                )
            )
    return tuple(results)


def _collect_differing_row_sources(
    sources: tuple[DecodedBlock, ...],
) -> tuple[DecodedBlock | None, tuple[int, ...], tuple[tuple[DecodedBlock, ...], ...]]:
    if len(sources) < 2:
        return None, (), ()

    template = sources[0]
    sources = tuple(source for source in sources if source.needs_bit_shift_fix == template.needs_bit_shift_fix)
    if len(sources) < 2:
        return None, (), ()

    differing_row_indices: list[int] = []
    distinct_row_sources: list[tuple[DecodedBlock, ...]] = []
    for row_index, row_byte_indices in enumerate(block_row_byte_indices):
        seen_row_payloads: set[bytes] = set()
        row_sources: list[DecodedBlock] = []
        for source in sources:
            row_payload = bytes(source.normalized_data[byte_pos] for byte_pos in row_byte_indices)
            if row_payload in seen_row_payloads:
                continue
            seen_row_payloads.add(row_payload)
            row_sources.append(source)
        if len(row_sources) < 2:
            continue
        differing_row_indices.append(row_index)
        distinct_row_sources.append(tuple(row_sources))

    return template, tuple(differing_row_indices), tuple(distinct_row_sources)


def _sparse_line_diff_candidate_budget(
    distinct_row_sources: tuple[tuple[DecodedBlock, ...], ...],
    *,
    max_changed_rows: int,
) -> int:
    candidate_budget = 0
    max_rows = min(len(distinct_row_sources), max_changed_rows)
    for changed_count in range(1, max_rows + 1):
        for changed_indices in combinations(range(len(distinct_row_sources)), changed_count):
            combination_budget = 1
            for index in changed_indices:
                combination_budget *= len(distinct_row_sources[index]) - 1
            candidate_budget += combination_budget
    return candidate_budget


def _generate_sparse_line_diff_candidates(
    sources: tuple[DecodedBlock, ...],
    *,
    max_changed_rows: int = sparse_line_diff_max_changed_rows,
    max_candidates: int = sparse_line_diff_max_candidates,
) -> tuple[DecodedBlock, ...]:
    """Generate bounded row-mix candidates when many rows differ but few are likely wrong."""
    if max_changed_rows <= 0:
        return ()

    template, differing_row_indices, distinct_row_sources = _collect_differing_row_sources(sources)
    if template is None or not differing_row_indices:
        return ()

    if _sparse_line_diff_candidate_budget(distinct_row_sources, max_changed_rows=max_changed_rows) > max_candidates:
        return ()

    results: list[DecodedBlock] = []
    seen_normalized_data: set[bytes] = set()
    max_rows = min(len(differing_row_indices), max_changed_rows)
    for changed_count in range(1, max_rows + 1):
        for changed_indices in combinations(range(len(differing_row_indices)), changed_count):
            changed_row_sources = [distinct_row_sources[index][1:] for index in changed_indices]
            for chosen_sources in product(*changed_row_sources):
                synthetic_data = bytearray(template.normalized_data)
                for index, source in zip(changed_indices, chosen_sources, strict=True):
                    row_index = differing_row_indices[index]
                    for byte_pos in block_row_byte_indices[row_index]:
                        synthetic_data[byte_pos] = source.normalized_data[byte_pos]
                normalized = bytes(synthetic_data)
                if normalized == template.normalized_data:
                    continue
                if normalized in seen_normalized_data:
                    continue
                seen_normalized_data.add(normalized)
                results.append(
                    DecodedBlock(
                        header_sync=template.header_sync,
                        checksum=template.checksum,
                        block_high=template.block_high,
                        block_low=template.block_low,
                        data=_raw_data_from_normalized_data(template, normalized),
                    )
                )

    return tuple(results)


def _generate_line_diff_candidates(
    sources: tuple[DecodedBlock, ...],
    *,
    max_diff_rows: int = 4,
) -> tuple[DecodedBlock, ...]:
    """Generate synthetic blocks by permuting only rows that differ across sources."""
    if len(sources) < 2:
        return ()

    template = sources[0]
    sources = tuple(s for s in sources if s.needs_bit_shift_fix == template.needs_bit_shift_fix)
    if len(sources) < 2:
        return ()

    differing_row_indices = tuple(
        row_index
        for row_index, row_byte_indices in enumerate(block_row_byte_indices)
        if len({bytes(source.normalized_data[byte_pos] for byte_pos in row_byte_indices) for source in sources}) > 1
    )
    if not differing_row_indices or len(differing_row_indices) > max_diff_rows:
        return ()

    distinct_row_sources: list[tuple[DecodedBlock, ...]] = []
    for row_index in differing_row_indices:
        seen_row_payloads: set[bytes] = set()
        row_sources: list[DecodedBlock] = []
        row_byte_indices = block_row_byte_indices[row_index]
        for source in sources:
            row_payload = bytes(source.normalized_data[byte_pos] for byte_pos in row_byte_indices)
            if row_payload in seen_row_payloads:
                continue
            seen_row_payloads.add(row_payload)
            row_sources.append(source)
        distinct_row_sources.append(tuple(row_sources))

    results: list[DecodedBlock] = []
    seen_normalized_data: set[bytes] = set()
    for chosen_sources in product(*distinct_row_sources):
        synthetic_data = bytearray(template.normalized_data)
        for row_index, source in zip(differing_row_indices, chosen_sources, strict=True):
            for byte_pos in block_row_byte_indices[row_index]:
                synthetic_data[byte_pos] = source.normalized_data[byte_pos]
        normalized = bytes(synthetic_data)
        if normalized == template.normalized_data:
            continue
        if normalized in seen_normalized_data:
            continue
        seen_normalized_data.add(normalized)
        results.append(
            DecodedBlock(
                header_sync=template.header_sync,
                checksum=template.checksum,
                block_high=template.block_high,
                block_low=template.block_low,
                data=_raw_data_from_normalized_data(template, normalized),
            )
        )

    return tuple(results)
