from __future__ import annotations

import sys
import threading
from collections import Counter, defaultdict
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, field, replace
from itertools import combinations, product
from typing import Literal

from ._block_repair import _bitwise_majority as _bitwise_majority
from ._block_repair import _collect_differing_row_sources as _collect_differing_row_sources
from ._block_repair import _generate_field_splice_candidates as _generate_field_splice_candidates
from ._block_repair import _generate_line_diff_candidates as _generate_line_diff_candidates
from ._block_repair import _generate_sparse_line_diff_candidates as _generate_sparse_line_diff_candidates
from ._block_repair import _generate_sparse_row_mix_candidates as _generate_sparse_row_mix_candidates
from ._block_repair import _raw_data_from_normalized_data as _raw_data_from_normalized_data
from ._block_repair import _sparse_line_diff_candidate_budget as _sparse_line_diff_candidate_budget
from ._block_repair import vote_block
from .amigados_verify import verify_dos_sector
from .block_decode import DecodedBlock
from .console_colors import _progress_message
from .constants import BLOCKS_PER_TRACK, SECTOR_SIZE, SECTORS_PER_TRACK, SYNC
from .known_sector_repair import match_known_sector_payload
from .tables import load_tables

try:
    from ._mfm_accel import decode_block_into_track as _c_decode_block
    from ._mfm_accel import decode_sector_payload_fast as _c_decode_sector

    _HAS_ACCEL = True
except ImportError:
    _HAS_ACCEL = False
_FORCE_PYTHON_MFM = False
WORDS_PER_BLOCK = 64
BYTES_PER_BLOCK = WORDS_PER_BLOCK * 2
SELECTION_REPAIR_MAX_CANDIDATES_PER_BLOCK = 3
SELECTION_REPAIR_MAX_COMBINATIONS = 512
SELECTION_REPAIR_MAX_COMBINATIONS_FALLBACK = 4096
SELECTION_REPAIR_MAX_PASSES = 4
SELECTION_REPAIR_AUTO_EXPANDED_MAX_PASSES = 8
SPARSE_ROW_MIX_MAX_CHANGED_ROWS = 4
SPARSE_ROW_MIX_MAX_BLOCKS = 4
SPARSE_ROW_MIX_MAX_PAIR_COMBINATIONS = 2_000_000
SPARSE_LINE_DIFF_MAX_CHANGED_ROWS = 4
SPARSE_LINE_DIFF_MAX_CANDIDATES = 100_000
BlockSelectionMode = Literal["vbss", "vbs"]

REPAIR_BLOCK_SYNC = "sync"
REPAIR_BLOCK_NUMBER = "number"
REPAIR_BLOCK_GHOST = "ghost"
REPAIR_BLOCK_MISSING_SECTOR = "missing-sector"
REPAIR_BLOCK_COLUMN_MIX = "column-mix"
REPAIR_BLOCK_LINE_MIX = "line-mix"
REPAIR_BLOCK_SPARSE_LINE_MIX = "sparse-line-mix"
REPAIR_BLOCK_SPARSE_ROW_MIX = "sparse-row-mix"
REPAIR_BLOCK_KNOWN = "known"
REPAIR_BLOCK_BIT_VOTE = "bit-vote"
REPAIR_BLOCK_ADFW = "adf-w"
REPAIR_BLOCK_CHOICES = (
    REPAIR_BLOCK_SYNC,
    REPAIR_BLOCK_NUMBER,
    REPAIR_BLOCK_GHOST,
    REPAIR_BLOCK_MISSING_SECTOR,
    REPAIR_BLOCK_COLUMN_MIX,
    REPAIR_BLOCK_LINE_MIX,
    REPAIR_BLOCK_SPARSE_LINE_MIX,
    REPAIR_BLOCK_SPARSE_ROW_MIX,
    REPAIR_BLOCK_KNOWN,
    REPAIR_BLOCK_BIT_VOTE,
    REPAIR_BLOCK_ADFW,
)
REPAIR_BLOCK_MIX_CHOICES = (
    REPAIR_BLOCK_COLUMN_MIX,
    REPAIR_BLOCK_LINE_MIX,
    REPAIR_BLOCK_SPARSE_LINE_MIX,
    REPAIR_BLOCK_SPARSE_ROW_MIX,
)

# Repair-pass kind labels — surfaced in reports so the user can tell which repair
# layer touched a given sector.
REPAIR_KIND_NORMAL = "normal"
REPAIR_KIND_GHOST = "ghost"
REPAIR_KIND_MISSING_SECTOR = "missing-sector"
REPAIR_KIND_DESPERATE = "desperate"
REPAIR_KIND_DOS_CRC = "dos-crc"
REPAIR_KIND_SPARSE_ZERO = "sparse-zero"
REPAIR_KIND_BIT_VOTE = "bit-vote"
REPAIR_KIND_ADFW = "adf-w"
REPAIR_KIND_ADFW_BIT = "adf-w bit"
BIT_VOTE_REPAIR = "bit vote"
ADFW_BIT_REPAIR = "adf-w bit"
ADFW_BIT_CHANGE_INDEX = -2
BIT_VOTE_MIN_READS = 3
# changed_blocks index of a block replaced by its bit-vote block instead of an existing read
BIT_VOTE_CHANGE_INDEX = -1
_ZERO_SECTOR_PAYLOAD = bytes(512)


def normalize_repair_block_options(repair_blocks: Sequence[str] | None) -> frozenset[str]:
    if repair_blocks is None:
        return frozenset(REPAIR_BLOCK_CHOICES)
    return frozenset(
        choice
        for block in repair_blocks
        for choice in (REPAIR_BLOCK_MIX_CHOICES if block == "mix" else (block,))
        if choice in REPAIR_BLOCK_CHOICES
    )


# Byte positions for each of the 4 column fields in a 64-byte VBS block.
# Each VBS data row stores 4 bytes; field F contains byte at position F in
# every row, i.e. bytes F, F+4, F+8, ..., F+60  (stride = 4).
_FIELD_BYTE_INDICES: tuple[tuple[int, ...], ...] = tuple(tuple(range(col, WORDS_PER_BLOCK, 4)) for col in range(4))
_ROW_BYTE_INDICES: tuple[tuple[int, ...], ...] = tuple(
    tuple(range(row, row + 4)) for row in range(0, WORDS_PER_BLOCK, 4)
)
_REPAIR_THREAD_STATE = threading.local()
_THREAD_STATE_MISSING = object()
_ACTIVE_PARTIAL_SLOT_DECODE_CACHE: dict[tuple[tuple[int, ...], bytes], dict[int, DecodedSector]] | None = None
_BAD_SECTOR_MARKER = b"-=[BAD SECTOR]=-"
FOREIGN_TRACK_PASS_REASON = "block from another track pass"


def _get_active_partial_slot_decode_cache() -> dict[tuple[tuple[int, ...], bytes], dict[int, DecodedSector]] | None:
    cache = getattr(_REPAIR_THREAD_STATE, "partial_slot_decode_cache", _THREAD_STATE_MISSING)
    if cache is _THREAD_STATE_MISSING:
        return _ACTIVE_PARTIAL_SLOT_DECODE_CACHE
    return cache


def _get_partial_slot_decode_cache_state() -> object:
    return getattr(_REPAIR_THREAD_STATE, "partial_slot_decode_cache", _THREAD_STATE_MISSING)


def _set_active_partial_slot_decode_cache(
    cache: dict[tuple[tuple[int, ...], bytes], dict[int, DecodedSector]] | None,
) -> None:
    if cache is _THREAD_STATE_MISSING:
        if hasattr(_REPAIR_THREAD_STATE, "partial_slot_decode_cache"):
            delattr(_REPAIR_THREAD_STATE, "partial_slot_decode_cache")
        return
    _REPAIR_THREAD_STATE.partial_slot_decode_cache = cache


def bad_sector_marker_bytes(byte_count: int) -> bytes:
    repeats = (byte_count + len(_BAD_SECTOR_MARKER) - 1) // len(_BAD_SECTOR_MARKER)
    return (_BAD_SECTOR_MARKER * repeats)[:byte_count]


class _RepairProgressDisplay:
    """Inline tty progress for the floppy track repair loop.

    When a ``prefix`` is given, displays as a normal track-style line:
    ``{prefix} Repairing: █████░░░░░ 50%``
    Otherwise falls back to a simple inline message.
    """

    def __init__(self, total_work: int, *, prefix: str = "", stream=None, quiet: bool = False) -> None:
        self._stream = sys.stdout if stream is None else stream
        self._interactive = not quiet and bool(getattr(self._stream, "isatty", lambda: False)())
        self._total = max(1, total_work)
        self._done = 0
        self._line_length = 0
        self._prefix = prefix

    def _write(self, message: str) -> None:
        padded = message.ljust(self._line_length)
        self._stream.write(f"\r{padded}")
        self._stream.flush()
        self._line_length = max(self._line_length, len(message))

    def tick(self, slot_index: int) -> None:
        """Call once before each repair attempt unit (one slot × one configuration)."""
        if not self._interactive:
            return
        self._done += 1
        if self._prefix:
            message = _progress_message("Repairing", self._done, self._total, stream=self._stream)
            self._write(f"{self._prefix} {message}")
        else:
            self._write(_progress_message("Repairing track sectors", self._done, self._total, stream=self._stream))

    def close(self) -> None:
        if self._interactive and self._line_length:
            self._stream.write("\r" + " " * self._line_length + "\r")
            self._stream.flush()
        self._line_length = 0


@dataclass(frozen=True)
class DecodedSector:
    sector_nr: int
    track_nr: int
    payload: bytes
    checksum_ok: bool
    stored_data_checksum: int | None = None
    # The header checksum failed and its sector number disagreed with the slot position; the number
    # comes from the position given by the header-valid slots (see decode_track_sectors).
    position_inferred: bool = False


@dataclass(frozen=True)
class AssembledTrack:
    raw_track: bytes
    present_blocks: tuple[int, ...]
    missing_blocks: tuple[int, ...]
    repair_report: SelectionRepairReport | None = None
    selected_blocks: dict[int, DecodedBlock] | None = None
    candidate_blocks: dict[int, tuple[DecodedBlock, ...]] | None = None


@dataclass(frozen=True)
class SelectionRepairPass:
    slot_index: int
    candidate_block_numbers: tuple[int, ...]
    changed_blocks: tuple[tuple[int, int], ...]
    total_combinations: int
    tried_combinations: int
    bad_slots_before: int
    bad_slots_after: int
    kind: str = REPAIR_KIND_NORMAL


@dataclass(frozen=True)
class RepairBudget:
    max_candidates_per_block: int = SELECTION_REPAIR_MAX_CANDIDATES_PER_BLOCK
    max_combinations: int = SELECTION_REPAIR_MAX_COMBINATIONS
    max_passes: int = SELECTION_REPAIR_MAX_PASSES
    dos_crc_max_passes: int = 4


def _repair_budget_with_auto_expanded_passes(
    repair_budget: RepairBudget,
    *,
    initial_bad_count: int,
    current_bad_count: int,
) -> RepairBudget:
    if repair_budget.max_passes != SELECTION_REPAIR_MAX_PASSES:
        return repair_budget
    if current_bad_count <= 0 or current_bad_count >= initial_bad_count:
        return repair_budget
    return RepairBudget(
        max_candidates_per_block=repair_budget.max_candidates_per_block,
        max_combinations=repair_budget.max_combinations,
        max_passes=SELECTION_REPAIR_AUTO_EXPANDED_MAX_PASSES,
        dos_crc_max_passes=repair_budget.dos_crc_max_passes,
    )


@dataclass(frozen=True)
class SelectionRepairReport:
    applied_passes: tuple[SelectionRepairPass, ...]
    skipped_slots: tuple[tuple[int, int], ...]
    budget: RepairBudget = field(default_factory=RepairBudget)


@dataclass(frozen=True)
class _SelectionRepairCandidate:
    slot_index: int
    key: tuple[int, int, int]
    replacements: dict[int, DecodedBlock]
    changed_blocks: tuple[tuple[int, int], ...]
    total_combinations: int
    tried_combinations: int
    bad_slots_before: int
    bad_slots_after: int


@dataclass(frozen=True)
class ChecksumTrackVariant:
    raw_track: bytes
    sectors: tuple[DecodedSector, ...]
    changed_blocks: tuple[tuple[int, int], ...]
    changed_slot_indices: tuple[int, ...]


@dataclass(frozen=True)
class BlockSelectionInfo:
    mode: str
    eligible: bool
    selected: bool
    candidate_count: int
    candidate_rank: int | None
    selection_reason: str | None
    checksum_ok: bool
    checksum_kind: str
    checksum_distance: int
    header_distance: int
    average_data_distance: float
    plausibility_score: float


@dataclass(frozen=True)
class _TrackBlockSelection:
    candidate_blocks: dict[int, tuple[DecodedBlock, ...]]
    selected_blocks: dict[int, DecodedBlock]
    block_infos: tuple[BlockSelectionInfo, ...]


@dataclass(frozen=True)
class _TrackSlotRepairState:
    assembled: AssembledTrack
    slot_reports: tuple[DecodedSector, ...]
    bad_slots: list[int]


def block_candidate_score(block: DecodedBlock) -> tuple[int, int, int, float, float]:
    return (
        1 if block.normalized_checksum_matches else 0,
        -block.checksum.distance,
        -block.header_sync.distance,
        -block.average_data_distance,
        block.plausibility_score,
    )


def _payload_support_counts(
    entries: list[tuple[int, DecodedBlock]],
    observation_groups: Sequence[Hashable | None] | None,
) -> dict[bytes, int]:
    """Count distinct confirming source frames for each candidate payload.

    Repeated decodes of one source frame (jitter variants, overlapping windows,
    duplicated captures) share a group and confirm a payload once. Blocks without a
    known group (``None`` or index outside ``observation_groups``) never add a
    confirmation, so every payload has a support of at least 1 and selection without
    provenance keeps the plain score order.
    """
    groups_by_payload: dict[bytes, set[Hashable]] = {}
    for source_index, block in entries:
        groups = groups_by_payload.setdefault(block.normalized_data, set())
        if observation_groups is None or source_index >= len(observation_groups):
            continue
        group = observation_groups[source_index]
        if group is not None:
            groups.add(group)
    return {payload: max(1, len(groups)) for payload, groups in groups_by_payload.items()}


def _supported_candidate_key(
    block: DecodedBlock,
    support_counts: dict[bytes, int],
) -> tuple[int, int, int, int, float, float]:
    checksum_ok, *rest = block_candidate_score(block)
    return (checksum_ok, support_counts.get(block.normalized_data, 1), *rest)


def _validate_block_selection_mode(block_selection: BlockSelectionMode) -> None:
    if block_selection not in ("vbss", "vbs"):
        raise ValueError(f"unsupported block selection mode: {block_selection}")


def _eligible_track_block(block: DecodedBlock) -> bool:
    block_number = block.normalized_block_number
    return 0 <= block_number < BLOCKS_PER_TRACK and block.normalized_header_is_expected


def _make_block_selection_info(
    block: DecodedBlock,
    *,
    mode: BlockSelectionMode,
    eligible: bool,
    selected: bool,
    candidate_count: int = 0,
    candidate_rank: int | None = None,
    selection_reason: str | None = None,
) -> BlockSelectionInfo:
    if block.repair_actions:
        repair_reason = f"repair={', '.join(block.repair_actions)}"
        selection_reason = repair_reason if not selection_reason else f"{selection_reason}; {repair_reason}"
    return BlockSelectionInfo(
        mode=mode,
        eligible=eligible,
        selected=selected,
        candidate_count=candidate_count,
        candidate_rank=candidate_rank,
        selection_reason=selection_reason,
        checksum_ok=block.normalized_checksum_matches,
        checksum_kind=block.checksum_match_kind(normalized=True),
        checksum_distance=block.checksum.distance,
        header_distance=block.header_sync.distance,
        average_data_distance=block.average_data_distance,
        plausibility_score=block.plausibility_score,
    )


def _default_block_selection_info(block: DecodedBlock, *, foreign: bool = False) -> BlockSelectionInfo:
    if foreign:
        reason = FOREIGN_TRACK_PASS_REASON
    elif not block.normalized_header_is_expected:
        reason = "unexpected header sync"
    elif not (0 <= block.normalized_block_number < BLOCKS_PER_TRACK):
        reason = "block number out of range"
    else:
        reason = None
    return _make_block_selection_info(
        block,
        mode="vbss",
        eligible=False,
        selected=False,
        selection_reason=reason,
    )


def _build_track_block_selection(
    blocks: tuple[DecodedBlock, ...],
    *,
    block_selection: BlockSelectionMode = "vbss",
    include_block_infos: bool = False,
    observation_groups: Sequence[Hashable | None] | None = None,
    foreign_blocks: Sequence[bool] | None = None,
) -> _TrackBlockSelection:
    _validate_block_selection_mode(block_selection)

    block_infos: list[BlockSelectionInfo | None] | None = None
    if include_block_infos:
        block_infos = [None] * len(blocks)

    def is_foreign(index: int) -> bool:
        return foreign_blocks is not None and index < len(foreign_blocks) and bool(foreign_blocks[index])

    candidates: dict[int, list[tuple[int, DecodedBlock]]] = {}
    for index, block in enumerate(blocks):
        if not _eligible_track_block(block) or is_foreign(index):
            continue
        candidates.setdefault(block.normalized_block_number, []).append((index, block))

    candidate_blocks: dict[int, tuple[DecodedBlock, ...]] = {}
    selected_blocks: dict[int, DecodedBlock] = {}

    for block_number, entries in candidates.items():
        if block_selection == "vbss":
            support_counts = _payload_support_counts(entries, observation_groups)
            ordered_entries = sorted(
                entries,
                key=lambda item: _supported_candidate_key(item[1], support_counts),
                reverse=True,
            )
            candidate_blocks[block_number] = tuple(block for _, block in ordered_entries)
            selected_index = ordered_entries[0][0]
            selected_blocks[block_number] = ordered_entries[0][1]
            if block_infos is not None:
                for rank, (source_index, block) in enumerate(ordered_entries, start=1):
                    block_infos[source_index] = _make_block_selection_info(
                        block,
                        mode=block_selection,
                        eligible=True,
                        selected=source_index == selected_index,
                        candidate_count=len(ordered_entries),
                        candidate_rank=rank,
                        selection_reason="best score" if source_index == selected_index else "lower score",
                    )
            continue

        ordered_entries = list(entries)
        candidate_blocks[block_number] = tuple(block for _, block in ordered_entries)
        first_valid_index: int | None = None
        for source_index, block in ordered_entries:
            if block.normalized_checksum_matches:
                first_valid_index = source_index
                selected_blocks[block_number] = block
                break
        if block_infos is not None:
            for rank, (source_index, block) in enumerate(ordered_entries, start=1):
                if source_index == first_valid_index:
                    reason = "first checksum-valid read"
                elif block.normalized_checksum_matches:
                    reason = "later duplicate"
                else:
                    reason = "checksum mismatch"
                block_infos[source_index] = _make_block_selection_info(
                    block,
                    mode=block_selection,
                    eligible=True,
                    selected=source_index == first_valid_index,
                    candidate_count=len(ordered_entries),
                    candidate_rank=rank,
                    selection_reason=reason,
                )

    return _TrackBlockSelection(
        candidate_blocks={block_number: tuple(entries) for block_number, entries in candidate_blocks.items()},
        selected_blocks=selected_blocks,
        block_infos=()
        if block_infos is None
        else tuple(
            info if info is not None else _default_block_selection_info(block, foreign=is_foreign(index))
            for index, (info, block) in enumerate(zip(block_infos, blocks, strict=True))
        ),
    )


def bit_vote_blocks(
    blocks: tuple[DecodedBlock, ...],
    selected_blocks: dict[int, DecodedBlock],
    observation_groups: Sequence[Hashable | None],
    *,
    foreign_blocks: Sequence[bool] | None = None,
) -> dict[int, DecodedBlock]:
    """Build one bit-vote block per block number from independent reads.

    Each confirmation group (source frame of the same track pass) contributes one read;
    blocks without a group and foreign blocks do not vote. A block number needs at least
    ``BIT_VOTE_MIN_READS`` independent reads. The payload and the stored VBS checksum are
    voted bit by bit (ties keep the selected block's bit), and the voted block is kept
    only when its VBS checksum matches and its payload differs from the selected block.
    """
    reads_by_block: dict[int, dict[Hashable, DecodedBlock]] = {}
    for index, block in enumerate(blocks):
        group = observation_groups[index] if index < len(observation_groups) else None
        if group is None or (foreign_blocks is not None and index < len(foreign_blocks) and foreign_blocks[index]):
            continue
        if not _eligible_track_block(block):
            continue
        reads_by_block.setdefault(block.normalized_block_number, {}).setdefault(group, block)

    voted_blocks: dict[int, DecodedBlock] = {}
    for block_number, reads_by_group in reads_by_block.items():
        template = selected_blocks.get(block_number)
        if template is None:
            continue
        voted = vote_block(tuple(reads_by_group.values()), template)
        if voted is not None:
            voted_blocks[block_number] = voted
    return voted_blocks


def _merge_extra_candidate_blocks(
    candidate_blocks: dict[int, tuple[DecodedBlock, ...]],
    extra_candidate_blocks: tuple[DecodedBlock, ...],
) -> dict[int, tuple[DecodedBlock, ...]]:
    if not extra_candidate_blocks:
        return candidate_blocks

    merged = {block_number: list(entries) for block_number, entries in candidate_blocks.items()}
    seen = {
        block_number: {(block.normalized_block_number, block.normalized_data) for block in entries}
        for block_number, entries in candidate_blocks.items()
    }
    for block in extra_candidate_blocks:
        block_number = block.normalized_block_number
        if not 0 <= block_number < BLOCKS_PER_TRACK:
            continue
        key = (block_number, block.normalized_data)
        if key in seen.setdefault(block_number, set()):
            continue
        seen[block_number].add(key)
        merged.setdefault(block_number, []).append(block)
    return {block_number: tuple(entries) for block_number, entries in merged.items()}


def describe_track_block_selection(
    blocks: tuple[DecodedBlock, ...],
    *,
    block_selection: BlockSelectionMode = "vbss",
    observation_groups: Sequence[Hashable | None] | None = None,
    foreign_blocks: Sequence[bool] | None = None,
) -> tuple[BlockSelectionInfo, ...]:
    return _build_track_block_selection(
        blocks,
        block_selection=block_selection,
        include_block_infos=True,
        observation_groups=observation_groups,
        foreign_blocks=foreign_blocks,
    ).block_infos


def collect_track_block_candidates(
    blocks: tuple[DecodedBlock, ...],
    *,
    block_selection: BlockSelectionMode = "vbss",
    observation_groups: Sequence[Hashable | None] | None = None,
    foreign_blocks: Sequence[bool] | None = None,
) -> dict[int, tuple[DecodedBlock, ...]]:
    return _build_track_block_selection(
        blocks,
        block_selection=block_selection,
        observation_groups=observation_groups,
        foreign_blocks=foreign_blocks,
    ).candidate_blocks


def _iter_repair_choice_indices(candidate_lists: tuple[tuple[DecodedBlock, ...], ...]):
    if not candidate_lists:
        return

    index_ranges = [range(len(entries)) for entries in candidate_lists]
    by_changed_count: dict[int, list[tuple[int, ...]]] = defaultdict(list)
    for choice_indices in product(*index_ranges):
        changed_count = sum(1 for choice_index in choice_indices if choice_index != 0)
        if changed_count == 0:
            continue
        by_changed_count[changed_count].append(choice_indices)

    for changed_count in range(1, len(candidate_lists) + 1):
        ranked = sorted(
            by_changed_count.get(changed_count, ()),
            key=lambda choice_indices: (sum(choice_indices), choice_indices),
        )
        for choice_indices in ranked:
            yield choice_indices


def _iter_single_block_repair_choice_indices(candidate_lists: tuple[tuple[DecodedBlock, ...], ...]):
    for block_index, entries in enumerate(candidate_lists):
        for choice_index in range(1, len(entries)):
            choice_indices = [0] * len(candidate_lists)
            choice_indices[block_index] = choice_index
            yield tuple(choice_indices)


def _iter_bounded_repair_choice_indices(
    candidate_lists: tuple[tuple[DecodedBlock, ...], ...],
    *,
    combination_count: int,
    repair_budget: RepairBudget,
):
    if combination_count > repair_budget.max_combinations:
        return _iter_single_block_repair_choice_indices(candidate_lists)
    return _iter_repair_choice_indices(candidate_lists)


def select_best_track_blocks(
    blocks: tuple[DecodedBlock, ...],
    *,
    block_selection: BlockSelectionMode = "vbss",
    observation_groups: Sequence[Hashable | None] | None = None,
    foreign_blocks: Sequence[bool] | None = None,
) -> tuple[DecodedBlock, ...]:
    selected_blocks = _build_track_block_selection(
        blocks,
        block_selection=block_selection,
        observation_groups=observation_groups,
        foreign_blocks=foreign_blocks,
    ).selected_blocks
    return tuple(selected_blocks[index] for index in sorted(selected_blocks))


def build_decodetab() -> bytes:
    table = bytearray(65536)
    for value in range(65536):
        # Odd bit positions carry MFM data bits directly (0x55); even positions contribute
        # the paired clock bits after the right-shift/0xAA mask used by the legacy decoder.
        table[value] = ((value >> 7) & 0xAA) | (value & 0x55)
    return bytes(table)


def load_floppyencode_words() -> tuple[int, ...]:
    data = load_tables()["floppyencode"]
    return tuple(int.from_bytes(data[index : index + 2], "big") for index in range(0, len(data), 2))


FLOPPYENCODE_WORDS = load_floppyencode_words()


def set_force_python_mfm(enabled: bool) -> bool:
    global _FORCE_PYTHON_MFM
    previous = _FORCE_PYTHON_MFM
    _FORCE_PYTHON_MFM = enabled
    return previous


def using_native_mfm_decoder() -> bool:
    return _HAS_ACCEL and not _FORCE_PYTHON_MFM


def active_mfm_decoder_label() -> str:
    return "Cython" if using_native_mfm_decoder() else "Python"


def _decode_block_into_track(raw_track: bytearray, block: DecodedBlock) -> bool:
    block_number = block.normalized_block_number
    encoded_bytes = block.normalized_data

    if using_native_mfm_decoder():
        return _c_decode_block(raw_track, encoded_bytes, block_number)

    if block_number < 0 or block_number >= BLOCKS_PER_TRACK:
        return False

    offset = block_number * BYTES_PER_BLOCK
    # previous_word must be a valid MFM context (all bits set except optionally bit 15).
    # Reading raw_track[offset:offset+2] is wrong here: the previous block's post-loop
    # step wrote (checksum << 1) & 0xFFFF there, which can be 0x0000 and would zero
    # the data bits of the first encoded word.  0xFFFF is always a safe starting point
    # because clock bits (odd positions) are masked out by & 0x55555555 during sector
    # decode and therefore do not affect the payload.
    previous_word = 0xFFFF
    if len(encoded_bytes) != WORDS_PER_BLOCK:
        raise ValueError(f"expected 64 encoded bytes, got {len(encoded_bytes)}")

    for index, encoded_byte in enumerate(encoded_bytes):
        decoded_mask = FLOPPYENCODE_WORDS[encoded_byte]
        word = previous_word & decoded_mask
        word_offset = offset + index * 2
        raw_track[word_offset : word_offset + 2] = word.to_bytes(2, "big")
        previous_word = 0x7FFF if (encoded_byte & 0x01) else 0xFFFF

    return True


def _assemble_selected_track_blocks(selected_blocks: dict[int, DecodedBlock]) -> AssembledTrack:
    track_size = BLOCKS_PER_TRACK * BYTES_PER_BLOCK + 4
    raw_track = bytearray(b"\xff" * track_size)
    present: set[int] = set()

    for _, block in sorted(selected_blocks.items()):
        if _decode_block_into_track(raw_track, block):
            present.add(block.normalized_block_number)

    missing = tuple(index for index in range(BLOCKS_PER_TRACK) if index not in present)
    return AssembledTrack(raw_track=bytes(raw_track), present_blocks=tuple(sorted(present)), missing_blocks=missing)


def _decode_track_slot_reports(raw_track: bytes) -> tuple[DecodedSector, ...]:
    track_with_sync = inject_sector_sync_words(raw_track)
    return tuple(
        decode_sector_payload(track_with_sync[start : start + SECTOR_SIZE])
        for start in range(0, SECTORS_PER_TRACK * SECTOR_SIZE, SECTOR_SIZE)
    )


def _decode_track_slot_reports_for_indices(
    raw_track: bytes,
    slot_indices: tuple[int, ...],
) -> dict[int, DecodedSector]:
    if not slot_indices:
        return {}
    track_with_sync = inject_sector_sync_words(raw_track)
    return {
        slot_index: decode_sector_payload(track_with_sync[slot_index * SECTOR_SIZE : (slot_index + 1) * SECTOR_SIZE])
        for slot_index in slot_indices
    }


def _partial_slot_decode_cache_key(
    raw_track: bytes,
    slot_indices: tuple[int, ...],
) -> tuple[tuple[int, ...], bytes]:
    return (
        slot_indices,
        b"".join(raw_track[slot_index * SECTOR_SIZE : (slot_index + 1) * SECTOR_SIZE] for slot_index in slot_indices),
    )


def _profiled_decode_block_into_track(raw_track: bytearray, block: DecodedBlock) -> bool:
    return _decode_block_into_track(raw_track, block)


def _profiled_decode_track_slot_reports(raw_track: bytes) -> tuple[DecodedSector, ...]:
    return _decode_track_slot_reports(raw_track)


def _profiled_decode_track_slot_reports_for_indices(
    raw_track: bytes,
    slot_indices: tuple[int, ...],
) -> dict[int, DecodedSector]:
    active_partial_slot_decode_cache = _get_active_partial_slot_decode_cache()
    cache_key: tuple[tuple[int, ...], bytes] | None = None
    if active_partial_slot_decode_cache is not None:
        cache_key = _partial_slot_decode_cache_key(raw_track, slot_indices)
        cached = active_partial_slot_decode_cache.get(cache_key)
        if cached is not None:
            return cached

    result = _decode_track_slot_reports_for_indices(raw_track, slot_indices)

    if active_partial_slot_decode_cache is not None and cache_key is not None:
        active_partial_slot_decode_cache[cache_key] = result
    return result


def _block_overlapping_slot_indices(block_number: int) -> tuple[int, ...]:
    start = block_number * BYTES_PER_BLOCK
    stop = start + BYTES_PER_BLOCK
    first_slot = start // SECTOR_SIZE
    last_slot = min(SECTORS_PER_TRACK - 1, (stop - 1) // SECTOR_SIZE)
    return tuple(range(first_slot, last_slot + 1))


def _slot_indices_overlapping_blocks(block_numbers: tuple[int, ...]) -> tuple[int, ...]:
    slot_indices: set[int] = set()
    for block_number in block_numbers:
        slot_indices.update(_block_overlapping_slot_indices(block_number))
    return tuple(sorted(slot_indices))


def _logical_bad_slot_indices(slot_reports: tuple[DecodedSector, ...]) -> tuple[int, ...]:
    expected_track_nr: int | None = None
    valid_track_nrs = [
        sector.track_nr
        for sector in slot_reports
        if sector.checksum_ok and 0 <= sector.sector_nr < SECTORS_PER_TRACK and 0 <= sector.track_nr < 160
    ]
    if valid_track_nrs:
        expected_track_nr = Counter(valid_track_nrs).most_common(1)[0][0]

    sector_counts = Counter(
        sector.sector_nr
        for sector in slot_reports
        if sector.checksum_ok
        and 0 <= sector.sector_nr < SECTORS_PER_TRACK
        and 0 <= sector.track_nr < 160
        and (expected_track_nr is None or sector.track_nr == expected_track_nr)
    )

    return tuple(
        slot_index
        for slot_index, sector in enumerate(slot_reports)
        if (
            not sector.checksum_ok
            or not 0 <= sector.sector_nr < SECTORS_PER_TRACK
            or not 0 <= sector.track_nr < 160
            or (expected_track_nr is not None and sector.track_nr != expected_track_nr)
            or sector_counts[sector.sector_nr] != 1
        )
    )


def _apply_updated_slot_reports(
    base_slot_reports: tuple[DecodedSector, ...],
    updated_slot_reports: dict[int, DecodedSector],
) -> tuple[DecodedSector, ...]:
    trial_slot_reports = list(base_slot_reports)
    for slot_index, sector in updated_slot_reports.items():
        trial_slot_reports[slot_index] = sector
    return tuple(trial_slot_reports)


def _bad_slot_count_after_updates(
    base_slot_reports: tuple[DecodedSector, ...],
    updated_slot_reports: dict[int, DecodedSector],
) -> int:
    return len(_logical_bad_slot_indices(_apply_updated_slot_reports(base_slot_reports, updated_slot_reports)))


def _trial_breaks_good_slot(
    base_slot_reports: tuple[DecodedSector, ...],
    updated_slot_reports: dict[int, DecodedSector],
) -> bool:
    base_bad_slots = set(_logical_bad_slot_indices(base_slot_reports))
    trial_bad_slots = set(
        _logical_bad_slot_indices(_apply_updated_slot_reports(base_slot_reports, updated_slot_reports))
    )
    return any(slot_index not in base_bad_slots for slot_index in trial_bad_slots)


def _lacks_block_level_repair_evidence(
    selected_blocks: dict[int, DecodedBlock],
    replacements: dict[int, DecodedBlock],
) -> bool:
    ambiguous_valid_swap = False
    improved_valid_swap = False
    for block_number, chosen in replacements.items():
        current = selected_blocks.get(block_number)
        if current is None or chosen is current:
            continue
        if not current.normalized_checksum_matches or not chosen.normalized_checksum_matches:
            continue
        current_score = block_candidate_score(current)
        chosen_score = block_candidate_score(chosen)
        if chosen_score > current_score:
            improved_valid_swap = True
        else:
            ambiguous_valid_swap = True
    return ambiguous_valid_swap and not improved_valid_swap


def _slot_overlapping_block_numbers(slot_index: int) -> tuple[int, ...]:
    start = slot_index * SECTOR_SIZE
    stop = start + SECTOR_SIZE
    first_block = start // BYTES_PER_BLOCK
    last_block = min(BLOCKS_PER_TRACK - 1, (stop - 1) // BYTES_PER_BLOCK)
    return tuple(range(first_block, last_block + 1))


def _distinct_repair_candidates_for_block(
    current: DecodedBlock,
    entries: tuple[DecodedBlock, ...],
    *,
    max_candidates_per_block: int,
) -> tuple[DecodedBlock, ...]:
    if entries and entries[0] is not current:
        entries = (current,) + tuple(block for block in entries if block is not current)
    seen_data: set[bytes] = set()
    deduped: list[DecodedBlock] = []
    for block in entries:
        data = block.normalized_data
        if data not in seen_data:
            seen_data.add(data)
            deduped.append(block)
            if len(deduped) == max_candidates_per_block:
                break
    return tuple(deduped)


def _repair_candidates_for_block(
    current: DecodedBlock,
    entries: tuple[DecodedBlock, ...],
    *,
    max_candidates_per_block: int,
) -> tuple[DecodedBlock, ...]:
    deduped = _distinct_repair_candidates_for_block(
        current,
        entries,
        max_candidates_per_block=max_candidates_per_block,
    )
    if len(deduped) <= 1:
        return ()
    return deduped


def _normal_repair_candidates_for_block(
    current: DecodedBlock,
    entries: tuple[DecodedBlock, ...],
    *,
    max_candidates_per_block: int,
) -> tuple[DecodedBlock, ...]:
    # A replacement without a valid VBS checksum has no evidence beyond the 16-bit sector
    # checksum, which accepts wrong data on heavily damaged captures.
    valid_entries = tuple(block for block in entries if block is current or block.normalized_checksum_matches)
    return _repair_candidates_for_block(
        current,
        valid_entries,
        max_candidates_per_block=max_candidates_per_block,
    )


def _effective_normal_repair_budget(
    repair_budget: RepairBudget,
    combination_count: int,
) -> RepairBudget:
    if repair_budget.max_combinations != SELECTION_REPAIR_MAX_COMBINATIONS:
        return repair_budget
    if combination_count <= repair_budget.max_combinations:
        return repair_budget
    if combination_count > SELECTION_REPAIR_MAX_COMBINATIONS_FALLBACK:
        return repair_budget
    return replace(repair_budget, max_combinations=SELECTION_REPAIR_MAX_COMBINATIONS_FALLBACK)


def _collect_repair_choices_for_slot(
    slot_index: int,
    selected_blocks: dict[int, DecodedBlock],
    candidate_blocks: dict[int, tuple[DecodedBlock, ...]],
    *,
    repair_budget: RepairBudget,
) -> tuple[list[int], list[tuple[DecodedBlock, ...]], int]:
    block_numbers: list[int] = []
    candidate_lists: list[tuple[DecodedBlock, ...]] = []
    combination_count = 1

    for block_number in _slot_overlapping_block_numbers(slot_index):
        current = selected_blocks.get(block_number)
        if current is None:
            continue
        entries = _repair_candidates_for_block(
            current,
            candidate_blocks.get(block_number, ()),
            max_candidates_per_block=repair_budget.max_candidates_per_block,
        )
        if not entries:
            continue
        block_numbers.append(block_number)
        candidate_lists.append(entries)
        combination_count *= len(entries)
        if combination_count > repair_budget.max_combinations:
            return [], [], combination_count

    return block_numbers, candidate_lists, combination_count


def _ambiguity_candidates_for_block(
    current: DecodedBlock,
    entries: tuple[DecodedBlock, ...],
    *,
    max_candidates_per_block: int,
    min_alternative_observations: int,
) -> tuple[DecodedBlock, ...]:
    payload_counts = Counter(block.normalized_data for block in entries)
    filtered_entries = tuple(
        block
        for block in entries
        if block is current or payload_counts[block.normalized_data] >= min_alternative_observations
    )
    return _repair_candidates_for_block(
        current,
        filtered_entries,
        max_candidates_per_block=max_candidates_per_block,
    )


def _find_repair_for_bad_slot(
    *,
    slot_index: int,
    slot_reports: tuple[DecodedSector, ...],
    selected_blocks: dict[int, DecodedBlock],
    candidate_blocks: dict[int, tuple[DecodedBlock, ...]],
    base_raw_track: bytes,
    repair_budget: RepairBudget,
) -> _SelectionRepairCandidate | None:
    base_bad_slots = sum(1 for sector in slot_reports if not sector.checksum_ok)
    effective_budget = repair_budget
    block_numbers: list[int] = []
    candidate_lists: list[tuple[DecodedBlock, ...]] = []
    combination_count = 1

    for block_number in _slot_overlapping_block_numbers(slot_index):
        current = selected_blocks.get(block_number)
        if current is None:
            continue
        source_entries = candidate_blocks.get(block_number, ())
        entries = _normal_repair_candidates_for_block(
            current,
            source_entries,
            max_candidates_per_block=repair_budget.max_candidates_per_block,
        )
        if not entries:
            continue
        block_numbers.append(block_number)
        candidate_lists.append(entries)
        combination_count *= len(entries)
        effective_budget = _effective_normal_repair_budget(repair_budget, combination_count)

    if not block_numbers or combination_count <= 1:
        return None

    best: _SelectionRepairCandidate | None = None
    tried_combinations = 0
    choice_iter = _iter_bounded_repair_choice_indices(
        tuple(candidate_lists),
        combination_count=combination_count,
        repair_budget=effective_budget,
    )
    for choice_indices in choice_iter:
        tried_combinations += 1
        if tried_combinations > effective_budget.max_combinations:
            break

        trial_raw_track = bytearray(base_raw_track)
        replacements: dict[int, DecodedBlock] = {}
        changed_blocks = 0
        rank_penalty = 0
        changed_block_entries: list[tuple[int, int]] = []
        changed_block_numbers: list[int] = []
        for block_number, entries, choice_index in zip(block_numbers, candidate_lists, choice_indices, strict=True):
            rank_penalty += choice_index
            chosen = entries[choice_index]
            replacements[block_number] = chosen
            if chosen is not selected_blocks[block_number]:
                changed_blocks += 1
                changed_block_entries.append((block_number, choice_index))
                changed_block_numbers.append(block_number)
                _profiled_decode_block_into_track(trial_raw_track, chosen)

        if not changed_block_numbers:
            continue

        trial_slot_reports = _profiled_decode_track_slot_reports_for_indices(
            bytes(trial_raw_track),
            _slot_indices_overlapping_blocks(tuple(changed_block_numbers)),
        )
        if _trial_changes_good_slot(slot_reports, trial_slot_reports):
            continue
        trial_bad_slots = _bad_slot_count_after_updates(slot_reports, trial_slot_reports)
        target_fixed = trial_slot_reports[slot_index].checksum_ok
        if trial_bad_slots > base_bad_slots:
            continue
        if trial_bad_slots == base_bad_slots and not target_fixed:
            continue

        key = (trial_bad_slots, rank_penalty, changed_blocks)
        candidate = _SelectionRepairCandidate(
            slot_index=slot_index,
            key=key,
            replacements=replacements,
            changed_blocks=tuple(changed_block_entries),
            total_combinations=combination_count - 1,
            tried_combinations=tried_combinations,
            bad_slots_before=base_bad_slots,
            bad_slots_after=trial_bad_slots,
        )
        if trial_bad_slots == 0:
            return candidate
        if best is None or candidate.key < best.key:
            best = candidate

    return best


def _unique_sector_report(
    slot_reports: tuple[DecodedSector, ...],
    sector_nr: int,
) -> DecodedSector | None:
    matches = tuple(sector for sector in slot_reports if sector.sector_nr == sector_nr)
    return matches[0] if len(matches) == 1 else None


def _is_checksum_valid_zero_sector(sector: DecodedSector) -> bool:
    return (
        sector.checksum_ok
        and sector.payload == _ZERO_SECTOR_PAYLOAD
        and sector.stored_data_checksum == mfm_data_checksum(_ZERO_SECTOR_PAYLOAD)
    )


def _find_sparse_zero_repair_for_slot(  # noqa: C901
    *,
    slot_index: int,
    slot_reports: tuple[DecodedSector, ...],
    selected_blocks: dict[int, DecodedBlock],
    candidate_blocks: dict[int, tuple[DecodedBlock, ...]],
    base_raw_track: bytes,
    repair_budget: RepairBudget,
) -> _SelectionRepairCandidate | None:
    target = slot_reports[slot_index]
    if not target.checksum_ok or not (0 <= target.sector_nr < SECTORS_PER_TRACK):
        return None
    if slot_index in _logical_bad_slot_indices(slot_reports):
        return None
    match = match_known_sector_payload(target.payload)
    if (
        match is None
        or match.pattern != "constant"
        or match.payload != _ZERO_SECTOR_PAYLOAD
        or match.changed_byte_count == 0
        or target.stored_data_checksum != mfm_data_checksum(_ZERO_SECTOR_PAYLOAD)
    ):
        return None

    neighbor_reports = (
        _unique_sector_report(slot_reports, target.sector_nr - 1),
        _unique_sector_report(slot_reports, target.sector_nr + 1),
    )
    if (
        target.sector_nr <= 0
        or target.sector_nr >= SECTORS_PER_TRACK - 1
        or any(neighbor is None or not _is_checksum_valid_zero_sector(neighbor) for neighbor in neighbor_reports)
    ):
        return None

    block_numbers: list[int] = []
    candidate_lists: list[tuple[DecodedBlock, ...]] = []
    combination_count = 1
    effective_budget = repair_budget
    for block_number in _slot_overlapping_block_numbers(slot_index):
        current = selected_blocks.get(block_number)
        if current is None:
            continue
        entries = _repair_candidates_for_block(
            current,
            candidate_blocks.get(block_number, ()),
            max_candidates_per_block=repair_budget.max_candidates_per_block,
        )
        if not entries:
            continue
        block_numbers.append(block_number)
        candidate_lists.append(entries)
        combination_count *= len(entries)
        effective_budget = _effective_normal_repair_budget(repair_budget, combination_count)

    if not block_numbers or combination_count <= 1:
        return None

    base_bad_slots = len(_logical_bad_slot_indices(slot_reports))
    best: _SelectionRepairCandidate | None = None
    tried_combinations = 0
    choice_iter = _iter_bounded_repair_choice_indices(
        tuple(candidate_lists),
        combination_count=combination_count,
        repair_budget=effective_budget,
    )
    for choice_indices in choice_iter:
        tried_combinations += 1
        if tried_combinations > effective_budget.max_combinations:
            break

        trial_raw_track = bytearray(base_raw_track)
        replacements: dict[int, DecodedBlock] = {}
        changed_block_entries: list[tuple[int, int]] = []
        changed_block_numbers: list[int] = []
        rank_penalty = 0
        candidate_is_valid = True
        for block_number, entries, choice_index in zip(block_numbers, candidate_lists, choice_indices, strict=True):
            chosen = entries[choice_index]
            if chosen is not selected_blocks[block_number] and not chosen.normalized_checksum_matches:
                candidate_is_valid = False
                break
            replacements[block_number] = chosen
            rank_penalty += choice_index
            if chosen is selected_blocks[block_number]:
                continue
            changed_block_entries.append((block_number, choice_index))
            changed_block_numbers.append(block_number)
            _profiled_decode_block_into_track(trial_raw_track, chosen)

        if not candidate_is_valid or not changed_block_numbers:
            continue

        trial_slot_reports = _profiled_decode_track_slot_reports_for_indices(
            bytes(trial_raw_track),
            _slot_indices_overlapping_blocks(tuple(changed_block_numbers)),
        )
        trial_reports = _apply_updated_slot_reports(slot_reports, trial_slot_reports)
        trial_target = trial_reports[slot_index]
        if trial_target.sector_nr != target.sector_nr or not _is_checksum_valid_zero_sector(trial_target):
            continue
        if any(
            neighbor is None or not _is_checksum_valid_zero_sector(neighbor)
            for neighbor in (
                _unique_sector_report(trial_reports, target.sector_nr - 1),
                _unique_sector_report(trial_reports, target.sector_nr + 1),
            )
        ):
            continue
        if _trial_breaks_good_slot(slot_reports, trial_slot_reports):
            continue

        trial_bad_slots = len(_logical_bad_slot_indices(trial_reports))
        if trial_bad_slots > base_bad_slots:
            continue
        key = (trial_bad_slots, rank_penalty, len(changed_block_numbers))
        candidate = _SelectionRepairCandidate(
            slot_index=slot_index,
            key=key,
            replacements=replacements,
            changed_blocks=tuple(changed_block_entries),
            total_combinations=combination_count - 1,
            tried_combinations=tried_combinations,
            bad_slots_before=base_bad_slots,
            bad_slots_after=trial_bad_slots,
        )
        if best is None or key < best.key:
            best = candidate

    return best


def _find_desperate_repair_for_slot(  # noqa: C901
    *,
    slot_index: int,
    slot_reports: tuple[DecodedSector, ...],
    selected_blocks: dict[int, DecodedBlock],
    candidate_blocks: dict[int, tuple[DecodedBlock, ...]],
    base_raw_track: bytes,
    repair_budget: RepairBudget,
    repair_blocks: Sequence[str] | None = None,
) -> _SelectionRepairCandidate | None:
    """Find the best single-block field splice that fixes the target sector.

    For each block overlapping slot_index, generates all N^4 - N field-column
    splice combinations from up to SELECTION_REPAIR_MAX_CANDIDATES_PER_BLOCK
    source readings and tests each one independently (only that block replaced).
    Acceptance: target slot becomes OK and no previously-good sector is broken.
    """
    base_bad_slots = sum(1 for sector in slot_reports if not sector.checksum_ok)
    best: _SelectionRepairCandidate | None = None
    allowed_repair_blocks = normalize_repair_block_options(repair_blocks)

    block_numbers = sorted(
        (
            block_number
            for block_number in _slot_overlapping_block_numbers(slot_index)
            if block_number in selected_blocks
        ),
        key=lambda block_number: selected_blocks[block_number].normalized_checksum_matches,
    )
    for block_number in block_numbers:
        current = selected_blocks[block_number]
        source_entries = candidate_blocks.get(block_number, ())
        sources = _distinct_repair_candidates_for_block(
            current,
            source_entries,
            max_candidates_per_block=repair_budget.max_candidates_per_block,
        )
        if len(sources) < 2:
            continue
        field_candidate = None
        if REPAIR_BLOCK_COLUMN_MIX in allowed_repair_blocks:
            field_candidate = _best_desperate_candidate_for_block(
                slot_index=slot_index,
                block_number=block_number,
                candidates=_generate_field_splice_candidates(sources),
                slot_reports=slot_reports,
                base_raw_track=base_raw_track,
                base_bad_slots=base_bad_slots,
            )
        if field_candidate is not None and field_candidate.bad_slots_after == 0:
            return field_candidate
        if field_candidate is not None and (best is None or field_candidate.key < best.key):
            best = field_candidate

        line_diff_candidates = ()
        if REPAIR_BLOCK_LINE_MIX in allowed_repair_blocks and (best is None or base_bad_slots == 1):
            line_diff_candidates = _generate_line_diff_candidates(sources)
        line_diff_candidate = None
        if line_diff_candidates:
            line_diff_candidate = _best_desperate_candidate_for_block(
                slot_index=slot_index,
                block_number=block_number,
                candidates=line_diff_candidates,
                slot_reports=slot_reports,
                base_raw_track=base_raw_track,
                base_bad_slots=base_bad_slots,
            )
        if line_diff_candidate is not None and line_diff_candidate.bad_slots_after == 0:
            return line_diff_candidate
        if line_diff_candidate is not None and (best is None or line_diff_candidate.key < best.key):
            best = line_diff_candidate

        if REPAIR_BLOCK_SPARSE_LINE_MIX in allowed_repair_blocks and not line_diff_candidates and base_bad_slots == 1:
            sparse_line_diff_candidate = _best_desperate_candidate_for_block(
                slot_index=slot_index,
                block_number=block_number,
                candidates=_generate_sparse_line_diff_candidates(sources),
                slot_reports=slot_reports,
                base_raw_track=base_raw_track,
                base_bad_slots=base_bad_slots,
            )
            if sparse_line_diff_candidate is not None and sparse_line_diff_candidate.bad_slots_after == 0:
                return sparse_line_diff_candidate
            if sparse_line_diff_candidate is not None and (best is None or sparse_line_diff_candidate.key < best.key):
                best = sparse_line_diff_candidate

    sparse_candidate = None
    if REPAIR_BLOCK_SPARSE_ROW_MIX in allowed_repair_blocks:
        sparse_candidate = _find_sparse_row_mix_repair_for_slot(
            slot_index=slot_index,
            slot_reports=slot_reports,
            selected_blocks=selected_blocks,
            candidate_blocks=candidate_blocks,
            base_raw_track=base_raw_track,
            base_bad_slots=base_bad_slots,
            repair_budget=repair_budget,
        )
    if sparse_candidate is not None and sparse_candidate.bad_slots_after == 0:
        return sparse_candidate
    if sparse_candidate is not None and (best is None or sparse_candidate.key < best.key):
        best = sparse_candidate

    return best


def _find_sparse_row_mix_repair_for_slot(
    *,
    slot_index: int,
    slot_reports: tuple[DecodedSector, ...],
    selected_blocks: dict[int, DecodedBlock],
    candidate_blocks: dict[int, tuple[DecodedBlock, ...]],
    base_raw_track: bytes,
    base_bad_slots: int,
    repair_budget: RepairBudget,
) -> _SelectionRepairCandidate | None:
    sparse_candidates_by_block = _sparse_row_mix_candidates_for_slot(
        slot_index=slot_index,
        selected_blocks=selected_blocks,
        candidate_blocks=candidate_blocks,
        repair_budget=repair_budget,
    )
    if not sparse_candidates_by_block:
        return None

    best = _best_sparse_row_mix_single_block_repair(
        slot_index=slot_index,
        sparse_candidates_by_block=sparse_candidates_by_block,
        slot_reports=slot_reports,
        base_raw_track=base_raw_track,
        base_bad_slots=base_bad_slots,
    )
    if best is not None and best.bad_slots_after == 0:
        return best

    pair_best = _best_sparse_row_mix_pair_repair(
        slot_index=slot_index,
        sparse_candidates_by_block=sparse_candidates_by_block,
        slot_reports=slot_reports,
        base_raw_track=base_raw_track,
        base_bad_slots=base_bad_slots,
        repair_budget=repair_budget,
    )
    if pair_best is None:
        return best
    if best is None or pair_best.key < best.key:
        return pair_best
    return best


def _sparse_row_mix_candidates_for_slot(
    *,
    slot_index: int,
    selected_blocks: dict[int, DecodedBlock],
    candidate_blocks: dict[int, tuple[DecodedBlock, ...]],
    repair_budget: RepairBudget,
) -> list[tuple[int, tuple[DecodedBlock, ...]]]:
    sparse_candidates_by_block: list[tuple[int, tuple[DecodedBlock, ...]]] = []
    for block_number in _slot_overlapping_block_numbers(slot_index):
        current = selected_blocks.get(block_number)
        if current is None:
            continue
        sources = _distinct_repair_candidates_for_block(
            current,
            candidate_blocks.get(block_number, ()),
            max_candidates_per_block=repair_budget.max_candidates_per_block,
        )
        sparse_candidates = _generate_sparse_row_mix_candidates(sources)
        if sparse_candidates:
            sparse_candidates_by_block.append((block_number, sparse_candidates))
    sparse_candidates_by_block.sort(key=lambda item: (len(item[1]), item[0]))
    return sparse_candidates_by_block[:SPARSE_ROW_MIX_MAX_BLOCKS]


def _best_sparse_row_mix_single_block_repair(
    *,
    slot_index: int,
    sparse_candidates_by_block: list[tuple[int, tuple[DecodedBlock, ...]]],
    slot_reports: tuple[DecodedSector, ...],
    base_raw_track: bytes,
    base_bad_slots: int,
) -> _SelectionRepairCandidate | None:
    best: _SelectionRepairCandidate | None = None
    for block_number, candidates in sparse_candidates_by_block:
        candidate = _best_desperate_candidate_for_block(
            slot_index=slot_index,
            block_number=block_number,
            candidates=candidates,
            slot_reports=slot_reports,
            base_raw_track=base_raw_track,
            base_bad_slots=base_bad_slots,
        )
        if candidate is not None and candidate.bad_slots_after == 0:
            return candidate
        if candidate is not None and (best is None or candidate.key < best.key):
            best = candidate
    return best


def _best_sparse_row_mix_pair_repair(
    *,
    slot_index: int,
    sparse_candidates_by_block: list[tuple[int, tuple[DecodedBlock, ...]]],
    slot_reports: tuple[DecodedSector, ...],
    base_raw_track: bytes,
    base_bad_slots: int,
    repair_budget: RepairBudget,
) -> _SelectionRepairCandidate | None:
    best: _SelectionRepairCandidate | None = None
    for first_item, second_item in combinations(sparse_candidates_by_block, 2):
        pair_candidate = _best_sparse_row_mix_candidate_pair(
            slot_index=slot_index,
            first_item=first_item,
            second_item=second_item,
            slot_reports=slot_reports,
            base_raw_track=base_raw_track,
            base_bad_slots=base_bad_slots,
            repair_budget=repair_budget,
        )
        if pair_candidate is not None and pair_candidate.bad_slots_after == 0:
            return pair_candidate
        if pair_candidate is not None and (best is None or pair_candidate.key < best.key):
            best = pair_candidate
    return best


def _best_sparse_row_mix_candidate_pair(
    *,
    slot_index: int,
    first_item: tuple[int, tuple[DecodedBlock, ...]],
    second_item: tuple[int, tuple[DecodedBlock, ...]],
    slot_reports: tuple[DecodedSector, ...],
    base_raw_track: bytes,
    base_bad_slots: int,
    repair_budget: RepairBudget,
) -> _SelectionRepairCandidate | None:
    first_block_number, first_candidates = first_item
    second_block_number, second_candidates = second_item
    first_candidates = tuple(candidate for candidate in first_candidates if candidate.normalized_checksum_matches)
    second_candidates = tuple(candidate for candidate in second_candidates if candidate.normalized_checksum_matches)
    total_combinations = len(first_candidates) * len(second_candidates)
    max_pair_combinations = min(repair_budget.max_combinations, SPARSE_ROW_MIX_MAX_PAIR_COMBINATIONS)
    if total_combinations > max_pair_combinations:
        return None

    changed_slot_indices = tuple(
        sorted(
            set(_block_overlapping_slot_indices(first_block_number))
            | set(_block_overlapping_slot_indices(second_block_number))
        )
    )
    best: _SelectionRepairCandidate | None = None
    tried_combinations = 0
    for first_choice_index, first_candidate in enumerate(first_candidates, start=1):
        first_raw_track = bytearray(base_raw_track)
        _profiled_decode_block_into_track(first_raw_track, first_candidate)
        first_trial_reports = _profiled_decode_track_slot_reports_for_indices(
            bytes(first_raw_track),
            changed_slot_indices,
        )
        first_neighbor_reports = {
            changed_slot_index: trial_sector
            for changed_slot_index, trial_sector in first_trial_reports.items()
            if changed_slot_index != slot_index
        }
        if _trial_changes_good_slot(slot_reports, first_neighbor_reports):
            continue
        for second_choice_index, second_candidate in enumerate(second_candidates, start=1):
            tried_combinations += 1
            second_raw_track = bytearray(first_raw_track)
            _profiled_decode_block_into_track(second_raw_track, second_candidate)
            second_trial_reports = _profiled_decode_track_slot_reports_for_indices(
                bytes(second_raw_track),
                changed_slot_indices,
            )
            if not second_trial_reports[slot_index].checksum_ok:
                continue
            if _trial_changes_good_slot(slot_reports, second_trial_reports):
                continue
            trial_bad_slots = _bad_slot_count_after_updates(slot_reports, second_trial_reports)
            candidate = _SelectionRepairCandidate(
                slot_index=slot_index,
                key=(trial_bad_slots, first_choice_index + second_choice_index, 2),
                replacements={
                    first_block_number: first_candidate,
                    second_block_number: second_candidate,
                },
                changed_blocks=(
                    (first_block_number, first_choice_index),
                    (second_block_number, second_choice_index),
                ),
                total_combinations=total_combinations,
                tried_combinations=tried_combinations,
                bad_slots_before=base_bad_slots,
                bad_slots_after=trial_bad_slots,
            )
            if trial_bad_slots == 0:
                return candidate
            if best is None or candidate.key < best.key:
                best = candidate
    return best


def _best_desperate_candidate_for_block(
    *,
    slot_index: int,
    block_number: int,
    candidates: tuple[DecodedBlock, ...],
    slot_reports: tuple[DecodedSector, ...],
    base_raw_track: bytes,
    base_bad_slots: int,
) -> _SelectionRepairCandidate | None:
    best: _SelectionRepairCandidate | None = None
    total = len(candidates)
    changed_slot_indices = _block_overlapping_slot_indices(block_number)
    for tried, synthetic in enumerate(candidates, start=1):
        if not synthetic.normalized_checksum_matches:
            continue
        trial_raw_track = bytearray(base_raw_track)
        _profiled_decode_block_into_track(trial_raw_track, synthetic)
        trial_slot_reports = _profiled_decode_track_slot_reports_for_indices(
            bytes(trial_raw_track),
            changed_slot_indices,
        )
        if not trial_slot_reports[slot_index].checksum_ok:
            continue
        if _trial_changes_good_slot(slot_reports, trial_slot_reports):
            continue
        trial_bad_slots = _bad_slot_count_after_updates(slot_reports, trial_slot_reports)
        if trial_bad_slots > base_bad_slots:
            continue
        candidate = _SelectionRepairCandidate(
            slot_index=slot_index,
            key=(trial_bad_slots, 1, 1),
            replacements={block_number: synthetic},
            changed_blocks=((block_number, 1),),
            total_combinations=total,
            tried_combinations=tried,
            bad_slots_before=base_bad_slots,
            bad_slots_after=trial_bad_slots,
        )
        if trial_bad_slots == 0:
            return candidate
        if best is None or candidate.key < best.key:
            best = candidate
    return best


def _find_ghost_sector_repair_for_slot(
    *,
    slot_index: int,
    base_slot_reports: tuple[DecodedSector, ...],
    selected_blocks: dict[int, DecodedBlock],
    candidate_blocks: dict[int, tuple[DecodedBlock, ...]],
    base_raw_track: bytes,
    missing_sector_nrs: frozenset[int],
    repair_budget: RepairBudget,
) -> _SelectionRepairCandidate | None:
    """Try single-block candidate swaps to replace a ghost-sector slot.

    A ghost sector has a valid MFM checksum but encodes a sector_nr that is outside
    [0, SECTORS_PER_TRACK).  We try each distinct alternative data variant for every
    block overlapping the slot, accepting the best candidate that produces a sector_nr
    from *missing_sector_nrs* without breaking any currently-valid slot.
    """
    best: _SelectionRepairCandidate | None = None

    for block_number in _slot_overlapping_block_numbers(slot_index):
        current = selected_blocks.get(block_number)
        if current is None:
            continue
        entries = _repair_candidates_for_block(
            current,
            candidate_blocks.get(block_number, ()),
            max_candidates_per_block=repair_budget.max_candidates_per_block,
        )
        if not entries:
            continue
        for choice_index, candidate in enumerate(entries[1:], start=1):
            trial_raw_track = bytearray(base_raw_track)
            _profiled_decode_block_into_track(trial_raw_track, candidate)
            trial_slot_reports = _profiled_decode_track_slot_reports_for_indices(
                bytes(trial_raw_track),
                _block_overlapping_slot_indices(block_number),
            )
            trial_sector = trial_slot_reports[slot_index]

            if not trial_sector.checksum_ok:
                continue
            if trial_sector.sector_nr not in missing_sector_nrs:
                continue
            if _trial_breaks_good_slot(base_slot_reports, trial_slot_reports):
                continue

            trial_bad_slots = _bad_slot_count_after_updates(base_slot_reports, trial_slot_reports)
            key = (trial_bad_slots, choice_index, block_number)
            repair = _SelectionRepairCandidate(
                slot_index=slot_index,
                key=key,
                replacements={block_number: candidate},
                changed_blocks=((block_number, choice_index),),
                total_combinations=len(entries) - 1,
                tried_combinations=choice_index,
                bad_slots_before=0,
                bad_slots_after=trial_bad_slots,
            )
            if best is None or key < best.key:
                best = repair

    return best


def _find_missing_sector_repair_for_slot(
    *,
    slot_index: int,
    base_slot_reports: tuple[DecodedSector, ...],
    selected_blocks: dict[int, DecodedBlock],
    candidate_blocks: dict[int, tuple[DecodedBlock, ...]],
    base_raw_track: bytes,
    missing_sector_nrs: frozenset[int],
    repair_budget: RepairBudget,
) -> _SelectionRepairCandidate | None:
    base_bad_slots = sum(1 for sector in base_slot_reports if not sector.checksum_ok)
    block_numbers, candidate_lists, combination_count = _collect_repair_choices_for_slot(
        slot_index,
        selected_blocks,
        candidate_blocks,
        repair_budget=repair_budget,
    )
    if not block_numbers or combination_count <= 1:
        return None

    best: _SelectionRepairCandidate | None = None
    tried_combinations = 0
    for choice_indices in _iter_repair_choice_indices(tuple(candidate_lists)):
        tried_combinations += 1
        trial_raw_track = bytearray(base_raw_track)
        replacements: dict[int, DecodedBlock] = {}
        changed_blocks = 0
        rank_penalty = 0
        changed_block_entries: list[tuple[int, int]] = []
        changed_block_numbers: list[int] = []
        for block_number, entries, choice_index in zip(block_numbers, candidate_lists, choice_indices, strict=True):
            rank_penalty += choice_index
            chosen = entries[choice_index]
            replacements[block_number] = chosen
            if chosen is not selected_blocks[block_number]:
                changed_blocks += 1
                changed_block_entries.append((block_number, choice_index))
                changed_block_numbers.append(block_number)
                _profiled_decode_block_into_track(trial_raw_track, chosen)

        if not changed_block_numbers:
            continue

        trial_slot_reports = _profiled_decode_track_slot_reports_for_indices(
            bytes(trial_raw_track),
            _slot_indices_overlapping_blocks(tuple(changed_block_numbers)),
        )
        trial_sector = trial_slot_reports[slot_index]
        if not trial_sector.checksum_ok:
            continue
        if trial_sector.sector_nr not in missing_sector_nrs:
            continue
        if _trial_breaks_good_slot(base_slot_reports, trial_slot_reports):
            continue

        trial_bad_slots = _bad_slot_count_after_updates(base_slot_reports, trial_slot_reports)
        if trial_bad_slots > base_bad_slots:
            continue

        key = (trial_bad_slots, rank_penalty, changed_blocks)
        candidate = _SelectionRepairCandidate(
            slot_index=slot_index,
            key=key,
            replacements=replacements,
            changed_blocks=tuple(changed_block_entries),
            total_combinations=combination_count - 1,
            tried_combinations=tried_combinations,
            bad_slots_before=base_bad_slots,
            bad_slots_after=trial_bad_slots,
        )
        if best is None or key < best.key:
            best = candidate

    return best


def _estimate_repair_work(bad_slot_count: int, *, desperate_repair: bool, repair_budget: RepairBudget) -> int:
    """Estimate total work units for progress tracking over all passes."""
    # 1 normal tick + 1 desperate tick per bad slot per pass
    per_pass = bad_slot_count * (2 if desperate_repair else 1)
    max_passes = repair_budget.max_passes
    if max_passes == SELECTION_REPAIR_MAX_PASSES:
        max_passes = SELECTION_REPAIR_AUTO_EXPANDED_MAX_PASSES
    return per_pass * max_passes


def _merge_desperate_repairs(
    per_slot_repairs: dict[int, _SelectionRepairCandidate],
    repaired: dict[int, DecodedBlock],
) -> list[_SelectionRepairCandidate]:
    """Merge per-sector desperate repairs greedily, avoiding block-assignment conflicts.

    All candidates are guaranteed not to break previously-good sectors (enforced in
    _find_desperate_repair_for_slot).  We apply them in order of fewest remaining
    bad sectors, skipping any candidate that conflicts with an already committed
    block assignment.
    """
    if not per_slot_repairs:
        return []

    ordered = sorted(per_slot_repairs.values(), key=lambda c: (c.bad_slots_after, c.key))

    committed_blocks: dict[int, DecodedBlock] = {}
    accepted: list[_SelectionRepairCandidate] = []

    for candidate in ordered:
        conflict = False
        for block_number, new_block in candidate.replacements.items():
            if (
                block_number in committed_blocks
                and committed_blocks[block_number] is not new_block
                and new_block is not repaired.get(block_number)
            ):
                conflict = True
                break
        if conflict:
            continue
        committed_blocks.update(candidate.replacements)
        accepted.append(candidate)

    return accepted


def _repair_selected_track_blocks(
    selected_blocks: dict[int, DecodedBlock],
    candidate_blocks: dict[int, tuple[DecodedBlock, ...]],
    *,
    desperate_repair: bool = False,
    repair_blocks: Sequence[str] | None = None,
    repair_progress_prefix: str = "",
    quiet_repair: bool = False,
    repair_budget: RepairBudget | None = None,
    build_voted_blocks: Callable[[], dict[int, DecodedBlock]] | None = None,
) -> tuple[dict[int, DecodedBlock], AssembledTrack, SelectionRepairReport | None]:
    if repair_blocks is not None:
        desperate_repair = bool(normalize_repair_block_options(repair_blocks).intersection(REPAIR_BLOCK_MIX_CHOICES))
    if repair_budget is None:
        repair_budget = RepairBudget()
    repaired = dict(selected_blocks)
    previous_partial_slot_decode_cache = _get_partial_slot_decode_cache_state()
    _set_active_partial_slot_decode_cache({})

    try:
        # Single assembly + slot check — doubles as both the initial bad-count
        # and the first loop iteration, avoiding redundant work.
        repair_state = _evaluate_track_slot_repairs(repaired)
        effective_repair_budget = repair_budget

        applied_passes: list[SelectionRepairPass] = []

        repair_state = _TrackSlotRepairState(
            *_apply_ghost_sector_repair_pass(
                repaired,
                candidate_blocks,
                assembled=repair_state.assembled,
                slot_reports=repair_state.slot_reports,
                bad_slots=repair_state.bad_slots,
                applied_passes=applied_passes,
                repair_budget=effective_repair_budget,
                repair_blocks=repair_blocks,
            )
        )
        repair_state = _TrackSlotRepairState(
            *_apply_sparse_zero_neighborhood_repair_pass(
                repaired,
                candidate_blocks,
                assembled=repair_state.assembled,
                slot_reports=repair_state.slot_reports,
                bad_slots=repair_state.bad_slots,
                applied_passes=applied_passes,
                repair_budget=effective_repair_budget,
                repair_blocks=repair_blocks,
            )
        )
        if build_voted_blocks is not None and repair_state.bad_slots:
            repair_state = _TrackSlotRepairState(
                *_apply_bit_vote_repair_pass(
                    repaired,
                    build_voted_blocks(),
                    assembled=repair_state.assembled,
                    slot_reports=repair_state.slot_reports,
                    bad_slots=repair_state.bad_slots,
                    applied_passes=applied_passes,
                )
            )

        if not repair_state.bad_slots:
            return (
                repaired,
                repair_state.assembled,
                _build_selection_repair_report(
                    applied_passes=applied_passes,
                    skipped_slots=(),
                    repair_budget=effective_repair_budget,
                ),
            )

        skipped_slots: list[tuple[int, int]] = []

        initial_bad_count = len(repair_state.bad_slots)
        total_work = _estimate_repair_work(
            initial_bad_count,
            desperate_repair=desperate_repair,
            repair_budget=effective_repair_budget,
        )
        progress = _RepairProgressDisplay(total_work, prefix=repair_progress_prefix, quiet=quiet_repair)

        first_iteration = True
        pass_count = 0
        while pass_count < effective_repair_budget.max_passes:
            pass_count += 1
            if not first_iteration:
                repair_state = _evaluate_track_slot_repairs(repaired)
                if not repair_state.bad_slots:
                    break
            first_iteration = False

            best_repair = _find_best_selected_track_repair(
                bad_slots=repair_state.bad_slots,
                progress=progress,
                slot_reports=repair_state.slot_reports,
                repaired=repaired,
                candidate_blocks=candidate_blocks,
                assembled=repair_state.assembled,
                skipped_slots=skipped_slots,
                repair_budget=effective_repair_budget,
            )

            if best_repair is not None:
                repaired.update(best_repair.replacements)
                applied_passes.append(
                    SelectionRepairPass(
                        slot_index=best_repair.slot_index,
                        candidate_block_numbers=_slot_overlapping_block_numbers(best_repair.slot_index),
                        changed_blocks=best_repair.changed_blocks,
                        total_combinations=best_repair.total_combinations,
                        tried_combinations=best_repair.tried_combinations,
                        bad_slots_before=best_repair.bad_slots_before,
                        bad_slots_after=best_repair.bad_slots_after,
                    )
                )
                # Re-evaluate which slots are still bad after applying normal repair.
                repair_state = _evaluate_track_slot_repairs(repaired)
                if not repair_state.bad_slots:
                    break

            if desperate_repair:
                merged = _apply_desperate_repair_pass(
                    repair_state.bad_slots,
                    progress=progress,
                    slot_reports=repair_state.slot_reports,
                    repaired=repaired,
                    candidate_blocks=candidate_blocks,
                    assembled=repair_state.assembled,
                    applied_passes=applied_passes,
                    repair_budget=effective_repair_budget,
                    repair_blocks=repair_blocks,
                )
                if not merged and best_repair is None:
                    break
            elif best_repair is None:
                break

            if pass_count == effective_repair_budget.max_passes and repair_state.bad_slots:
                expanded_budget = _repair_budget_with_auto_expanded_passes(
                    effective_repair_budget,
                    initial_bad_count=initial_bad_count,
                    current_bad_count=len(repair_state.bad_slots),
                )
                if expanded_budget.max_passes > effective_repair_budget.max_passes:
                    effective_repair_budget = expanded_budget

        progress.close()

        # Re-assemble after final repair pass so the returned track reflects all changes.
        final_assembled = _assemble_selected_track_blocks(repaired)
        report = _build_selection_repair_report(
            applied_passes=applied_passes,
            skipped_slots=skipped_slots,
            repair_budget=effective_repair_budget,
        )
        return repaired, final_assembled, report
    finally:
        _set_active_partial_slot_decode_cache(previous_partial_slot_decode_cache)


def _evaluate_track_slot_repairs(
    repaired: dict[int, DecodedBlock],
) -> _TrackSlotRepairState:
    assembled = _assemble_selected_track_blocks(repaired)
    slot_reports = _profiled_decode_track_slot_reports(assembled.raw_track)
    bad_slots = list(_logical_bad_slot_indices(slot_reports))
    return _TrackSlotRepairState(
        assembled=assembled,
        slot_reports=slot_reports,
        bad_slots=bad_slots,
    )


def _build_selection_repair_report(
    *,
    applied_passes: list[SelectionRepairPass],
    skipped_slots: list[tuple[int, int]] | tuple[tuple[int, int], ...],
    repair_budget: RepairBudget,
) -> SelectionRepairReport | None:
    if not applied_passes and not skipped_slots:
        return None
    return SelectionRepairReport(
        applied_passes=tuple(applied_passes),
        skipped_slots=tuple(dict.fromkeys(skipped_slots)),
        budget=repair_budget,
    )


def _find_best_selected_track_repair(
    *,
    bad_slots: list[int],
    progress: _RepairProgressDisplay,
    slot_reports: tuple[DecodedSector, ...],
    repaired: dict[int, DecodedBlock],
    candidate_blocks: dict[int, tuple[DecodedBlock, ...]],
    assembled: AssembledTrack,
    skipped_slots: list[tuple[int, int]],
    repair_budget: RepairBudget,
) -> _SelectionRepairCandidate | None:
    best_repair: _SelectionRepairCandidate | None = None
    for slot_index in bad_slots:
        progress.tick(slot_index)
        slot_combination_count = 1
        has_alternatives = False
        effective_budget = repair_budget
        for block_number in _slot_overlapping_block_numbers(slot_index):
            current = repaired.get(block_number)
            if current is None:
                continue
            entries = _normal_repair_candidates_for_block(
                current,
                candidate_blocks.get(block_number, ()),
                max_candidates_per_block=repair_budget.max_candidates_per_block,
            )
            if not entries:
                continue
            has_alternatives = True
            slot_combination_count *= len(entries)
            effective_budget = _effective_normal_repair_budget(repair_budget, slot_combination_count)
        if not has_alternatives:
            continue

        repair = _find_repair_for_bad_slot(
            slot_index=slot_index,
            slot_reports=slot_reports,
            selected_blocks=repaired,
            candidate_blocks=candidate_blocks,
            base_raw_track=assembled.raw_track,
            repair_budget=effective_budget,
        )
        if repair is None and slot_combination_count > effective_budget.max_combinations:
            skipped_slots.append((slot_index, slot_combination_count))
        if repair is not None and (best_repair is None or repair.key < best_repair.key):
            best_repair = repair
    return best_repair


def _apply_ghost_sector_repair_pass(
    repaired: dict[int, DecodedBlock],
    candidate_blocks: dict[int, tuple[DecodedBlock, ...]],
    *,
    assembled: AssembledTrack,
    slot_reports: tuple[DecodedSector, ...],
    bad_slots: list[int],
    applied_passes: list[SelectionRepairPass],
    repair_budget: RepairBudget,
    repair_blocks: Sequence[str] | None = None,
) -> tuple[AssembledTrack, tuple[DecodedSector, ...], list[int]]:
    allowed_repair_blocks = normalize_repair_block_options(repair_blocks)
    allow_missing_sector = REPAIR_BLOCK_MISSING_SECTOR in allowed_repair_blocks
    allow_ghost = REPAIR_BLOCK_GHOST in allowed_repair_blocks
    if not (allow_missing_sector or allow_ghost):
        return assembled, slot_reports, bad_slots

    present_sector_nrs = frozenset(
        sector.sector_nr for sector in slot_reports if sector.checksum_ok and 0 <= sector.sector_nr < SECTORS_PER_TRACK
    )
    missing_sector_nrs = frozenset(range(SECTORS_PER_TRACK)) - present_sector_nrs
    if not missing_sector_nrs:
        return assembled, slot_reports, bad_slots

    seen_sector_nrs: set[int] = set()
    ghost_slots: list[int] = []
    for slot_index, sector in enumerate(slot_reports):
        if not sector.checksum_ok:
            continue
        if not (0 <= sector.sector_nr < SECTORS_PER_TRACK):
            ghost_slots.append(slot_index)
            continue
        if sector.sector_nr in seen_sector_nrs:
            ghost_slots.append(slot_index)
            continue
        seen_sector_nrs.add(sector.sector_nr)

    if not ghost_slots:
        return assembled, slot_reports, bad_slots

    applied_here = 0
    for slot_index in ghost_slots:
        repair = None
        repair_kind = REPAIR_KIND_MISSING_SECTOR
        if allow_missing_sector:
            repair = _find_missing_sector_repair_for_slot(
                slot_index=slot_index,
                base_slot_reports=slot_reports,
                selected_blocks=repaired,
                candidate_blocks=candidate_blocks,
                base_raw_track=assembled.raw_track,
                missing_sector_nrs=missing_sector_nrs,
                repair_budget=repair_budget,
            )
        if repair is None and allow_ghost:
            repair = _find_ghost_sector_repair_for_slot(
                slot_index=slot_index,
                base_slot_reports=slot_reports,
                selected_blocks=repaired,
                candidate_blocks=candidate_blocks,
                base_raw_track=assembled.raw_track,
                missing_sector_nrs=missing_sector_nrs,
                repair_budget=repair_budget,
            )
            repair_kind = REPAIR_KIND_GHOST
        if repair is not None:
            repaired.update(repair.replacements)
            applied_here += 1
            applied_passes.append(
                SelectionRepairPass(
                    slot_index=repair.slot_index,
                    candidate_block_numbers=_slot_overlapping_block_numbers(repair.slot_index),
                    changed_blocks=repair.changed_blocks,
                    total_combinations=repair.total_combinations,
                    tried_combinations=repair.tried_combinations,
                    bad_slots_before=repair.bad_slots_before,
                    bad_slots_after=repair.bad_slots_after,
                    kind=repair_kind,
                )
            )

    if not applied_here:
        return assembled, slot_reports, bad_slots
    assembled = _assemble_selected_track_blocks(repaired)
    slot_reports = _profiled_decode_track_slot_reports(assembled.raw_track)
    bad_slots = [slot_index for slot_index, sector in enumerate(slot_reports) if not sector.checksum_ok]
    return assembled, slot_reports, bad_slots


def _apply_sparse_zero_neighborhood_repair_pass(
    repaired: dict[int, DecodedBlock],
    candidate_blocks: dict[int, tuple[DecodedBlock, ...]],
    *,
    assembled: AssembledTrack,
    slot_reports: tuple[DecodedSector, ...],
    bad_slots: list[int],
    applied_passes: list[SelectionRepairPass],
    repair_budget: RepairBudget,
    repair_blocks: Sequence[str] | None = None,
) -> tuple[AssembledTrack, tuple[DecodedSector, ...], list[int]]:
    if REPAIR_BLOCK_KNOWN not in normalize_repair_block_options(repair_blocks):
        return assembled, slot_reports, bad_slots

    initial_pass_count = len(applied_passes)
    slot_index = 0
    while slot_index < len(slot_reports):
        sector = slot_reports[slot_index]
        if not sector.checksum_ok:
            slot_index += 1
            continue
        repair = _find_sparse_zero_repair_for_slot(
            slot_index=slot_index,
            slot_reports=slot_reports,
            selected_blocks=repaired,
            candidate_blocks=candidate_blocks,
            base_raw_track=assembled.raw_track,
            repair_budget=repair_budget,
        )
        if repair is None:
            slot_index += 1
            continue
        repaired.update(repair.replacements)
        applied_passes.append(
            SelectionRepairPass(
                slot_index=repair.slot_index,
                candidate_block_numbers=_slot_overlapping_block_numbers(repair.slot_index),
                changed_blocks=repair.changed_blocks,
                total_combinations=repair.total_combinations,
                tried_combinations=repair.tried_combinations,
                bad_slots_before=repair.bad_slots_before,
                bad_slots_after=repair.bad_slots_after,
                kind=REPAIR_KIND_SPARSE_ZERO,
            )
        )
        assembled = _assemble_selected_track_blocks(repaired)
        slot_reports = _profiled_decode_track_slot_reports(assembled.raw_track)
        bad_slots = list(_logical_bad_slot_indices(slot_reports))
        slot_index += 1

    if len(applied_passes) == initial_pass_count:
        return assembled, slot_reports, bad_slots
    return assembled, slot_reports, bad_slots


def _trial_changes_good_slot(
    base_slot_reports: tuple[DecodedSector, ...],
    trial_slot_reports: dict[int, DecodedSector],
) -> bool:
    """True when a trial breaks a good slot or changes the content of a good slot."""
    base_bad_slots = set(_logical_bad_slot_indices(base_slot_reports))
    for slot_index, trial_sector in trial_slot_reports.items():
        if slot_index in base_bad_slots:
            continue
        base_sector = base_slot_reports[slot_index]
        if (
            trial_sector.payload != base_sector.payload
            or trial_sector.sector_nr != base_sector.sector_nr
            or trial_sector.track_nr != base_sector.track_nr
        ):
            return True
    return _trial_breaks_good_slot(base_slot_reports, trial_slot_reports)


def _apply_bit_vote_repair_pass(
    repaired: dict[int, DecodedBlock],
    voted_blocks: dict[int, DecodedBlock],
    *,
    assembled: AssembledTrack,
    slot_reports: tuple[DecodedSector, ...],
    bad_slots: list[int],
    applied_passes: list[SelectionRepairPass],
) -> tuple[AssembledTrack, tuple[DecodedSector, ...], list[int]]:
    """Replace the blocks of each bad slot by their bit-vote blocks when that fixes the slot.

    A replacement is kept only when the target slot becomes a valid, unique sector and no
    good slot breaks or changes content.
    """
    if not voted_blocks or not bad_slots:
        return assembled, slot_reports, bad_slots

    for slot_index in list(bad_slots):
        replacements = {
            block_number: voted_blocks[block_number]
            for block_number in _slot_overlapping_block_numbers(slot_index)
            if block_number in voted_blocks
            and block_number in repaired
            and voted_blocks[block_number].normalized_data != repaired[block_number].normalized_data
        }
        if not replacements:
            continue
        trial_raw_track = bytearray(assembled.raw_track)
        for block in replacements.values():
            _profiled_decode_block_into_track(trial_raw_track, block)
        trial_slot_reports = _profiled_decode_track_slot_reports_for_indices(
            bytes(trial_raw_track),
            _slot_indices_overlapping_blocks(tuple(replacements)),
        )
        trial_reports = _apply_updated_slot_reports(slot_reports, trial_slot_reports)
        if slot_index in _logical_bad_slot_indices(trial_reports):
            continue
        if _trial_changes_good_slot(slot_reports, trial_slot_reports):
            continue

        bad_slots_before = len(_logical_bad_slot_indices(slot_reports))
        repaired.update(replacements)
        assembled = _assemble_selected_track_blocks(repaired)
        slot_reports = _profiled_decode_track_slot_reports(assembled.raw_track)
        applied_passes.append(
            SelectionRepairPass(
                slot_index=slot_index,
                candidate_block_numbers=_slot_overlapping_block_numbers(slot_index),
                changed_blocks=tuple((block_number, BIT_VOTE_CHANGE_INDEX) for block_number in sorted(replacements)),
                total_combinations=1,
                tried_combinations=1,
                bad_slots_before=bad_slots_before,
                bad_slots_after=len(_logical_bad_slot_indices(slot_reports)),
                kind=REPAIR_KIND_BIT_VOTE,
            )
        )
    return assembled, slot_reports, list(_logical_bad_slot_indices(slot_reports))


def _apply_desperate_repair_pass(
    bad_slots: list[int],
    *,
    progress: _RepairProgressDisplay,
    slot_reports: tuple[DecodedSector, ...],
    repaired: dict[int, DecodedBlock],
    candidate_blocks: dict[int, tuple[DecodedBlock, ...]],
    assembled: AssembledTrack,
    applied_passes: list[SelectionRepairPass],
    repair_budget: RepairBudget,
    repair_blocks: Sequence[str] | None = None,
) -> tuple[_SelectionRepairCandidate, ...]:
    per_slot_best: dict[int, _SelectionRepairCandidate] = {}
    for slot_index in bad_slots:
        progress.tick(slot_index)
        desperate_candidate = _find_desperate_repair_for_slot(
            slot_index=slot_index,
            slot_reports=slot_reports,
            selected_blocks=repaired,
            candidate_blocks=candidate_blocks,
            base_raw_track=assembled.raw_track,
            repair_budget=repair_budget,
            repair_blocks=repair_blocks,
        )
        if desperate_candidate is not None:
            existing = per_slot_best.get(slot_index)
            if existing is None or desperate_candidate.key < existing.key:
                per_slot_best[slot_index] = desperate_candidate

    merged = _merge_desperate_repairs(per_slot_best, repaired)
    for candidate in merged:
        repaired.update(candidate.replacements)
        applied_passes.append(
            SelectionRepairPass(
                slot_index=candidate.slot_index,
                candidate_block_numbers=_slot_overlapping_block_numbers(candidate.slot_index),
                changed_blocks=candidate.changed_blocks,
                total_combinations=candidate.total_combinations,
                tried_combinations=candidate.tried_combinations,
                bad_slots_before=candidate.bad_slots_before,
                bad_slots_after=candidate.bad_slots_after,
                kind=REPAIR_KIND_DESPERATE,
            )
        )
    return merged


def assemble_track_from_blocks(
    blocks: tuple[DecodedBlock, ...],
    *,
    repair: bool = True,
    desperate_repair: bool = False,
    repair_blocks: Sequence[str] | None = None,
    block_selection: BlockSelectionMode = "vbss",
    extra_candidate_blocks: tuple[DecodedBlock, ...] = (),
    repair_progress_prefix: str = "",
    quiet_repair: bool = False,
    repair_budget: RepairBudget | None = None,
    observation_groups: Sequence[Hashable | None] | None = None,
) -> AssembledTrack:
    selection = _build_track_block_selection(
        blocks,
        block_selection=block_selection,
        observation_groups=observation_groups,
    )
    candidate_blocks = _merge_extra_candidate_blocks(selection.candidate_blocks, extra_candidate_blocks)
    selected_blocks = dict(selection.selected_blocks)
    if repair:
        vote_groups = observation_groups
        build_voted_blocks = (
            (lambda: bit_vote_blocks(blocks, selection.selected_blocks, vote_groups))
            if vote_groups is not None and REPAIR_BLOCK_BIT_VOTE in normalize_repair_block_options(repair_blocks)
            else None
        )
        repaired_blocks, assembled, repair_report = _repair_selected_track_blocks(
            selected_blocks,
            candidate_blocks,
            desperate_repair=desperate_repair,
            repair_blocks=repair_blocks,
            repair_progress_prefix=repair_progress_prefix,
            quiet_repair=quiet_repair,
            repair_budget=repair_budget,
            build_voted_blocks=build_voted_blocks,
        )
    else:
        repaired_blocks, repair_report = selected_blocks, None
        assembled = _assemble_selected_track_blocks(repaired_blocks)
    return AssembledTrack(
        raw_track=assembled.raw_track,
        present_blocks=assembled.present_blocks,
        missing_blocks=assembled.missing_blocks,
        repair_report=repair_report,
        selected_blocks=repaired_blocks,
        candidate_blocks=candidate_blocks,
    )


def _dos_crc_bad_slots(raw_track: bytes, track_nr: int) -> list[int]:
    """Return slot indices whose MFM checksum is OK but DOS CRC fails."""
    slot_reports = _profiled_decode_track_slot_reports(raw_track)
    return _dos_crc_bad_slots_from_reports(slot_reports, track_nr)


def _sector_has_bad_dos_crc(track_nr: int, sector: DecodedSector) -> bool:
    if not sector.checksum_ok:
        return False
    if not (0 <= sector.sector_nr < SECTORS_PER_TRACK):
        return False
    block_index = track_nr * SECTORS_PER_TRACK + sector.sector_nr
    verification = verify_dos_sector(block_index, sector.payload)
    return verification.checked and not verification.checksum_ok


def _dos_crc_bad_slots_from_reports(
    slot_reports: tuple[DecodedSector, ...],
    track_nr: int,
) -> list[int]:
    bad_slots: list[int] = []
    for slot_index, sector in enumerate(slot_reports):
        if _sector_has_bad_dos_crc(track_nr, sector):
            bad_slots.append(slot_index)
    return bad_slots


def _find_dos_crc_repair_for_slot(
    *,
    slot_index: int,
    selected_blocks: dict[int, DecodedBlock],
    candidate_blocks: dict[int, tuple[DecodedBlock, ...]],
    base_raw_track: bytes,
    base_slot_reports: tuple[DecodedSector, ...],
    track_nr: int,
    base_dos_bad_slots: frozenset[int],
    repair_budget: RepairBudget,
) -> _SelectionRepairCandidate | None:
    """Try alternative block candidates to fix a DOS CRC failure while keeping MFM OK."""
    block_numbers, candidate_lists, combination_count = _collect_repair_choices_for_slot(
        slot_index,
        selected_blocks,
        candidate_blocks,
        repair_budget=repair_budget,
    )
    if combination_count > repair_budget.max_combinations:
        return None

    if not block_numbers or combination_count <= 1:
        return None

    best: _SelectionRepairCandidate | None = None
    tried_combinations = 0
    base_dos_bad_count = len(base_dos_bad_slots)
    for choice_indices in _iter_repair_choice_indices(tuple(candidate_lists)):
        tried_combinations += 1

        trial_raw_track = bytearray(base_raw_track)
        replacements: dict[int, DecodedBlock] = {}
        changed_blocks = 0
        rank_penalty = 0
        changed_block_entries: list[tuple[int, int]] = []
        changed_block_numbers: list[int] = []
        for block_number, entries, choice_index in zip(block_numbers, candidate_lists, choice_indices, strict=True):
            rank_penalty += choice_index
            chosen = entries[choice_index]
            replacements[block_number] = chosen
            if chosen is not selected_blocks[block_number]:
                changed_blocks += 1
                changed_block_entries.append((block_number, choice_index))
                changed_block_numbers.append(block_number)
                _profiled_decode_block_into_track(trial_raw_track, chosen)

        if not changed_block_numbers:
            continue

        trial_slot_reports = _profiled_decode_track_slot_reports_for_indices(
            bytes(trial_raw_track),
            _slot_indices_overlapping_blocks(tuple(changed_block_numbers)),
        )
        if _dos_crc_trial_breaks_good_slot(
            slot_index=slot_index,
            base_slot_reports=base_slot_reports,
            trial_slot_reports=trial_slot_reports,
        ):
            continue

        trial_dos_bad = base_dos_bad_count
        for changed_slot_index, trial_sector in trial_slot_reports.items():
            was_bad = changed_slot_index in base_dos_bad_slots
            is_bad = _sector_has_bad_dos_crc(track_nr, trial_sector)
            if was_bad and not is_bad:
                trial_dos_bad -= 1
            elif not was_bad and is_bad:
                trial_dos_bad += 1
        if trial_dos_bad >= base_dos_bad_count:
            continue

        key = (trial_dos_bad, rank_penalty, changed_blocks)
        candidate = _SelectionRepairCandidate(
            slot_index=slot_index,
            key=key,
            replacements=replacements,
            changed_blocks=tuple(changed_block_entries),
            total_combinations=combination_count - 1,
            tried_combinations=tried_combinations,
            bad_slots_before=base_dos_bad_count,
            bad_slots_after=trial_dos_bad,
        )
        if trial_dos_bad == 0:
            return candidate
        if best is None or candidate.key < best.key:
            best = candidate

    return best


def _dos_crc_trial_breaks_good_slot(
    *,
    slot_index: int,
    base_slot_reports: tuple[DecodedSector, ...],
    trial_slot_reports: dict[int, DecodedSector],
) -> bool:
    if not trial_slot_reports[slot_index].checksum_ok:
        return True
    return _trial_breaks_good_slot(base_slot_reports, trial_slot_reports)


def dos_crc_repair_track(
    raw_track: bytes,
    selected_blocks: dict[int, DecodedBlock],
    candidate_blocks: dict[int, tuple[DecodedBlock, ...]],
    track_nr: int,
    *,
    repair_progress_prefix: str = "",
    repair_budget: RepairBudget | None = None,
    quiet_repair: bool = False,
    return_selected_blocks: bool = False,
) -> tuple[bytes, SelectionRepairReport | None] | tuple[bytes, SelectionRepairReport | None, dict[int, DecodedBlock]]:
    """Attempt to fix sectors that pass MFM but fail AmigaDOS CRC.

    Tries alternative VBS block candidates for each DOS-CRC-bad sector slot,
    accepting swaps that keep MFM valid and reduce the DOS CRC failure count.

    Returns the (possibly improved) raw_track and a repair report, or None if
    no repairs were applied.
    """
    if repair_budget is None:
        repair_budget = RepairBudget()
    previous_partial_slot_decode_cache = _get_partial_slot_decode_cache_state()
    _set_active_partial_slot_decode_cache({})

    try:
        base_slot_reports = _profiled_decode_track_slot_reports(raw_track)
        bad_slots = _dos_crc_bad_slots_from_reports(base_slot_reports, track_nr)
        if not bad_slots:
            if return_selected_blocks:
                return raw_track, None, dict(selected_blocks)
            return raw_track, None

        repaired = dict(selected_blocks)
        current_track = bytearray(raw_track)
        applied_passes: list[SelectionRepairPass] = []

        total_work = len(bad_slots) * repair_budget.dos_crc_max_passes
        progress = _RepairProgressDisplay(total_work, prefix=repair_progress_prefix, quiet=quiet_repair)

        for _ in range(repair_budget.dos_crc_max_passes):
            base_raw_track = bytes(current_track)
            base_slot_reports = _profiled_decode_track_slot_reports(base_raw_track)
            bad_slots = _dos_crc_bad_slots_from_reports(base_slot_reports, track_nr)
            if not bad_slots:
                break

            best_repair: _SelectionRepairCandidate | None = None
            for slot_index in bad_slots:
                progress.tick(slot_index)
                repair = _find_dos_crc_repair_for_slot(
                    slot_index=slot_index,
                    selected_blocks=repaired,
                    candidate_blocks=candidate_blocks,
                    base_raw_track=base_raw_track,
                    base_slot_reports=base_slot_reports,
                    track_nr=track_nr,
                    base_dos_bad_slots=frozenset(bad_slots),
                    repair_budget=repair_budget,
                )
                if repair is not None and (best_repair is None or repair.key < best_repair.key):
                    best_repair = repair

            if best_repair is None:
                break

            repaired.update(best_repair.replacements)
            # Re-assemble the affected blocks into the track
            for block_number in best_repair.replacements:
                _decode_block_into_track(current_track, repaired[block_number])
            applied_passes.append(
                SelectionRepairPass(
                    slot_index=best_repair.slot_index,
                    candidate_block_numbers=_slot_overlapping_block_numbers(best_repair.slot_index),
                    changed_blocks=best_repair.changed_blocks,
                    total_combinations=best_repair.total_combinations,
                    tried_combinations=best_repair.tried_combinations,
                    bad_slots_before=best_repair.bad_slots_before,
                    bad_slots_after=best_repair.bad_slots_after,
                    kind=REPAIR_KIND_DOS_CRC,
                )
            )

        progress.close()

        if not applied_passes:
            if return_selected_blocks:
                return raw_track, None, repaired
            return raw_track, None

        report = SelectionRepairReport(
            applied_passes=tuple(applied_passes),
            skipped_slots=(),
            budget=repair_budget,
        )
        if return_selected_blocks:
            return bytes(current_track), report, repaired
        return bytes(current_track), report
    finally:
        _set_active_partial_slot_decode_cache(previous_partial_slot_decode_cache)


def find_checksum_valid_track_variants(
    raw_track: bytes,
    selected_blocks: dict[int, DecodedBlock],
    candidate_blocks: dict[int, tuple[DecodedBlock, ...]],
    *,
    track_nr: int | None = None,
    verify_amiga_dos: bool = False,
    repair_budget: RepairBudget | None = None,
    max_variants: int | None = 8,
    require_score_tie: bool = True,
    min_alternative_observations: int = 2,
    skip_score_tie_variants: bool = False,
) -> tuple[ChecksumTrackVariant, ...]:
    """Enumerate bounded checksum-valid alternatives to an already-clean track."""
    if repair_budget is None:
        repair_budget = RepairBudget()
    if max_variants is not None and max_variants <= 0:
        return ()

    base_sectors = _decode_track_slot_reports(raw_track)
    if any(not sector.checksum_ok for sector in base_sectors):
        return ()
    if verify_amiga_dos and track_nr is not None and _dos_crc_bad_slots(raw_track, track_nr):
        return ()

    variants: list[ChecksumTrackVariant] = []
    seen_raw_tracks = {raw_track}

    for slot_index in range(SECTORS_PER_TRACK):
        block_numbers, candidate_lists = _collect_checksum_variant_candidates(
            slot_index,
            selected_blocks,
            candidate_blocks,
            repair_budget=repair_budget,
            require_score_tie=require_score_tie,
            min_alternative_observations=min_alternative_observations,
        )

        if not block_numbers:
            continue

        for choice_indices in _iter_repair_choice_indices(tuple(candidate_lists)):
            if skip_score_tie_variants and _is_score_tie_variant_choice(
                block_numbers,
                candidate_lists,
                choice_indices,
                selected_blocks,
            ):
                continue

            trial_raw_track = bytearray(raw_track)
            changed_blocks: list[tuple[int, int]] = []

            for block_number, entries, choice_index in zip(block_numbers, candidate_lists, choice_indices, strict=True):
                chosen = entries[choice_index]
                if chosen is selected_blocks[block_number]:
                    continue
                changed_blocks.append((block_number, choice_index))
                _decode_block_into_track(trial_raw_track, chosen)

            if not changed_blocks:
                continue

            trial_raw_bytes = bytes(trial_raw_track)
            if trial_raw_bytes in seen_raw_tracks:
                continue
            seen_raw_tracks.add(trial_raw_bytes)

            trial_sectors, changed_slot_indices = _validate_checksum_variant_track(
                trial_raw_bytes,
                base_sectors,
                changed_block_numbers=tuple(block_number for block_number, _ in changed_blocks),
                verify_amiga_dos=verify_amiga_dos,
                track_nr=track_nr,
            )
            if trial_sectors is None or not changed_slot_indices:
                continue

            variants.append(
                ChecksumTrackVariant(
                    raw_track=trial_raw_bytes,
                    sectors=trial_sectors,
                    changed_blocks=tuple(changed_blocks),
                    changed_slot_indices=changed_slot_indices,
                )
            )
            if max_variants is not None and len(variants) >= max_variants:
                return tuple(variants)

    return tuple(variants)


def _is_score_tie_variant_choice(
    block_numbers: list[int],
    candidate_lists: list[tuple[DecodedBlock, ...]],
    choice_indices: tuple[int, ...],
    selected_blocks: dict[int, DecodedBlock],
) -> bool:
    for block_number, entries, choice_index in zip(block_numbers, candidate_lists, choice_indices, strict=True):
        chosen = entries[choice_index]
        current = selected_blocks[block_number]
        if chosen is current:
            continue
        if block_candidate_score(chosen) != block_candidate_score(current):
            return False
    return True


def _collect_checksum_variant_candidates(
    slot_index: int,
    selected_blocks: dict[int, DecodedBlock],
    candidate_blocks: dict[int, tuple[DecodedBlock, ...]],
    *,
    repair_budget: RepairBudget,
    require_score_tie: bool,
    min_alternative_observations: int,
) -> tuple[list[int], list[tuple[DecodedBlock, ...]]]:
    block_numbers: list[int] = []
    candidate_lists: list[tuple[DecodedBlock, ...]] = []
    combination_count = 1

    for block_number in _slot_overlapping_block_numbers(slot_index):
        current = selected_blocks.get(block_number)
        if current is None:
            continue
        current_score = block_candidate_score(current)
        valid_entries = tuple(
            entry
            for entry in candidate_blocks.get(block_number, ())
            if entry.normalized_checksum_matches
            and (not require_score_tie or block_candidate_score(entry) == current_score)
        )
        entries = _ambiguity_candidates_for_block(
            current,
            valid_entries,
            max_candidates_per_block=repair_budget.max_candidates_per_block,
            min_alternative_observations=min_alternative_observations,
        )
        if not entries:
            continue
        block_numbers.append(block_number)
        candidate_lists.append(entries)
        combination_count *= len(entries)
        if combination_count > repair_budget.max_combinations:
            return [], []

    return block_numbers, candidate_lists


def _validate_checksum_variant_track(
    trial_raw_bytes: bytes,
    base_sectors: tuple[DecodedSector, ...],
    *,
    changed_block_numbers: tuple[int, ...],
    verify_amiga_dos: bool,
    track_nr: int | None,
) -> tuple[tuple[DecodedSector, ...] | None, tuple[int, ...]]:
    changed_slot_reports = _decode_track_slot_reports_for_indices(
        trial_raw_bytes,
        _slot_indices_overlapping_blocks(changed_block_numbers),
    )
    if any(not sector.checksum_ok for sector in changed_slot_reports.values()):
        return None, ()

    if verify_amiga_dos and track_nr is not None:
        for sector in changed_slot_reports.values():
            if _sector_has_bad_dos_crc(track_nr, sector):
                return None, ()

    changed_slot_indices = tuple(
        index
        for index, trial_sector in changed_slot_reports.items()
        for base_sector in (base_sectors[index],)
        if (
            base_sector.sector_nr != trial_sector.sector_nr
            or base_sector.track_nr != trial_sector.track_nr
            or base_sector.payload != trial_sector.payload
        )
    )
    trial_sectors = list(base_sectors)
    for index, trial_sector in changed_slot_reports.items():
        trial_sectors[index] = trial_sector
    return tuple(trial_sectors), changed_slot_indices


def detect_track_nr_from_raw(raw_track: bytes) -> int | None:
    """Extract track_nr from sector headers using majority vote.

    Performs sync injection and decodes the info longword of each sector slot.
    Only slots whose MFM header checksum is valid are trusted.
    Returns None if no valid header found.
    """
    min_len = SECTOR_SIZE * SECTORS_PER_TRACK + 4
    if len(raw_track) < min_len:
        return None
    patched = bytearray(raw_track)
    sync_long = ((SYNC << 16) | SYNC).to_bytes(4, "big")

    good_nrs: list[int] = []  # track_nrs from slots with valid header checksum
    all_nrs: list[int] = []  # track_nrs from all slots
    for sector_index in range(SECTORS_PER_TRACK):
        offset = sector_index * SECTOR_SIZE
        patched[offset : offset + 4] = sync_long
        # Decode info longword: odd at [4:8], even at [8:12]
        odd = int.from_bytes(patched[offset + 4 : offset + 8], "big")
        even = int.from_bytes(patched[offset + 8 : offset + 12], "big")
        info = ((odd & 0x55555555) << 1) | (even & 0x55555555)
        track_nr = (info >> 16) & 0xFF
        if not (0 <= track_nr < 160):
            continue
        all_nrs.append(track_nr)
        # Verify header checksum: XOR of odd/even longwords in [4:44] range
        hdr_xor = 0
        for lw_offset in range(offset + 4, offset + 44, 4):
            hdr_xor ^= int.from_bytes(patched[lw_offset : lw_offset + 4], "big")
        hdr_xor &= 0x55555555
        stored_odd = int.from_bytes(patched[offset + 44 : offset + 48], "big")
        stored_even = int.from_bytes(patched[offset + 48 : offset + 52], "big")
        stored_hdr = ((stored_odd & 0x55555555) << 1) | (stored_even & 0x55555555)
        expected_hdr = hdr_xor  # after masking with 0x55555555 this equals the decoded checksum
        if expected_hdr == stored_hdr:
            good_nrs.append(track_nr)

    if not good_nrs:
        return None
    return Counter(good_nrs).most_common(1)[0][0]


def inject_sector_sync_words(raw_track: bytes) -> bytes:
    if len(raw_track) < SECTOR_SIZE * SECTORS_PER_TRACK + 4:
        raise ValueError(
            f"expected at least {SECTOR_SIZE * SECTORS_PER_TRACK + 4} raw track bytes, got {len(raw_track)}"
        )

    patched = bytearray(raw_track)
    sync_long = ((SYNC << 16) | SYNC).to_bytes(4, "big")
    for sector_index in range(SECTORS_PER_TRACK):
        offset = sector_index * SECTOR_SIZE
        patched[offset : offset + 4] = sync_long

    tail_source = int.from_bytes(
        patched[SECTOR_SIZE * SECTORS_PER_TRACK - 4 : SECTOR_SIZE * SECTORS_PER_TRACK - 2], "big"
    )
    # Rebuild the final word from the previous bit so the sector gap resumes the MFM idle
    # pattern cleanly after the injected sync longword.
    tail_word = ((tail_source & 0x0001) << 15) ^ 0xAAAA
    patched[SECTOR_SIZE * SECTORS_PER_TRACK - 2 : SECTOR_SIZE * SECTORS_PER_TRACK] = tail_word.to_bytes(2, "big")
    return bytes(patched)


def _sector_header_checksum_ok(raw_sector: bytes) -> bool:
    stored = _decode_odd_even_long(raw_sector[44:48], raw_sector[48:52])
    checksum = 0
    for offset in range(4, 44, 4):
        checksum ^= int.from_bytes(raw_sector[offset : offset + 4], "big")
    return (checksum & 0x55555555) == stored


def _with_position_sector_numbers(track_with_sync: bytes, slot_sectors: list[DecodedSector]) -> list[DecodedSector]:
    """Renumber data-valid slots whose header checksum fails and whose number disagrees with the slot position.

    A track is written as consecutive sectors, so the header-valid slots fix the sector of every position.
    A corrupted header can still carry a valid data checksum; its sector number is then not evidence, while
    the position is (q40, with and without repair: 3 of 3 such slots held the sector of their position).
    The caller reports the renumbered sectors as unconfirmed.
    """
    header_ok = [
        _sector_header_checksum_ok(track_with_sync[slot * SECTOR_SIZE : (slot + 1) * SECTOR_SIZE])
        for slot in range(len(slot_sectors))
    ]
    starts = Counter(
        (sector.sector_nr - slot) % SECTORS_PER_TRACK
        for slot, sector in enumerate(slot_sectors)
        if header_ok[slot] and 0 <= sector.sector_nr < SECTORS_PER_TRACK
    ).most_common(2)
    if not starts or (len(starts) > 1 and starts[0][1] == starts[1][1]):
        return slot_sectors
    start = starts[0][0]
    track_nrs = Counter(sector.track_nr for slot, sector in enumerate(slot_sectors) if header_ok[slot]).most_common(1)
    renumbered = list(slot_sectors)
    for slot, sector in enumerate(slot_sectors):
        position_sector = (start + slot) % SECTORS_PER_TRACK
        if header_ok[slot] or not sector.checksum_ok or sector.sector_nr == position_sector:
            continue
        renumbered[slot] = replace(sector, sector_nr=position_sector, track_nr=track_nrs[0][0], position_inferred=True)
    return renumbered


def decode_track_sectors(raw_track: bytes, *, position_numbers: bool = False) -> tuple[DecodedSector, ...]:
    """Sectors of a raw track by sector number.

    ``position_numbers`` renumbers corrupted headers from the slot position. Only the final Phase 2 track of
    one merged block set may use it: a Phase 1 window can mix blocks of two tracks, so its slots are not one
    consecutive sequence, and its track-number counts must stay on the header values.
    """
    track_with_sync = inject_sector_sync_words(raw_track)
    slot_sectors = [
        decode_sector_payload(track_with_sync[slot * SECTOR_SIZE : (slot + 1) * SECTOR_SIZE])
        for slot in range(SECTORS_PER_TRACK)
    ]
    if position_numbers:
        slot_sectors = _with_position_sector_numbers(track_with_sync, slot_sectors)
    by_sector_nr: dict[int, DecodedSector] = {}
    track_nr = 0
    for sector in slot_sectors:
        if 0 <= sector.sector_nr < SECTORS_PER_TRACK:
            existing = by_sector_nr.get(sector.sector_nr)
            if existing is None or (sector.checksum_ok and not existing.checksum_ok):
                by_sector_nr[sector.sector_nr] = sector
            if 0 <= sector.track_nr < 160:
                track_nr = sector.track_nr

    # Use fixed-size marker only for sectors not decoded at all.
    missing_payload = bad_sector_marker_bytes(512)
    result: list[DecodedSector] = []
    for sector_nr in range(SECTORS_PER_TRACK):
        if sector_nr in by_sector_nr:
            result.append(by_sector_nr[sector_nr])
        else:
            result.append(
                DecodedSector(sector_nr=sector_nr, track_nr=track_nr, payload=missing_payload, checksum_ok=False)
            )
    return tuple(result)


def mfm_data_checksum(payload: bytes) -> int:
    if len(payload) != 512:
        raise ValueError(f"expected 512 payload bytes, got {len(payload)}")
    checksum = 0
    mask = 0x55555555
    for offset in range(0, len(payload), 4):
        value = int.from_bytes(payload[offset : offset + 4], "big")
        checksum ^= ((value >> 1) & mask) ^ (value & mask)
    return checksum & mask


def _decode_odd_even_long(odd_bytes: bytes, even_bytes: bytes) -> int:
    mask = 0x55555555
    odd = int.from_bytes(odd_bytes, "big")
    even = int.from_bytes(even_bytes, "big")
    return ((odd & mask) << 1) | (even & mask)


def decode_sector_payload(raw_sector: bytes) -> DecodedSector:
    """Decode one Amiga MFM sector using standard odd/even longword interleave.

    Standard Amiga MFM sector layout (offsets from sector start):
      [0:4]   SYNC ($44894489)
      [4:8]   info odd,  [8:12]  info even  -> (type, track, sector, sectors_to_end)
      [12:28] label odd, [28:44] label even -> 16-byte sector label
      [44:48] header checksum odd, [48:52] header checksum even
      [52:56] data checksum odd,   [56:60] data checksum even
      [60:572]  data odd  (512 bytes)
      [572:1084] data even (512 bytes)
    """
    if len(raw_sector) < SECTOR_SIZE:
        raise ValueError(f"expected at least {SECTOR_SIZE} bytes, got {len(raw_sector)}")

    stored_data_checksum = _decode_odd_even_long(raw_sector[52:56], raw_sector[56:60])
    if using_native_mfm_decoder():
        sector_nr, track_nr, payload, checksum_ok = _c_decode_sector(raw_sector)
        return DecodedSector(
            sector_nr=sector_nr,
            track_nr=track_nr,
            payload=payload,
            checksum_ok=checksum_ok,
            stored_data_checksum=stored_data_checksum,
        )

    info = _decode_odd_even_long(raw_sector[4:8], raw_sector[8:12])
    track_nr = (info >> 16) & 0xFF
    sector_nr = (info >> 8) & 0xFF

    data_odd = raw_sector[60:572]
    data_even = raw_sector[572:1084]

    payload = bytearray(512)
    actual_data_checksum = 0
    for index in range(128):
        odd_lw = int.from_bytes(data_odd[index * 4 : (index + 1) * 4], "big")
        even_lw = int.from_bytes(data_even[index * 4 : (index + 1) * 4], "big")
        actual_data_checksum ^= odd_lw ^ even_lw
        val = ((odd_lw & 0x55555555) << 1) | (even_lw & 0x55555555)
        payload[index * 4 : (index + 1) * 4] = val.to_bytes(4, "big")

    checksum_ok = (actual_data_checksum & 0x55555555) == stored_data_checksum

    return DecodedSector(
        sector_nr=sector_nr,
        track_nr=track_nr,
        payload=bytes(payload),
        checksum_ok=checksum_ok,
        stored_data_checksum=stored_data_checksum,
    )
