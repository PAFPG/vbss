from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass

from . import constants as _constants
from .block_decode import DecodedBlock
from .constants import BLOCKS_PER_TRACK
from .floppy_restore import assemble_track_from_blocks, detect_track_nr_from_raw

FramePhase = tuple[int, int]


def _report_slot_count(report: object) -> int:
    block_count = getattr(report, "block_count", None)
    if isinstance(block_count, int):
        return block_count
    return len(getattr(report, "blocks", ()))


def frame_phase(slot_blocks: Sequence[DecodedBlock]) -> FramePhase | None:
    """Return ``(frame_base, slot_rotation)`` of one decoded frame.

    Every VBS data frame stores ``frame_base + ((slot + rotation) % BLOCKS_PER_FRAME)``
    in each slot. ``frame_base`` identifies the frame inside a repeat and ``rotation``
    identifies the repeat, so the pair is unique for every frame of one track pass.
    At least two slots must agree; otherwise the phase is unknown.
    """
    blocks_per_frame = _constants.BLOCKS_PER_FRAME
    votes: Counter[FramePhase] = Counter()
    for slot_index, block in enumerate(slot_blocks):
        if not block.normalized_header_is_expected:
            continue
        block_number = block.normalized_block_number
        if not 0 <= block_number < BLOCKS_PER_TRACK:
            continue
        rotation = (block_number - slot_index) % blocks_per_frame
        votes[(block_number - ((slot_index + rotation) % blocks_per_frame), rotation)] += 1
    if not votes:
        return None
    phase, count = votes.most_common(1)[0]
    return phase if count >= 2 else None


def split_track_passes(
    phases: Sequence[FramePhase | None],
    frame_numbers: Sequence[int],
) -> tuple[list[list[int]], list[int]]:
    """Split the frames of one track dump, in capture order, into track passes.

    A pass ends when a phase repeats or when a frame of the last repeat (rotation 0) is
    followed by a frame of another repeat. A frame repeating the phase of the frame
    right before it is a duplicated capture of the same VBS frame; it stays in the pass
    and shares that frame's group key.

    Returns the passes as lists of frame positions and the group key of every frame.
    """
    passes: list[list[int]] = [[]]
    seen_phases: set[FramePhase] = set()
    group_keys: list[int] = list(frame_numbers)
    previous_phase: FramePhase | None = None
    for position, phase in enumerate(phases):
        if phase is not None and phase == previous_phase and passes[-1]:
            group_keys[position] = group_keys[passes[-1][-1]]
            passes[-1].append(position)
            continue
        starts_new_pass = phase is not None and (
            phase in seen_phases or (previous_phase is not None and previous_phase[1] == 0 and phase[1] != 0)
        )
        if starts_new_pass and passes[-1]:
            passes.append([])
            seen_phases = set()
        passes[-1].append(position)
        if phase is not None:
            seen_phases.add(phase)
            previous_phase = phase
    return [track_pass for track_pass in passes if track_pass], group_keys


def _pass_track_nr(pass_blocks: tuple[DecodedBlock, ...]) -> int | None:
    assembled = assemble_track_from_blocks(pass_blocks, repair=False)
    return detect_track_nr_from_raw(assembled.raw_track)


@dataclass(frozen=True)
class FrameBlockProvenance:
    """Per-block provenance of one track dump's candidate list.

    ``groups[i]`` is the confirmation group of block ``i`` (``None`` when the block
    cannot confirm a payload) and ``foreign[i]`` is True when the block was decoded
    from a track pass of another track.
    """

    groups: tuple[Hashable | None, ...]
    foreign: tuple[bool, ...]
    frame_tracks: tuple[tuple[int, int | None], ...] = ()


def classify_frame_blocks(
    frame_reports: Iterable[object],
    *,
    blocks: Sequence[DecodedBlock],
    track_nr: int | None,
    block_count: int | None = None,
    source_key: Hashable | None = None,
) -> FrameBlockProvenance:
    """Classify every block index of one track dump by the source frame it came from.

    ``blocks`` must be aligned with the reports' ``start_index`` values. A frame report
    owns the blocks from its ``start_index`` up to the next report's ``start_index``,
    which keeps jitter variants of one frame (stored after its primary slots) in the
    same group; the last report owns only its own slots. The frames are split into track
    passes and every pass is assembled on its own to read its track number from sector
    headers with a valid header checksum.

    Confirmation groups: only frames of a pass whose track number equals ``track_nr``
    confirm payloads. Frames of another track's pass, of a pass without a recognisable
    track number, blocks outside every frame range (appended block-number remap
    candidates, blocks whose frame report was not serialized) and every block when
    ``track_nr`` is unknown get ``None``.

    Foreign blocks: blocks of a pass whose recognised track number differs from
    ``track_nr``. This needs a pass that confirms ``track_nr``; without one the dump's
    own data cannot be told apart and no block is foreign.

    ``block_count`` extends the result for candidates appended after ``blocks``.
    ``source_key`` separates frame numbers of different input dumps.
    """
    total_count = len(blocks) if block_count is None else block_count
    groups: list[Hashable | None] = [None] * total_count
    foreign = [False] * total_count
    if track_nr is None:
        return FrameBlockProvenance(tuple(groups), tuple(foreign))

    ordered = sorted(frame_reports, key=lambda report: report.start_index)
    ranges: list[range] = []
    for position, report in enumerate(ordered):
        start = max(0, report.start_index)
        is_last = position + 1 == len(ordered)
        stop = start + _report_slot_count(report) if is_last else ordered[position + 1].start_index
        ranges.append(range(start, min(stop, len(blocks), total_count)))

    phases = [
        frame_phase(blocks[report.start_index : report.start_index + _report_slot_count(report)]) for report in ordered
    ]
    passes, group_keys = split_track_passes(phases, [report.frame_number for report in ordered])
    other_track_passes: list[list[int]] = []
    frame_tracks: list[tuple[int, int | None]] = []
    for track_pass in passes:
        pass_blocks = tuple(blocks[block_index] for position in track_pass for block_index in ranges[position])
        pass_track_nr = _pass_track_nr(pass_blocks) if pass_blocks else None
        frame_tracks.extend((ordered[position].frame_number, pass_track_nr) for position in track_pass)
        if pass_track_nr is None:
            continue
        if pass_track_nr != track_nr:
            other_track_passes.append(track_pass)
            continue
        for position in track_pass:
            group_key = group_keys[position]
            group = group_key if source_key is None else (source_key, group_key)
            for block_index in ranges[position]:
                groups[block_index] = group

    own_pass_found = any(group is not None for group in groups)
    if own_pass_found:
        for track_pass in other_track_passes:
            for position in track_pass:
                for block_index in ranges[position]:
                    foreign[block_index] = True
    return FrameBlockProvenance(tuple(groups), tuple(foreign), tuple(frame_tracks))


def observation_groups_from_frame_reports(
    frame_reports: Iterable[object],
    *,
    blocks: Sequence[DecodedBlock],
    track_nr: int | None,
    block_count: int | None = None,
    source_key: Hashable | None = None,
) -> tuple[Hashable | None, ...]:
    """Return only the confirmation groups of :func:`classify_frame_blocks`."""
    return classify_frame_blocks(
        frame_reports,
        blocks=blocks,
        track_nr=track_nr,
        block_count=block_count,
        source_key=source_key,
    ).groups
