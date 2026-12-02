"""Unit tests for independent-confirmation block selection (_observation_groups.py)."""

from __future__ import annotations

from dataclasses import dataclass

from vbsdecode import _observation_groups, _vbs_merge
from vbsdecode import constants as _constants
from vbsdecode._observation_groups import (
    classify_frame_blocks,
    frame_phase,
    observation_groups_from_frame_reports,
    split_track_passes,
)
from vbsdecode._vbs_dump_codec import VbsFrameReport, VbsTrackDump
from vbsdecode.block_decode import DecodedBlock, MatchResult
from vbsdecode.constants import HEADERSYNC0
from vbsdecode.floppy_restore import (
    FOREIGN_TRACK_PASS_REASON,
    describe_track_block_selection,
    select_best_track_blocks,
)


def _block(block_number: int, fill: int = 0, *, checksum_ok: bool = True) -> DecodedBlock:
    data = bytes([fill]) * 64
    block_high = block_number >> 8
    block_low = block_number & 0xFF
    checksum = (block_high + block_low + sum(data)) & 0xFF
    if not checksum_ok:
        checksum ^= 0xFF
    return DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 0),
        checksum=MatchResult(checksum, 0),
        block_high=MatchResult(block_high, 0),
        block_low=MatchResult(block_low, 0),
        data=data,
    )


def _frame(frame_base: int, rotation: int, fill: int = 0) -> tuple[DecodedBlock, ...]:
    slots = _constants.BLOCKS_PER_FRAME
    return tuple(_block(frame_base + ((slot + rotation) % slots), fill) for slot in range(slots))


def _fake_pass_track_nr(pass_blocks: tuple[DecodedBlock, ...]) -> int:
    """Test tracks store their track number in the payload fill byte."""
    return pass_blocks[0].normalized_data[0]


@dataclass(frozen=True)
class _Report:
    frame_number: int
    start_index: int
    block_count: int


def _selected_fill(blocks: tuple[DecodedBlock, ...], groups: tuple[object, ...] | None) -> int:
    (selected,) = select_best_track_blocks(blocks, observation_groups=groups)
    return selected.normalized_data[0]


def test_selection_prefers_payload_confirmed_by_more_source_frames() -> None:
    blocks = (_block(7, 0x11), _block(7, 0x22), _block(7, 0x22))

    assert _selected_fill(blocks, None) == 0x11
    assert _selected_fill(blocks, (1, 2, 3)) == 0x22


def test_decodes_of_one_source_frame_confirm_once() -> None:
    blocks = (_block(7, 0x11), _block(7, 0x11), _block(7, 0x22), _block(7, 0x22))

    assert _selected_fill(blocks, (1, 1, 2, 3)) == 0x22


def test_blocks_without_known_source_frame_do_not_confirm() -> None:
    blocks = (_block(7, 0x11), _block(7, 0x22), _block(7, 0x22))

    assert _selected_fill(blocks, (1, None, None)) == 0x11


def test_block_checksum_still_outranks_confirmations() -> None:
    blocks = (_block(7, 0x11), _block(7, 0x22, checksum_ok=False), _block(7, 0x22, checksum_ok=False))

    assert _selected_fill(blocks, (1, 2, 3)) == 0x11


def test_selection_infos_follow_confirmed_payload() -> None:
    blocks = (_block(7, 0x11), _block(7, 0x22), _block(7, 0x22))

    infos = describe_track_block_selection(blocks, observation_groups=(1, 2, 3))

    assert [info.selected for info in infos] == [False, True, False]


def test_frame_phase_reads_frame_base_and_slot_rotation() -> None:
    assert frame_phase(_frame(32, 10)) == (32, 10)
    assert frame_phase(_frame(80, 0)[:1]) is None


def test_split_track_passes_starts_new_pass_after_last_repeat_or_repeated_phase() -> None:
    own_pass = [(0, 11), (16, 11), (0, 0), (16, 0)]
    next_track = [(0, 6), (16, 6), (0, 11)]

    passes, group_keys = split_track_passes(own_pass + next_track, list(range(100, 107)))

    assert passes == [[0, 1, 2, 3], [4, 5, 6]]
    assert group_keys == list(range(100, 107))


def test_split_track_passes_merges_duplicated_capture_frames() -> None:
    passes, group_keys = split_track_passes([(0, 10), (0, 10), (16, 10)], [5, 6, 7])

    assert passes == [[0, 1, 2]]
    assert group_keys == [5, 5, 7]


def test_observation_groups_only_confirm_from_passes_of_the_dump_track(monkeypatch) -> None:
    monkeypatch.setattr(_observation_groups, "_pass_track_nr", _fake_pass_track_nr)
    own = _frame(0, 11, fill=7) + _frame(0, 0, fill=7)
    neighbour = _frame(0, 6, fill=8)
    blocks = own + neighbour
    reports = (_Report(40, 0, 16), _Report(41, 16, 16), _Report(42, 32, 16))

    groups = observation_groups_from_frame_reports(reports, blocks=blocks, track_nr=7)

    assert groups == (40,) * 16 + (41,) * 16 + (None,) * 16


def test_observation_groups_need_a_known_track_number(monkeypatch) -> None:
    monkeypatch.setattr(_observation_groups, "_pass_track_nr", _fake_pass_track_nr)
    blocks = _frame(0, 10, fill=7)

    groups = observation_groups_from_frame_reports((_Report(40, 0, 16),), blocks=blocks, track_nr=None)

    assert groups == (None,) * 16


def test_observation_groups_cover_jitter_variants_and_leave_remaps_unknown(monkeypatch) -> None:
    monkeypatch.setattr(_observation_groups, "_pass_track_nr", _fake_pass_track_nr)
    first = _frame(0, 10, fill=7)
    second = _frame(16, 10, fill=7)
    variant = (_block(3, 7),)
    blocks = first + variant + second
    reports = (_Report(40, 0, len(first)), _Report(41, len(first) + len(variant), len(second)))

    groups = observation_groups_from_frame_reports(reports, blocks=blocks, track_nr=7, block_count=len(blocks) + 1)

    assert groups[: len(first) + 1] == (40,) * (len(first) + 1)
    assert groups[len(first) + 1 : len(blocks)] == (41,) * len(second)
    assert groups[len(blocks)] is None


def test_observation_groups_separate_input_dumps(monkeypatch) -> None:
    monkeypatch.setattr(_observation_groups, "_pass_track_nr", _fake_pass_track_nr)
    blocks = _frame(0, 10, fill=7)

    groups = observation_groups_from_frame_reports(
        (_Report(40, 0, len(blocks)),), blocks=blocks, track_nr=7, source_key=2
    )

    assert set(groups) == {(2, 40)}


def test_classify_marks_blocks_of_another_track_pass_as_foreign(monkeypatch) -> None:
    monkeypatch.setattr(_observation_groups, "_pass_track_nr", _fake_pass_track_nr)
    blocks = _frame(0, 11, fill=7) + _frame(0, 0, fill=7) + _frame(0, 6, fill=8)
    reports = (_Report(40, 0, 16), _Report(41, 16, 16), _Report(42, 32, 16))

    provenance = classify_frame_blocks(reports, blocks=blocks, track_nr=7)

    assert provenance.foreign == (False,) * 32 + (True,) * 16


def test_classify_marks_nothing_foreign_without_a_pass_of_the_dump_track(monkeypatch) -> None:
    monkeypatch.setattr(_observation_groups, "_pass_track_nr", _fake_pass_track_nr)
    blocks = _frame(0, 0, fill=8) + _frame(0, 6, fill=9)
    reports = (_Report(40, 0, 16), _Report(41, 16, 16))

    provenance = classify_frame_blocks(reports, blocks=blocks, track_nr=7)

    assert provenance.foreign == (False,) * 32
    assert provenance.groups == (None,) * 32


def test_classify_keeps_passes_without_a_recognised_track_number(monkeypatch) -> None:
    def pass_track_nr(pass_blocks: tuple[DecodedBlock, ...]) -> int | None:
        return None if pass_blocks[0].normalized_data[0] == 0 else 7

    monkeypatch.setattr(_observation_groups, "_pass_track_nr", pass_track_nr)
    blocks = _frame(0, 11, fill=7) + _frame(0, 0, fill=7) + _frame(0, 6, fill=0)
    reports = (_Report(40, 0, 16), _Report(41, 16, 16), _Report(42, 32, 16))

    provenance = classify_frame_blocks(reports, blocks=blocks, track_nr=7)

    assert provenance.foreign == (False,) * 48
    assert provenance.groups[32:] == (None,) * 16


def test_foreign_blocks_are_not_selected_and_carry_a_reason() -> None:
    blocks = (_block(7, 0x11), _block(7, 0x22), _block(7, 0x22))

    selected = select_best_track_blocks(blocks, observation_groups=(1, 2, 3), foreign_blocks=(False, True, True))
    infos = describe_track_block_selection(blocks, observation_groups=(1, 2, 3), foreign_blocks=(False, True, True))

    assert selected[0].normalized_data[0] == 0x11
    assert [info.selected for info in infos] == [True, False, False]
    assert [info.eligible for info in infos] == [True, False, False]
    assert infos[1].selection_reason == FOREIGN_TRACK_PASS_REASON


def _track_dump(track_nr: int, blocks: tuple[DecodedBlock, ...], frame_count: int) -> VbsTrackDump:
    return VbsTrackDump(
        source_track_index=0,
        start_frame=100,
        track_nr=track_nr,
        present_block_count=0,
        missing_block_count=0,
        selected_bad_checksum=0,
        selected_sum_checksum=0,
        selected_crc8_checksum=0,
        blocks=blocks,
        frame_reports=tuple(VbsFrameReport(100 + index, index * 16, 16) for index in range(frame_count)),
    )


def test_confirmed_own_pass_replaces_the_six_frame_repeat_vote(monkeypatch) -> None:
    monkeypatch.setattr(_observation_groups, "_pass_track_nr", _fake_pass_track_nr)

    def unexpected_repeat_vote(*_args, **_kwargs):
        raise AssertionError("six-frame repeat vote must not run when an own pass is confirmed")

    monkeypatch.setattr(_vbs_merge, "_conflicting_repeat_candidate_indices", unexpected_repeat_vote)
    track = _track_dump(7, _frame(0, 11, fill=7) + _frame(0, 0, fill=7) + _frame(0, 6, fill=8), 3)
    _vbs_merge._candidate_blocks_with_observation_groups.cache_clear()
    try:
        blocks, groups = _vbs_merge._candidate_blocks_with_observation_groups(track)
    finally:
        _vbs_merge._candidate_blocks_with_observation_groups.cache_clear()

    assert len(blocks) == 32
    assert set(groups) == {100, 101}


def test_six_frame_repeat_vote_still_runs_without_a_confirmed_own_pass(monkeypatch) -> None:
    monkeypatch.setattr(_observation_groups, "_pass_track_nr", lambda pass_blocks: None)
    calls: list[int] = []

    def repeat_vote(track, **_kwargs):
        calls.append(track.track_nr)
        return frozenset()

    monkeypatch.setattr(_vbs_merge, "_conflicting_repeat_candidate_indices", repeat_vote)
    track = _track_dump(7, _frame(0, 11, fill=7), 1)
    _vbs_merge._candidate_blocks_with_observation_groups.cache_clear()
    try:
        _vbs_merge._candidate_blocks_with_observation_groups(track)
    finally:
        _vbs_merge._candidate_blocks_with_observation_groups.cache_clear()

    assert calls == [7]
