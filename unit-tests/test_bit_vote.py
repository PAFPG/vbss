"""Unit tests for the bit-vote repair candidates (floppy_restore.bit_vote_blocks)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from vbsdecode._block_repair import BlockRepairOptions, repair_block_candidates, repair_frame_headers
from vbsdecode._vbs_dump_codec import block_from_dict, block_to_dict
from vbsdecode._vbs_file_dump import (
    VbsFileFrameReport,
    VbsFileSlotSample,
    file_chunk_report_from_dict,
    file_chunk_report_to_dict,
)
from vbsdecode.block_decode import DecodedBlock, MatchResult
from vbsdecode.constants import HEADERSYNC0, TRACKSYNC
from vbsdecode.file_restore import (
    DecodedMemoryChunk,
    MemoryChunkAlignment,
    _decode_chunk_with_alignment,
    _memory_chunk_dump_reports,
    _repair_standard_chunk,
    _repair_standard_headers,
)
from vbsdecode.floppy_restore import BIT_VOTE_REPAIR, _bitwise_majority, bit_vote_blocks, block_candidate_score

_CORRECT = bytes(range(64))
_RECORDED_CASES_PATH = Path(__file__).parent / "fixtures/block-repair/observations.json"
# The recorded tape observations are a maintainer-only fixture: without them the tests that use them skip.
_recorded_cases = json.loads(_RECORDED_CASES_PATH.read_text(encoding="utf-8")) if _RECORDED_CASES_PATH.is_file() else []


def _read(data: bytes, *, block_number: int = 5, checksum: int | None = None) -> DecodedBlock:
    """A read whose stored checksum is the checksum of ``_CORRECT`` unless given."""
    if checksum is None:
        checksum = ((block_number >> 8) + (block_number & 0xFF) + sum(_CORRECT)) & 0xFF
    return DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 0),
        checksum=MatchResult(checksum, 0),
        block_high=MatchResult(block_number >> 8, 0),
        block_low=MatchResult(block_number & 0xFF, 0),
        data=data,
    )


def _flip(data: bytes, index: int, bit: int) -> bytes:
    changed = bytearray(data)
    changed[index] ^= 1 << bit
    return bytes(changed)


@pytest.mark.parametrize("methods", (("sync",), ("number",), ("sync", "number")))
@pytest.mark.parametrize("base,rotation", ((0, 0), (704, 5), (4080, 11)))
def test_standard_header_repairs_preserve_payload_and_checksum(methods, base, rotation):
    blocks = tuple(_read(_CORRECT, block_number=base + ((slot + rotation) % 16)) for slot in range(16))
    original = blocks[4]
    damaged = original
    if "sync" in methods:
        damaged = replace(damaged, header_sync=MatchResult(0x3FF, 9))
    if "number" in methods:
        damaged = replace(damaged, block_high=MatchResult(255, 9), block_low=MatchResult(255, 9))
    reads = (*blocks[:4], damaged, *blocks[5:])

    repairs = repair_frame_headers(reads, frozenset(methods), slots_per_frame=16, max_block_number=4095)

    assert tuple(repairs) == (4,)
    assert repairs[4].normalized_block_number == original.normalized_block_number
    assert repairs[4].normalized_header_sync == original.normalized_header_sync
    assert repairs[4].normalized_data == damaged.normalized_data
    assert repairs[4].checksum == damaged.checksum
    assert repairs[4].normalized_checksum_matches
    assert reads[4] is damaged


@pytest.mark.parametrize("reason", ("disabled", "conflict", "few-anchors", "bad-data", "marker"))
def test_standard_header_repair_rejects_unsupported_evidence(reason):
    blocks = [_read(_CORRECT, block_number=704 + slot) for slot in range(16)]
    damaged = replace(blocks[4], header_sync=MatchResult(0x3FF, 9))
    methods = frozenset(("sync", "number"))
    if reason == "disabled":
        methods = frozenset(("number",))
    elif reason == "conflict":
        blocks[0] = _read(_CORRECT, block_number=1000)
    elif reason == "few-anchors":
        blocks = [replace(block, checksum=MatchResult(0, 9)) for block in blocks]
        blocks[0] = _read(_CORRECT, block_number=704)
    elif reason == "bad-data":
        damaged = replace(damaged, data=_flip(damaged.data, 5, 0))
    else:
        damaged = replace(damaged, header_sync=MatchResult(TRACKSYNC, 0))
    blocks[4] = damaged

    assert repair_frame_headers(blocks, methods, slots_per_frame=16, max_block_number=4095) == {}


def test_standard_number_repair_rejects_out_of_range_checksum_collision():
    blocks = [_read(_CORRECT, block_number=704 + slot) for slot in range(16)]
    blocks[4] = replace(blocks[4], block_high=MatchResult(18, 0), block_low=MatchResult(180, 0))
    assert blocks[4].normalized_checksum_matches
    assert blocks[4].normalized_block_number > 4095

    repairs = repair_frame_headers(blocks, frozenset(("number",)), slots_per_frame=16, max_block_number=4095)

    assert repairs[4].normalized_block_number == 708
    assert repairs[4].checksum == blocks[4].checksum


def test_standard_header_repairs_fill_gap_before_bit_vote(monkeypatch):
    original = tuple(_read(_CORRECT, block_number=number) for number in range(16))
    frames = []
    for offset in (3, 40, 60):
        blocks = list(original)
        blocks[0] = replace(blocks[0], header_sync=MatchResult(0x3FF, 9))
        blocks[5] = replace(blocks[5], data=_flip(_CORRECT, offset, 1))
        frames.append(tuple(blocks))
    decoded = iter(frames)
    monkeypatch.setattr("vbsdecode.file_restore.decode_frame_blocks", lambda *args, **kwargs: next(decoded))
    source = SimpleNamespace(load_frame=lambda *args, **kwargs: None)
    raw = _decode_chunk_with_alignment(source, 100, 102, MemoryChunkAlignment((0, 0, 44, 272), 0, 0, 0, 0))
    assert raw.prefix_blocks == 0

    headers = _repair_standard_headers(raw, frozenset(("sync",)))
    repaired = _repair_standard_chunk(headers, BlockRepairOptions(methods=frozenset(("sync", "bit-vote"))))

    assert headers.prefix_blocks == 16
    assert headers.bad_block_numbers == (5,)
    assert repaired.checksum_blocks == 16
    assert repaired.bad_block_numbers == ()
    assert repaired.data == _CORRECT * 16
    assert tuple(repair.methods for repair in repaired.repairs) == (("sync",), ("bit-vote",))
    assert repaired.repairs[0].source_slots == ((100, 0),)
    assert repaired.frame_reports[0].slot_blocks == frames[0]
    assert repaired.frame_reports[0].header_repairs[0].block.normalized_header_is_expected
    assert _repair_standard_headers(headers, frozenset(("sync",))) is headers


def test_bitwise_majority_keeps_fallback_bit_on_ties() -> None:
    assert _bitwise_majority([b"\x01", b"\x01", b"\x00"], b"\x00") == b"\x01"
    assert _bitwise_majority([b"\x01", b"\x00"], b"\x01") == b"\x01"
    assert _bitwise_majority([b"\x01", b"\x00"], b"\x00") == b"\x00"


def test_three_reads_with_different_errors_vote_the_correct_block() -> None:
    reads = (_read(_flip(_CORRECT, 3, 1)), _read(_flip(_CORRECT, 40, 6)), _read(_flip(_CORRECT, 60, 0)))
    selected = {5: reads[0]}

    voted = bit_vote_blocks(reads, selected, (1, 2, 3))

    assert voted[5].normalized_data == _CORRECT
    assert voted[5].normalized_checksum_matches
    assert BIT_VOTE_REPAIR in voted[5].repair_actions


def test_reads_of_one_source_frame_vote_once() -> None:
    reads = (_read(_flip(_CORRECT, 3, 1)), _read(_flip(_CORRECT, 3, 1)), _read(_flip(_CORRECT, 60, 0)))

    assert bit_vote_blocks(reads, {5: reads[0]}, (1, 1, 2)) == {}


def test_reads_without_provenance_or_foreign_reads_do_not_vote() -> None:
    reads = (_read(_flip(_CORRECT, 3, 1)), _read(_flip(_CORRECT, 40, 6)), _read(_flip(_CORRECT, 60, 0)))

    assert bit_vote_blocks(reads, {5: reads[0]}, (1, 2, None)) == {}
    assert bit_vote_blocks(reads, {5: reads[0]}, (1, 2, 3), foreign_blocks=(False, False, True)) == {}


def test_voted_block_with_bad_vbs_checksum_is_rejected() -> None:
    reads = tuple(_read(data, checksum=0) for data in (_flip(_CORRECT, 3, 1), _flip(_CORRECT, 40, 6), _CORRECT))

    assert bit_vote_blocks(reads, {5: reads[0]}, (1, 2, 3)) == {}


def test_vote_equal_to_the_selected_block_adds_nothing() -> None:
    reads = (_read(_CORRECT), _read(_CORRECT), _read(_flip(_CORRECT, 60, 0)))

    assert bit_vote_blocks(reads, {5: reads[0]}, (1, 2, 3)) == {}


def test_shared_repair_supports_filesystem_block_numbers():
    reads = tuple(_read(_flip(_CORRECT, index, 1), block_number=714) for index in (3, 40, 60))
    repaired = repair_block_candidates(reads, reads[0], frozenset(("bit-vote",)))

    assert repaired is not None
    block, methods = repaired
    assert block.normalized_block_number == 714
    assert block.normalized_data == _CORRECT
    assert methods == ("bit-vote",)
    assert bit_vote_blocks(reads, {714: reads[0]}, (1, 2, 3)) == {}


def test_shared_repair_rejects_conflicting_checksum_valid_candidates(monkeypatch):
    alternative = bytes((_CORRECT[1], _CORRECT[0])) + _CORRECT[2:]
    monkeypatch.setattr(
        "vbsdecode._block_repair._generate_line_diff_candidates",
        lambda sources: (_read(_CORRECT), _read(alternative)),
    )
    bad = _read(_flip(_CORRECT, 3, 1))
    assert repair_block_candidates((bad,), bad, frozenset(("line-mix",))) is None


def test_shared_repair_preserves_good_blocks_and_respects_budget(monkeypatch):
    good = _read(_CORRECT)
    assert repair_block_candidates((good,), good, frozenset(("bit-vote", "line-mix"))) is None
    reads = tuple(_read(_flip(_CORRECT, index, 1)) for index in (3, 40, 60))
    monkeypatch.setattr(
        "vbsdecode._block_repair._generate_line_diff_candidates",
        lambda sources: pytest.fail("over-budget generation must not start"),
    )
    assert repair_block_candidates(reads, reads[0], frozenset(("line-mix",)), max_combinations=0) is None


@pytest.mark.parametrize(
    "case",
    [case for case in _recorded_cases if case["kind"] in ("standard", "floppy")],
    ids=lambda case: case["id"],
)
def test_recorded_repairs_match_independently_verified_payload(case, monkeypatch):
    monkeypatch.setattr("vbsdecode.block_decode._ACTIVE_CHECKSUM_MODE", case["checksum_mode"])
    reads = tuple(block_from_dict(observation["block"]) for observation in case["observations"])
    template = max(reads, key=block_candidate_score)
    methods = frozenset((case["method"],)) if case["kind"] == "floppy" else BlockRepairOptions().methods
    result = repair_block_candidates(reads, template, methods)

    assert not template.normalized_checksum_matches
    assert result is not None
    repaired, supporting_methods = result
    assert repaired.normalized_data == bytes.fromhex(case["expected_payload"])
    assert repaired.normalized_checksum_matches
    assert supporting_methods
    if case.get("method") == "bit-vote":
        groups = tuple(observation["frame"] for observation in case["observations"])
        voted = bit_vote_blocks(reads, {case["block_number"]: template}, groups)
        assert voted[case["block_number"]].normalized_data == repaired.normalized_data


@pytest.mark.parametrize(
    "case",
    [case for case in _recorded_cases if case["kind"] == "standard-header"],
    ids=lambda case: case["id"],
)
def test_recorded_standard_number_repairs_match_independent_repeats(case, monkeypatch):
    monkeypatch.setattr("vbsdecode.block_decode._ACTIVE_CHECKSUM_MODE", case["checksum_mode"])
    blocks = tuple(block_from_dict(block) for block in case["blocks"])
    raw = blocks[case["slot"]]
    assert raw.normalized_block_number > 4095

    repairs = repair_frame_headers(blocks, frozenset(case["methods"]), slots_per_frame=16, max_block_number=4095)

    assert tuple(repairs) == (case["slot"],)
    repaired = repairs[case["slot"]]
    assert block_to_dict(repaired) == case["expected_block"]
    assert repaired.normalized_data == raw.normalized_data
    assert repaired.checksum == raw.checksum
    assert repaired.normalized_checksum_matches


@pytest.mark.parametrize("enabled,independent", ((True, True), (False, True), (True, False)))
@pytest.mark.parametrize("with_jitter", (False, True))
def test_standard_repair_records_provenance_and_respects_controls(monkeypatch, enabled, independent, with_jitter):
    case = next((case for case in _recorded_cases if case["kind"] == "standard"), None)
    if case is None:
        pytest.skip("recorded block-repair observations are not available")
    monkeypatch.setattr("vbsdecode.block_decode._ACTIVE_CHECKSUM_MODE", case["checksum_mode"])
    observations = case["observations"]
    frames = tuple(
        VbsFileFrameReport(
            frame_number=observation["frame"] if independent else observations[0]["frame"],
            chunk_index=1,
            section="payload",
            bbox=(0, 0, 44, 272),
            row_offset=0,
            slot_blocks=(_read(_CORRECT, block_number=0),) * observation["slot"]
            + (block_from_dict(observation["block"]),),
        )
        for observation in observations
    )
    if with_jitter:
        changed_frames = []
        for frame, observation in zip(frames, observations, strict=True):
            slot = observation["slot"]
            sample = VbsFileSlotSample(slot, frame.slot_blocks[slot], (1, 1, 45, 273), 1)
            original_blocks = list(frame.slot_blocks)
            original_blocks[slot] = replace(
                sample.block,
                checksum=MatchResult((sample.block.checksum.value + 1) & 255, 9),
            )
            changed_frames.append(replace(frame, slot_blocks=tuple(original_blocks), jitter_samples=(sample,)))
        frames = tuple(changed_frames)
    selected = max((block_from_dict(observation["block"]) for observation in observations), key=block_candidate_score)
    chunk = DecodedMemoryChunk(
        start_frame=observations[0]["frame"],
        end_frame=observations[-1]["frame"],
        bbox=(0, 0, 44, 272),
        row_offset=0,
        prefix_blocks=715,
        present_blocks=715,
        checksum_blocks=714,
        data=b"\x00" * (714 * 64) + selected.normalized_data,
        frame_reports=frames,
        bad_block_numbers=(714,),
    )
    options = BlockRepairOptions(methods=frozenset(("bit-vote",)) if enabled else frozenset())
    result = _repair_standard_chunk(chunk, options)

    assert result.frame_reports == chunk.frame_reports
    if not enabled or not independent:
        assert result == chunk
        return
    assert result.checksum_blocks == 715
    assert result.bad_block_numbers == ()
    assert result.data[-64:] == bytes.fromhex(case["expected_payload"])
    assert result.repairs[0].source_slots == tuple((item["frame"], item["slot"]) for item in observations)
    reports, _frames = _memory_chunk_dump_reports((("payload", result),))
    restored = file_chunk_report_from_dict(file_chunk_report_to_dict(reports[0]))
    assert restored.repairs[0].methods == ("bit-vote",)
    assert restored.repairs[0].block.normalized_data == result.data[-64:]
    assert restored.repairs[0].source_slots == result.repairs[0].source_slots
    good = replace(result, repairs=())
    assert _repair_standard_chunk(good, options) is good
