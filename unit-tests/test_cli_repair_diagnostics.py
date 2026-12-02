from __future__ import annotations

from vbsdecode import _track_reporting as track_reporting
from vbsdecode._decode_types import _FrameDecodeBlocks, _MfmSectorDebugInfo
from vbsdecode.block_decode import DecodedBlock, MatchResult
from vbsdecode.constants import HEADERSYNC0
from vbsdecode.floppy_restore import RepairBudget, SelectionRepairPass, SelectionRepairReport
from vbsdecode.vbs_dump import VbsFrameSlotError


def test_mfm_failure_reason_reports_missing_correct_candidates():
    raw_track = b"\xff" * (94 * 128 + 4)
    block = DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 0),
        checksum=MatchResult(0, 0),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(0, 0),
        data=b"\x00" * 64,
    )
    detail = _MfmSectorDebugInfo(
        sector_nr=0,
        track_nr=0,
        slot_index=0,
        header_checksum_ok=True,
        data_checksum_ok=False,
    )

    reason = track_reporting._mfm_failure_reason(
        detail=detail,
        blocks=(block,),
        raw_track=raw_track,
        repair_report=None,
    )

    assert reason == (
        "Missing distinct candidates "
        "(blocks 000, 001, 002, 003, 004, 005, 006, 007, 008; "
        "counts 000:1, 001:0, 002:0, 003:0, 004:0, 005:0, 006:0, 007:0, 008:0) "
        "- no repair possible"
    )


def test_mfm_failure_reason_reports_candidate_counts_for_partial_missing_candidates():
    raw_track = b"\xff" * (94 * 128 + 4)

    def make_block(block_number: int, fill: int) -> DecodedBlock:
        return DecodedBlock(
            header_sync=MatchResult(HEADERSYNC0, 0),
            checksum=MatchResult(block_number, 0),
            block_high=MatchResult(0, 0),
            block_low=MatchResult(block_number, 0),
            data=bytes([fill]) * 64,
        )

    blocks = tuple(
        make_block(block_number, fill)
        for block_number, fill in (
            (8, 0x18),
            (8, 0x28),
            (9, 0x19),
            (9, 0x29),
            (10, 0x1A),
            (10, 0x2A),
            (11, 0x1B),
            (11, 0x2B),
            (12, 0x1C),
            (12, 0x2C),
            (13, 0x1D),
            (13, 0x2D),
            (14, 0x1E),
            (14, 0x2E),
            (15, 0x1F),
            (15, 0x2F),
            (16, 0x20),
        )
    )
    detail = _MfmSectorDebugInfo(
        sector_nr=1,
        track_nr=151,
        slot_index=1,
        header_checksum_ok=True,
        data_checksum_ok=False,
    )

    reason = track_reporting._mfm_failure_reason(
        detail=detail,
        blocks=blocks,
        raw_track=raw_track,
        repair_report=None,
    )

    assert reason == (
        "Fix failed after 255 permutations; missing distinct candidates for blocks 016; counts "
        "008:2, 009:2, 010:2, 011:2, 012:2, 013:2, 014:2, 015:2, 016:1"
    )


def test_mfm_failure_reason_uses_explicit_budget_when_report_is_missing():
    raw_track = b"\xff" * (94 * 128 + 4)

    def make_block(block_number: int, fill: int) -> DecodedBlock:
        return DecodedBlock(
            header_sync=MatchResult(HEADERSYNC0, 0),
            checksum=MatchResult(block_number, 0),
            block_high=MatchResult(0, 0),
            block_low=MatchResult(block_number, 0),
            data=bytes([fill]) * 64,
        )

    blocks = tuple(
        make_block(block_number, fill)
        for block_number, fill in (
            (8, 0x18),
            (8, 0x28),
            (9, 0x19),
            (9, 0x29),
            (9, 0x39),
            (10, 0x1A),
            (10, 0x2A),
            (11, 0x1B),
            (11, 0x2B),
            (11, 0x3B),
            (12, 0x1C),
            (12, 0x2C),
            (13, 0x1D),
            (13, 0x2D),
            (14, 0x1E),
            (14, 0x2E),
            (15, 0x1F),
            (15, 0x2F),
            (16, 0x20),
        )
    )
    detail = _MfmSectorDebugInfo(
        sector_nr=1,
        track_nr=151,
        slot_index=1,
        header_checksum_ok=True,
        data_checksum_ok=False,
    )

    reason = track_reporting._mfm_failure_reason(
        detail=detail,
        blocks=blocks,
        raw_track=raw_track,
        repair_report=None,
        repair_budget=RepairBudget(
            max_candidates_per_block=9, max_combinations=32768, max_passes=4, dos_crc_max_passes=4
        ),
    )

    assert reason == (
        "Fix failed after 575 permutations; missing distinct candidates for blocks 016; counts "
        "008:2, 009:3, 010:2, 011:3, 012:2, 013:2, 014:2, 015:2, 016:1"
    )


def test_mfm_failure_reason_reports_failed_permutations():
    raw_track = b"\xff" * (94 * 128 + 4)

    def make_block(block_number: int, fill: int) -> DecodedBlock:
        return DecodedBlock(
            header_sync=MatchResult(HEADERSYNC0, 0),
            checksum=MatchResult(block_number, 0),
            block_high=MatchResult(0, 0),
            block_low=MatchResult(block_number, 0),
            data=bytes([fill]) * 64,
        )

    blocks = tuple(
        block
        for block_number in range(9)
        for block in (make_block(block_number, block_number), make_block(block_number, block_number + 16))
    )
    detail = _MfmSectorDebugInfo(
        sector_nr=0,
        track_nr=0,
        slot_index=0,
        header_checksum_ok=True,
        data_checksum_ok=False,
    )

    reason = track_reporting._mfm_failure_reason(
        detail=detail,
        blocks=blocks,
        raw_track=raw_track,
        repair_report=None,
    )

    assert reason == "Fix failed after 511 permutations"


def test_mfm_failure_reason_reports_which_limit_to_raise_for_search_budget():
    raw_track = b"\xff" * (94 * 128 + 4)

    def make_block(block_number: int, fill: int) -> DecodedBlock:
        return DecodedBlock(
            header_sync=MatchResult(HEADERSYNC0, 0),
            checksum=MatchResult(block_number, 0),
            block_high=MatchResult(0, 0),
            block_low=MatchResult(block_number, 0),
            data=bytes([fill]) * 64,
        )

    blocks = tuple(
        make_block(block_number, fill)
        for block_number in range(9)
        for fill in range(block_number * 4, block_number * 4 + 4)
    )
    detail = _MfmSectorDebugInfo(
        sector_nr=0,
        track_nr=45,
        slot_index=0,
        header_checksum_ok=True,
        data_checksum_ok=False,
    )
    repair_report = SelectionRepairReport(
        applied_passes=(),
        skipped_slots=((0, 768),),
        budget=RepairBudget(max_candidates_per_block=3, max_combinations=512, max_passes=4, dos_crc_max_passes=4),
    )

    reason = track_reporting._mfm_failure_reason(
        detail=detail,
        blocks=blocks,
        raw_track=raw_track,
        repair_report=repair_report,
    )

    assert reason == (
        "Fix failed after search budget (768 permutations; budget 512; uncapped 262144; "
        "raise --repair-max-candidates-per-block (now 3; blocks 000:4->3, 001:4->3, "
        "002:4->3, 003:4->3, 004:4->3, 005:4->3, 006:4->3, 007:4->3, 008:4->3); "
        "raise --repair-max-combinations)"
    )


def test_format_track_repair_messages_reports_source_and_target_candidates():
    def make_block(block_number: int, fill: int, *, checksum_distance: int) -> DecodedBlock:
        return DecodedBlock(
            header_sync=MatchResult(HEADERSYNC0, 0),
            checksum=MatchResult(block_number, checksum_distance),
            block_high=MatchResult(0, 0),
            block_low=MatchResult(block_number, 0),
            data=bytes([fill]) * 64,
        )

    frame_reports = (
        _FrameDecodeBlocks(frame_number=10, start_index=0, blocks=(make_block(28, 0x11, checksum_distance=0),)),
        _FrameDecodeBlocks(frame_number=12, start_index=1, blocks=(make_block(28, 0x22, checksum_distance=5),)),
    )
    repair_report = SelectionRepairReport(
        applied_passes=(
            SelectionRepairPass(
                slot_index=3,
                candidate_block_numbers=(28,),
                changed_blocks=((28, 1),),
                total_combinations=3,
                tried_combinations=1,
                bad_slots_before=1,
                bad_slots_after=0,
            ),
        ),
        skipped_slots=(),
    )

    messages = track_reporting._format_track_repair_messages(repair_report, frame_reports)

    assert messages == ()


def test_repair_suffix_for_slot_includes_source_and_target_candidates():
    def make_block(block_number: int, fill: int, *, checksum_distance: int) -> DecodedBlock:
        return DecodedBlock(
            header_sync=MatchResult(HEADERSYNC0, 0),
            checksum=MatchResult(block_number, checksum_distance),
            block_high=MatchResult(0, 0),
            block_low=MatchResult(block_number, 0),
            data=bytes([fill]) * 64,
        )

    frame_reports = (
        _FrameDecodeBlocks(frame_number=10, start_index=0, blocks=(make_block(28, 0x11, checksum_distance=0),)),
        _FrameDecodeBlocks(frame_number=12, start_index=1, blocks=(make_block(28, 0x22, checksum_distance=5),)),
    )
    repair_report = SelectionRepairReport(
        applied_passes=(
            SelectionRepairPass(
                slot_index=3,
                candidate_block_numbers=(28,),
                changed_blocks=((28, 1),),
                total_combinations=3,
                tried_combinations=1,
                bad_slots_before=1,
                bad_slots_after=0,
            ),
        ),
        skipped_slots=(),
    )

    suffix = track_reporting._repair_suffix(repair_report, repaired=True, slot_index=3, frame_reports=frame_reports)

    assert suffix == " - repaired [normal] (1/3 tries; b028: frame 0010 slot 01 -> frame 0012 slot 01)"


def test_augment_blocks_with_out_of_range_repair_candidates_remaps_slot_to_expected_block_number():
    def make_block(block_number: int, fill: int) -> DecodedBlock:
        return DecodedBlock(
            header_sync=MatchResult(HEADERSYNC0, 0),
            checksum=MatchResult(block_number, 1),
            block_high=MatchResult((block_number >> 8) & 0xFF, 0),
            block_low=MatchResult(block_number & 0xFF, 0),
            data=bytes([fill]) * 64,
        )

    good_14 = make_block(14, 0x10)
    out_of_range = make_block(107, 0x22)
    report = _FrameDecodeBlocks(
        frame_number=847,
        start_index=0,
        blocks=(make_block(10, 0x01), make_block(11, 0x02), make_block(12, 0x03), make_block(13, 0x04), out_of_range),
        slot_errors=(VbsFrameSlotError("Out of range", 4, 14),),
    )

    augmented = track_reporting._augment_blocks_with_out_of_range_repair_candidates((good_14,), (report,))

    block_14_candidates = [block for block in augmented if block.normalized_block_number == 14]
    assert len(block_14_candidates) == 2
    assert any(block.normalized_data == bytes([0x22]) * 64 for block in block_14_candidates)
    assert any(
        block.normalized_data == bytes([0x22]) * 64 and block.repair_actions == ("block number remap",)
        for block in block_14_candidates
    )


def test_expected_track_slot_block_number_uses_learned_layout() -> None:
    # Without a learned layout there is no assumed VBS variant, so no block is
    # reconstructed (callers fall back to per-frame self-inference).
    assert track_reporting._expected_track_slot_block_number(0, 15) is None

    # With a learned layout {report_index: (frame_base, slot_offset)} the expected
    # block is frame_base + ((slot + offset) % BLOCKS_PER_FRAME).
    layout = {0: (0, 10), 1: (16, 10)}
    assert track_reporting._expected_track_slot_block_number(0, 15, layout) == 9  # (15 + 10) % 16 = 9
    assert track_reporting._expected_track_slot_block_number(1, 15, layout) == 25  # 16 + 9
    assert track_reporting._expected_track_slot_block_number(2, 0, layout) is None  # position not in layout
