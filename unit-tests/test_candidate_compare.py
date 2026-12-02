from __future__ import annotations

from pathlib import Path

from scripts.candidate_compare import analyze_vbss_dump
from vbsdecode.block_decode import DecodedBlock, MatchResult
from vbsdecode.constants import HEADERSYNC0
from vbsdecode.encoder.carrier_encode import compute_block_checksum
from vbsdecode.vbs_dump import VbsDiskDump, VbsFrameReport, VbsTrackDump


def _make_block(
    block_number: int,
    data: bytes,
    *,
    checksum_ok: bool,
    distance_value: int = 0,
) -> DecodedBlock:
    checksum = compute_block_checksum(block_number, data, mode="crc8")
    if not checksum_ok:
        checksum ^= 0x01
    return DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 0),
        checksum=MatchResult(checksum, 0),
        block_high=MatchResult((block_number >> 8) & 0xFF, 0),
        block_low=MatchResult(block_number & 0xFF, 0),
        data=data,
        data_distances=tuple(distance_value for _ in range(64)),
    )


def test_analyze_vbss_dump_reports_local_plausible_match_patterns() -> None:
    good_payload = bytes((index * 7) & 0xFF for index in range(64))
    bad_payload = bytearray(good_payload)
    bad_payload[21] ^= 0x10
    bad_payload[29] ^= 0x20

    good_block = _make_block(5, good_payload, checksum_ok=True, distance_value=8)
    bad_block = _make_block(5, bytes(bad_payload), checksum_ok=False, distance_value=8)
    filler_good = _make_block(40, bytes([0xAA]) * 64, checksum_ok=True, distance_value=0)

    frame0_blocks = tuple(filler_good for _ in range(15)) + (good_block,)
    frame1_blocks = tuple(filler_good for _ in range(14)) + (bad_block, filler_good)
    track_blocks = frame0_blocks + frame1_blocks

    dump = VbsDiskDump(
        label="synthetic",
        source_path="synthetic.vbss",
        first_data_frame=100,
        detected_vbs_version="3.2",
        invocation=None,
        tracks=(
            VbsTrackDump(
                source_track_index=0,
                start_frame=100,
                track_nr=0,
                present_block_count=94,
                missing_block_count=0,
                selected_bad_checksum=0,
                selected_sum_checksum=0,
                selected_crc8_checksum=94,
                blocks=track_blocks,
                frame_reports=(
                    VbsFrameReport(frame_number=100, start_index=0, block_count=16),
                    VbsFrameReport(frame_number=101, start_index=16, block_count=16),
                ),
            ),
        ),
    )

    summary = analyze_vbss_dump(
        dump,
        dump_path=Path("synthetic.vbss"),
        max_frame_delta=2,
        max_slot_delta=2,
        max_byte_diff=4,
    )

    assert summary.total_bad_candidates == 1
    assert summary.total_local_matches == 1
    assert summary.total_plausible_matches == 1
    assert summary.bad_slot_counts == {14: 1}
    assert summary.plausible_delta_counts == {(-1, 1): 1}
    assert summary.plausible_byte_index_counts == {21: 1, 29: 1}
    assert summary.plausible_row_counts == {6: 1, 8: 1}
    assert summary.plausible_lane_counts == {"odd_a": 2}
    assert summary.plausible_distance_pair_counts == {(8, 8): 2}

    pair = summary.plausible_pairs[0]
    assert pair.byte_diff_indices == (21, 29)
    assert pair.bad.frame_number == 101
    assert pair.good.frame_number == 100
