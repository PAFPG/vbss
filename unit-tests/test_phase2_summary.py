from __future__ import annotations

from types import SimpleNamespace

import pytest

from vbsdecode import _phase2_merge as phase2_merge
from vbsdecode import _phase2_summary as phase2_summary
from vbsdecode._amigados_summary import _DosVerificationSummary
from vbsdecode._decode_types import _FrameDecodeBlocks
from vbsdecode.block_decode import DecodedBlock, MatchResult
from vbsdecode.constants import HEADERSYNC0


def test_print_merge_summary_verbose_includes_video_position(capsys: pytest.CaptureFixture[str]) -> None:
    summary_state = phase2_summary._MergeSummaryState(
        total_tracks=160,
        total_sectors=1760,
        missing_track_nrs=(),
        total_expected_sectors=1760,
        total_missing_sectors=0,
        is_partial=False,
        label="Disk",
        output_label="Disk",
        detected_vbs_version="1.0",
        total_selected_bad_checksum=0,
        total_vbs_bad_remaining=0,
        total_vbs_ok=15040,
        total_sampled_vbs_slots=15040,
        total_sampled_vbs_crc_ok=15040,
        total_sampled_vbs_crc_bad=0,
        block_repair_counts_text=None,
        unknown_only_frame_ranges=None,
        missing_full_data_frame_ranges=None,
        sampling_processing_time=None,
        video_position_text="[83774A, 55:50.960s] - [85212B, 56:48.480s]",
        checksum_alternatives_summary=None,
        hybrid_windows=(),
        pct_backup_quality=100,
        quality_score_bp=10_000,
        quality_is_perfect=True,
    )
    finalized = phase2_merge._MergedTrackFinalizeStats(
        total_good_sectors=1760,
        total_bad_sectors=0,
        total_mfm_bad_sectors=0,
        total_vbs_present=15040,
        total_vbs_missing=0,
        correct_tracks=160,
        bad_tracks=0,
    )

    phase2_summary._print_merge_summary(
        phase2_summary._MergeSummaryPrintRequest(
            summary_state=summary_state,
            finalized=finalized,
            dos_summary=_DosVerificationSummary(
                disk_detected=False,
                checks_total=0,
                checks_failed=0,
                bad_sector_nrs_by_track={},
            ),
            frame_reports_by_group_key={},
            dos_disk_detected=None,
            dos_checks_total=0,
            dos_checks_failed=0,
            repaired_block_entries=(),
            verify_amiga_dos=False,
            very_verbose=False,
            verbose=True,
            adf_track_count=160,
        )
    )

    assert "Video position: [83774A, 55:50.960s] - [85212B, 56:48.480s]" in capsys.readouterr().out


def test_bad_sector_frame_slot_summary_is_scoped_to_track(capsys: pytest.CaptureFixture[str]) -> None:
    def make_block(block_number: int) -> DecodedBlock:
        block_high = (block_number >> 8) & 0xFF
        block_low = block_number & 0xFF
        return DecodedBlock(
            header_sync=MatchResult(HEADERSYNC0, 0),
            checksum=MatchResult((block_high + block_low) & 0xFF, 0),
            block_high=MatchResult(block_high, 0),
            block_low=MatchResult(block_low, 0),
            data=b"\x00" * 64,
        )

    finalized = phase2_merge._MergedTrackFinalizeStats(
        all_bad_sectors=[(0, 0), (1, 1)],
    )
    request = SimpleNamespace(
        verbose=True,
        finalized=finalized,
        frame_reports_by_group_key={
            0: (_FrameDecodeBlocks(frame_number=100, start_index=0, blocks=(make_block(0),)),),
            1: (_FrameDecodeBlocks(frame_number=200, start_index=0, blocks=(make_block(8),)),),
        },
    )

    phase2_summary._print_bad_sector_frame_slot_summary(request, track_nr=0, sector_numbers=[0])

    captured = capsys.readouterr().out
    assert "T00.0 sector 0" in captured
    assert "slots 100.00" in captured
    assert "T00.1 sector 12" not in captured
    assert "slots 200.00" not in captured


def test_build_merge_summary_state_uses_shared_dependencies() -> None:
    merged_track = SimpleNamespace(
        group_key=0,
        track_nr=0,
        selected_bad_checksum=0,
        missing_block_count=0,
        sectors=(),
        selected_blocks={},
    )
    dump_track = SimpleNamespace(
        source_track_index=0,
        track_nr=0,
        blocks=(),
        frame_reports=(),
    )
    dump = SimpleNamespace(
        tracks=(dump_track,),
        invocation={"scan": "p"},
        detected_vbs_version="1.0",
    )
    version_calls: list[tuple[int, int, str, bool]] = []

    summary = phase2_summary._build_merge_summary_state(
        phase2_summary._MergeSummaryBuildRequest(
            finalized=phase2_merge._MergedTrackFinalizeStats(
                total_good_sectors=11,
                total_vbs_present=94,
                correct_tracks=1,
            ),
            adf_track_count=1,
            decoded_sector_payloads_by_track={0: {}},
            label="Disk",
            merged_tracks=(merged_track,),
            dumps=(dump,),
            total_selected_sum_checksum=2,
            total_selected_crc8_checksum=5,
            effective_vbs_mode="auto",
            sampling_processing_time="00m 01s",
            video_position_text="frames 1-2",
            checksum_alternatives_summary=None,
            hybrid_windows=(),
        ),
        deps=phase2_summary._MergeSummaryBuildDeps(
            track_crc_stats=lambda _blocks: (3, 2, 1, 2),
            detect_vbs_version=lambda sum_count, crc8_count, mode, *, top_white_marker_detected: (
                version_calls.append((sum_count, crc8_count, mode, top_white_marker_detected)) or "1.0"
            ),
        ),
    )

    assert summary.total_tracks == 1
    assert summary.missing_track_nrs == ()
    assert summary.total_sampled_vbs_slots == 3
    assert summary.total_sampled_vbs_crc_ok == 2
    assert summary.total_sampled_vbs_crc_bad == 1
    assert summary.pct_backup_quality == 66
    assert summary.quality_score_bp == 10_000
    assert summary.detected_vbs_version == "1.0"
    assert summary.sampling_processing_time == "00m 01s"
    assert summary.video_position_text == "frames 1-2"
    assert version_calls == [(2, 5, "auto", False)]
