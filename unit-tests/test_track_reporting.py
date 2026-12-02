from __future__ import annotations

from pathlib import Path

import pytest

from vbsdecode import _cli_decode_pipeline as decode_pipeline
from vbsdecode import _decode_types as decode_types
from vbsdecode import _summary_formatting as summary_formatting
from vbsdecode import _track_reporting as track_reporting
from vbsdecode.block_decode import DecodedBlock, MatchResult
from vbsdecode.constants import HEADERSYNC0


def test_frame_block_status_classifies_94_and_95_as_non_data():
    block = DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 0),
        checksum=MatchResult(94, 0),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(94, 0),
        data=b"\x00" * 64,
    )

    assert track_reporting._frame_block_status(block, global_index=0, selected_indices=set()) == "non-data"


def _make_data_block(block_number: int) -> DecodedBlock:
    block_high = (block_number >> 8) & 0xFF
    block_low = block_number & 0xFF
    return DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 0),
        checksum=MatchResult((block_high + block_low) & 0xFF, 0),
        block_high=MatchResult(block_high, 0),
        block_low=MatchResult(block_low, 0),
        data=b"\x00" * 64,
    )


def _synthetic_track_reports(repeat_offsets: tuple[int, int, int]):
    from vbsdecode import constants as c

    reports = []
    for repeat_index in range(c.TRACK_REPEAT_COUNT):
        for frame_phase in range(c.FRAMES_PER_TRACK):
            offset = repeat_offsets[repeat_index]
            blocks = tuple(
                _make_data_block(frame_phase * c.BLOCKS_PER_FRAME + ((slot + offset) % c.BLOCKS_PER_FRAME))
                for slot in range(c.BLOCKS_PER_FRAME)
            )
            reports.append(decode_types._FrameDecodeBlocks(frame_number=len(reports), start_index=0, blocks=blocks))
    return tuple(reports)


def test_infer_track_block_layout_recovers_vbs10_and_vbs15_layouts():
    from vbsdecode import constants as c

    # Both the VBS 1.0 layout (10, 5, 0) and the 1.5-style rotated layout (5, 10, 15)
    # must be recovered straight from the decoded block numbers, so the out-of-range
    # repair reconstructs the right expected block for whichever variant is present.
    for offsets in ((10, 5, 0), (5, 10, 15)):
        layout = track_reporting._infer_track_block_layout(_synthetic_track_reports(offsets))
        # Every frame position learned a (frame_base, offset); check the reconstructed
        # block for slot 0 matches the synthetic pattern (only where it stays a valid
        # in-track block number 0..93).
        for report_index in range(c.FRAMES_PER_TRACK * c.TRACK_REPEAT_COUNT):
            repeat_index = report_index // c.FRAMES_PER_TRACK
            frame_phase = report_index % c.FRAMES_PER_TRACK
            expected = frame_phase * c.BLOCKS_PER_FRAME + (offsets[repeat_index] % c.BLOCKS_PER_FRAME)
            got = track_reporting._expected_track_slot_block_number(report_index, 0, layout)
            if 0 <= expected < c.BLOCKS_PER_TRACK:
                assert got == expected
            else:
                assert got is None


def test_infer_track_block_layout_empty_without_evidence():
    # No frames -> empty layout -> expected-block lookup yields None (callers then
    # fall back to per-frame self-inference).
    layout = track_reporting._infer_track_block_layout(())
    assert layout == {}
    assert track_reporting._expected_track_slot_block_number(0, 0, layout) is None


def test_format_block_repair_counts_normalizes_internal_action_names() -> None:
    blocks = (
        DecodedBlock(
            header_sync=MatchResult(HEADERSYNC0, 0),
            checksum=MatchResult(0, 0),
            block_high=MatchResult(0, 0),
            block_low=MatchResult(0, 0),
            data=b"\x00" * 64,
            repair_actions=("sync", "block number", "checksum"),
        ),
        DecodedBlock(
            header_sync=MatchResult(HEADERSYNC0, 0),
            checksum=MatchResult(1, 0),
            block_high=MatchResult(0, 0),
            block_low=MatchResult(1, 0),
            data=b"\x01" * 64,
            repair_actions=("column-mix", "block number remap"),
        ),
    )

    assert track_reporting._format_block_repair_counts(blocks) == "sync=1, number=2, column-mix=1"


def test_frame_block_status_keeps_94_as_non_data_even_with_unexpected_header():
    block = DecodedBlock(
        header_sync=MatchResult(0x1FF, 0),
        checksum=MatchResult(94, 0),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(94, 0),
        data=b"\x00" * 64,
    )

    assert track_reporting._frame_block_status(block, global_index=0, selected_indices=set()) == "non-data"


def test_report_track_frame_blocks_counts_empty_slots_as_non_data(capsys: pytest.CaptureFixture[str]):
    invalid_block = DecodedBlock(
        header_sync=MatchResult(0x1FF, 8),
        checksum=MatchResult(0xFF, 8),
        block_high=MatchResult(0xFF, 8),
        block_low=MatchResult(0xFF, 8),
        data=b"\x00" * 64,
        data_distances=(88,) * 64,
    )

    track_reporting._report_track_frame_blocks(
        frame_reports=(
            decode_types._FrameDecodeBlocks(
                frame_number=126,
                start_index=0,
                blocks=(invalid_block, invalid_block),
                empty_slot_indices=(0, 1),
            ),
        ),
        start_time=0.0,
        show_timestamps=False,
    )

    captured = capsys.readouterr().out

    assert "Frame 0126: selected=0 duplicate=0 missing=0 non-data=2 out-of-range=0" in captured
    assert "slot=00 block=094 non-data" in captured
    assert "slot=01 block=095 non-data" in captured


def test_print_total_disk_summary_prints_hints_for_no_repair_and_budget_limits(capsys: pytest.CaptureFixture[str]):
    summary = decode_types._DiskDecodeSummary(
        output_path=Path("broken.adf"),
        label="Broken Disk",
        first_data_frame=0,
        last_frame=100,
        correct_tracks=159,
        bad_tracks=1,
        correct_sectors=1759,
        bad_sectors=1,
        total_time=0.0,
        phase_timings=decode_types._DiskPhaseTimings(track_count=160),
        repair_disabled=True,
        desperate_repair_used=False,
        repair_budget_hit=True,
        verify_amiga_dos_used=True,
    )

    decode_pipeline._print_total_disk_summary([summary, summary], "auto", total_wall=1.0)

    captured = capsys.readouterr().out
    assert "Hints:" in captured
    assert "--no-repair" in captured
    assert "--repair-blocks mix" in captured
    assert "--repair-max-candidates-per-block" in captured
    assert "--repair-max-combinations" in captured
    assert "--repair-max-passes" in captured
    assert "--dos-crc-repair-max-passes" in captured
    assert captured.rindex("Hints:") > captured.rindex("Total Time Taken:")


def test_print_total_disk_summary_prints_total_score_and_backup_counts(capsys: pytest.CaptureFixture[str]):
    summaries = [
        decode_types._DiskDecodeSummary(
            output_path=Path("disk1.adf"),
            label="Disk 1",
            first_data_frame=0,
            last_frame=100,
            correct_tracks=160,
            bad_tracks=0,
            correct_sectors=1760,
            bad_sectors=0,
            total_time=0.0,
            phase_timings=decode_types._DiskPhaseTimings(track_count=160),
            quality_score_bp=10_000,
        ),
        decode_types._DiskDecodeSummary(
            output_path=Path("disk2.adf"),
            label="Disk 2",
            first_data_frame=101,
            last_frame=200,
            correct_tracks=160,
            bad_tracks=0,
            correct_sectors=1758,
            bad_sectors=2,
            total_time=0.0,
            phase_timings=decode_types._DiskPhaseTimings(track_count=160),
            quality_score_bp=9_810,
        ),
        decode_types._DiskDecodeSummary(
            output_path=Path("disk3.adf"),
            label="Disk 3",
            first_data_frame=201,
            last_frame=260,
            correct_tracks=10,
            bad_tracks=150,
            correct_sectors=110,
            bad_sectors=1650,
            total_time=0.0,
            phase_timings=decode_types._DiskPhaseTimings(track_count=160),
            quality_score_bp=625,
            interrupted=True,
        ),
    ]

    decode_pipeline._print_total_disk_summary(summaries, "auto", total_wall=1.0)

    captured = capsys.readouterr().out
    assert "Backups interrupted:       1" in captured
    assert "Backups scored:            2" in captured
    assert "Backups at 100% score:     1" in captured
    assert "Backups with errors:       2" in captured
    assert "Total score:               99.05%" in captured


def test_disk_recovery_score_penalizes_unexplained_adfw_track_mismatches() -> None:
    assert (
        summary_formatting._disk_recovery_score_bp(
            1760,
            1760,
            {
                "selected_source": "adfw",
                "adfw": {"best_match": {"matched_tracks": 140, "total_tracks": 160}},
            },
            bad_sector_list=(),
            sectors_per_track=11,
        )
        == 8750
    )
    assert (
        summary_formatting._disk_recovery_score_bp(
            1712,
            1760,
            {
                "selected_source": "adfw",
                "adfw": {"best_match": {"matched_tracks": 120, "total_tracks": 160}},
            },
            bad_sector_list=tuple((track_nr, 0) for track_nr in range(40)),
            sectors_per_track=11,
        )
        == 9727
    )


def test_format_total_score_shows_percent_only_and_adds_recovery_when_differs() -> None:
    assert summary_formatting._format_total_score(8750, 1) == "87.50%"
    assert summary_formatting._format_total_score(8750, 1, recovery_total_basis_points=8750) == "87.50%"
    assert (
        summary_formatting._format_total_score(8750, 1, recovery_total_basis_points=10000)
        == "87.50% (recovered 100.00%)"
    )
    assert summary_formatting._format_total_score(19810, 2) == "99.05%"


def test_disk_recovery_status_text_shows_recovery_when_adfw_penalizes_score() -> None:
    summary = decode_types._DiskDecodeSummary(
        output_path=Path("disk.adf"),
        label="Disk",
        first_data_frame=0,
        last_frame=100,
        correct_tracks=160,
        bad_tracks=0,
        correct_sectors=1760,
        bad_sectors=0,
        total_time=0.0,
        phase_timings=decode_types._DiskPhaseTimings(track_count=160),
        quality_score_bp=8750,
        recovery_score_bp=10000,
        disk_identification={"selected_source": "adfw", "selected_similarity_ratio": 0.875},
    )

    assert summary_formatting._disk_recovery_status_text(summary) == "OK (ADF-W 87.5%)"


def test_frame_prefix_paints_full_timestamp(monkeypatch):
    source = type(
        "Source",
        (),
        {
            "display_frame_id": lambda self, frame_nr: "143B",
            "video_time_seconds": lambda self, frame_nr: 5.72,
        },
    )()

    monkeypatch.setattr(track_reporting, "_paint", lambda text, role, stream=None: f"<{role}>{text}</{role}>")

    assert (
        track_reporting._frame_prefix(
            source,
            143,
            show_timestamps=True,
            wall_elapsed=0.0,
            show_wall_time=False,
        )
        == "<timestamp>[0143B, 00:05.720s]</timestamp>"
    )
