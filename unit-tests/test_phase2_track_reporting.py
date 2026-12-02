from __future__ import annotations

from types import SimpleNamespace

import pytest

from vbsdecode import _phase2_track_reporting as track_reporting


def test_print_merged_track_summary_reports_block_crc_and_sector_counts(
    capsys: pytest.CaptureFixture[str],
) -> None:
    merged_track = SimpleNamespace(
        candidate_count=1,
        candidate_blocks={0: (object(),)},
        present_block_count=94,
        missing_block_count=0,
        selected_blocks={},
        known_repaired_sector_nrs=(),
    )

    track_reporting._print_merged_track_summary(
        track_reporting._MergedTrackSummaryRequest(
            merged_track=merged_track,
            track_nr=0,
            good_sectors=11,
            combined_bad_sector_nrs=set(),
            remaining_vbs_bad=0,
            vbs_issue_text=None,
            sector_issue_text=None,
            sector_payloads={},
            dos_track_checks_total=0,
            dos_track_checks_failed=0,
            dos_track_used_non_checksummed=0,
            ambiguity_variants_by_track={},
            verify_amiga_dos=False,
            dos_disk_detected=None,
            verbose=False,
            very_verbose=False,
            brief=False,
        )
    )

    assert "Blocks 94/94 | CRC 94/94 | Sectors 11/11" in capsys.readouterr().out
