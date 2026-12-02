from __future__ import annotations

import hashlib
import time
from types import SimpleNamespace

import pytest

from vbsdecode import _phase2_output as phase2_output
from vbsdecode.block_decode import get_active_checksum_mode, set_active_checksum_mode


def test_finalize_merge_result_dry_run_builds_result_without_writing(
    tmp_path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    adf_data = bytearray(b"ADF data")
    output_path = tmp_path / "disk.adf"
    summary_state = SimpleNamespace(
        label="Disk",
        output_label="Disk",
        total_missing_sectors=0,
        missing_track_nrs=(),
        total_expected_sectors=11,
        detected_vbs_version="1.0",
    )
    finalized = SimpleNamespace(
        all_bad_sectors=[],
        mfm_bad_sectors=[],
        dos_bad_sectors=[],
        total_bad_sectors=0,
        correct_tracks=1,
        bad_tracks=0,
        total_good_sectors=11,
        total_vbs_present=94,
        total_vbs_missing=0,
    )
    identification = SimpleNamespace(
        label="Disk",
        output_label="Disk",
        disk_identification=None,
    )
    identification_requests = []

    def identify_merged_disk(request):
        identification_requests.append(request)
        return identification

    set_active_checksum_mode("sum")

    result = phase2_output._finalize_merge_result(
        phase2_output._MergeFinalizeOutputRequest(
            summary_state=summary_state,
            finalized=finalized,
            ambiguity_variants_by_track={},
            frame_reports_by_group_key={},
            preloaded_adfw_index=None,
            preloaded_tosec_index=None,
            identify_disk=False,
            brief=False,
            verbose=False,
            very_verbose=False,
            adf_data=adf_data,
            raw_tracks_by_track_nr={},
            merged_tracks=(),
            total_selected_sum_checksum=0,
            total_selected_crc8_checksum=94,
            output_format="adf",
            start_time=time.perf_counter(),
            output_path=output_path,
            final_output_path=output_path,
            allow_output_label_override=False,
            interrupted=False,
            repair=False,
            desperate_repair=False,
            verify_amiga_dos=False,
            defer_hints=False,
            dry_run=True,
            id_threshold=0.8,
        ),
        deps=phase2_output._Phase2OutputDeps(
            resolve_adfw_ambiguity=lambda request: (request.ambiguity_variants_by_track, request.adfw_index),
            identify_merged_disk=identify_merged_disk,
            unique_output_path=lambda path: path,
            print_disk_summary_hints=lambda _summaries: None,
        ),
    )

    assert [request.id_threshold for request in identification_requests] == [0.8]
    assert result.output_path == output_path
    assert result.adf_md5 == hashlib.md5(adf_data).hexdigest()
    assert result.correct_tracks == 1
    assert result.correct_sectors == 11
    assert result.mfm_bad_sector_list == ()
    assert result.dos_bad_sector_list == ()
    assert result.sector_status_tooltip == (
        "Bad: none\nBad MFM: none\nBad DOS: none\nBad unused: none\n"
        "Bad unused MFM: none\nBad unused DOS: none\nMissing: none\nMissing unused: none"
    )
    assert not output_path.exists()
    assert get_active_checksum_mode() == "auto"
    captured = capsys.readouterr().out
    assert "ADF fingerprint: CRC32" in captured
    assert f"Dry run: would save ADF to {output_path}" in captured
