from __future__ import annotations

import importlib.util
import json
import runpy
from pathlib import Path


def _load_run_e2e_module():
    module_path = Path(__file__).resolve().parent.parent / "e2e-tests" / "run-e2e.py"
    spec = importlib.util.spec_from_file_location("run_e2e", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


run_e2e = _load_run_e2e_module()


def test_filesystem_baseline_counts_and_verifies_payload_only(tmp_path: Path):
    video_path = tmp_path / "fixture.mkv"
    output_dir = tmp_path / "fixture"
    backup_dir = output_dir / "001 - backup"
    backup_dir.mkdir(parents=True)
    (backup_dir / "data.vbss").write_bytes(b"restored payload")
    dump_dir = output_dir / "vbss"
    dump_dir.mkdir()
    (dump_dir / "001 - backup.vbss").write_bytes(b"generated dump")
    metadata = {}

    run_e2e._set_artifact_baseline(metadata, video_path, fs_fixture=True)

    assert metadata["files_restored"] == 1
    assert set(metadata["files"]) == {"001 - backup/data.vbss"}
    metadata["files"]["vbss/001 - missing.vbss"] = "outdated dump hash"
    assert run_e2e.verify_restored_files(video_path, metadata) == ("OK  (1 files verified)", True, [])
    assert run_e2e._evaluate_fixture_quality(
        "Files restored: 1",
        metadata,
        video_path,
        fs_fixture=True,
        interrupted_expected=False,
        timed_out=False,
    ) == (True, "files=1")

    metadata.pop("files_restored")
    run_e2e._normalize_fixture_files(metadata, tmp_path / "fixture.json")
    assert metadata["files_restored"] == 1
    assert set(metadata["files"]) == {"001 - backup/data.vbss"}
    (backup_dir / "data.vbss").write_bytes(b"changed payload")
    assert run_e2e.verify_restored_files(video_path, metadata)[1] is False


def test_manifest_generator_counts_payload_only(tmp_path: Path):
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "generate-files-manifest.py"
    generator = runpy.run_path(str(script_path))
    metadata_path = tmp_path / "fixture.json"
    files = {"001 - backup/data.vbss": "abc", "vbss/001 - backup.vbss": "def"}

    generator["write_manifest"](metadata_path, {"args": ["--no-repair"]}, files)

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["files_restored"] == 1
    assert metadata["files"] == {"001 - backup/data.vbss": "abc"}
    assert metadata["args"] == ["--no-repair"]

    output_dir = tmp_path / "output"
    backup_dir = output_dir / "001 - backup"
    backup_dir.mkdir(parents=True)
    (backup_dir / "data.vbss").write_bytes(b"payload")
    dump_dir = output_dir / "vbss"
    dump_dir.mkdir()
    (dump_dir / "backup.vbss").write_bytes(b"dump")
    assert set(generator["build_manifest"](output_dir)) == {"001 - backup/data.vbss"}


def test_run_decoder_uses_fixed_artifact_directory(monkeypatch, tmp_path: Path):
    video_path = tmp_path / "fixture.avi"
    captured = []

    def fake_run(command, **kwargs):
        captured.extend(command)
        return run_e2e.subprocess.CompletedProcess(command, 0, stdout="decoded", stderr="")

    monkeypatch.setattr(run_e2e.subprocess, "run", fake_run)
    output, _elapsed = run_e2e.run_decoder(video_path, fixture_metadata={"args": ["--repair-blocks", "mix"]})

    assert captured[-2:] == ["--output-dir", str(tmp_path / "fixture")]
    assert captured[3:5] == ["--repair-blocks", "mix"]
    assert output.strip() == "decoded"


def test_run_decoder_uses_explicit_executable(monkeypatch, tmp_path: Path):
    video_path = tmp_path / "fixture.avi"
    executable = tmp_path / "release folder" / "vbss.exe"
    captured = []

    def fake_run(command, **kwargs):
        captured.extend(command)
        return run_e2e.subprocess.CompletedProcess(command, 0, stdout="decoded", stderr="")

    monkeypatch.setattr(run_e2e.subprocess, "run", fake_run)
    run_e2e.run_decoder(video_path, executable=executable, fixture_metadata={"args": ["--no-repair"]})

    assert captured == [str(executable), str(video_path), "--no-repair", "--output-dir", str(tmp_path / "fixture")]


def test_report_timing_only_does_not_hide_decode_failure(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(run_e2e, "run_decoder", lambda *args, **kwargs: ("decoder failed", 20.0))

    report = run_e2e._process_fixture(
        fixture_metadata={"interrupted": True, "timings": {"host": {"total": 10.0}}},
        video_path=tmp_path / "fixture.avi",
        name="fixture",
        strict_timing=False,
        update_baselines=False,
        timeout_default=60,
        host_name="host",
        report_timing_only=True,
    )

    assert not report["perfect"]
    assert not report["timing_ok"]
    assert not report["timing_failed"]
    assert "(+100.0%)" in report["timing_status"]


def test_discover_fixtures_includes_root_and_private_only(tmp_path: Path):
    public_case = tmp_path / "public.json"
    public_case.write_text("{}", encoding="utf-8")
    private_dir = tmp_path / "private"
    private_dir.mkdir()
    private_case = private_dir / "private.json"
    private_case.write_text("{}", encoding="utf-8")
    artifact_dir = tmp_path / "output"
    artifact_dir.mkdir()
    (artifact_dir / "artifact.json").write_text("{}", encoding="utf-8")

    assert run_e2e.discover_fixtures(tmp_path) == [private_case, public_case]


def test_discover_fixtures_filters_root_and_private(tmp_path: Path):
    (tmp_path / "public-case.json").write_text("{}", encoding="utf-8")
    private_dir = tmp_path / "private"
    private_dir.mkdir()
    private_case = private_dir / "private-case.json"
    private_case.write_text("{}", encoding="utf-8")

    assert run_e2e.discover_fixtures(tmp_path, ["private"]) == [private_case]


def test_evaluate_fixture_timing_warns_below_default_fail_threshold():
    timing_ok, timing_failed, timing_status = run_e2e._evaluate_fixture_timing(
        {"timings": {"host": {"total": 10.0}}},
        {"total": 10.8},
        host_name="host",
        strict_timing=False,
        update_baselines=False,
    )

    assert timing_ok is False
    assert timing_failed is False
    assert "(+8.0%)" in timing_status


def test_evaluate_fixture_timing_fails_at_default_fail_threshold():
    timing_ok, timing_failed, timing_status = run_e2e._evaluate_fixture_timing(
        {"timings": {"host": {"total": 10.0}}},
        {"total": 11.0},
        host_name="host",
        strict_timing=False,
        update_baselines=False,
    )

    assert timing_ok is False
    assert timing_failed is True
    assert "(+10.0%)" in timing_status


def test_evaluate_fixture_timing_strict_fails_above_warn_threshold():
    timing_ok, timing_failed, timing_status = run_e2e._evaluate_fixture_timing(
        {"timings": {"host": {"total": 10.0}}},
        {"total": 10.6},
        host_name="host",
        strict_timing=True,
        update_baselines=False,
    )

    assert timing_ok is False
    assert timing_failed is True
    assert "(+6.0%)" in timing_status


def test_evaluate_fixture_timing_can_be_disabled_for_non_comparable_runs():
    timing_ok, timing_failed, timing_status = run_e2e._evaluate_fixture_timing(
        {"timing_disabled": True, "timings": {"host": {"total": 10.0}}},
        {"total": 99.0, "sampling": 50.0},
        host_name="host",
        strict_timing=False,
        update_baselines=False,
    )

    assert timing_ok is True
    assert timing_failed is False
    assert timing_status == "DISABLED"


def test_evaluate_fixture_timing_checks_sampling_per_host():
    timing_ok, timing_failed, timing_status = run_e2e._evaluate_fixture_timing(
        {"timings": {"host": {"total": 10.0, "sampling": 5.0}}},
        {"total": 10.0, "sampling": 5.6},
        host_name="host",
        strict_timing=False,
        update_baselines=False,
    )

    assert timing_ok is False
    assert timing_failed is True
    assert "sampling 5.6s vs 5.0s (+12.0%)" in timing_status


def test_evaluate_fixture_timing_fails_when_expected_sampling_is_missing():
    timing_ok, timing_failed, timing_status = run_e2e._evaluate_fixture_timing(
        {"timings": {"host": {"total": 10.0, "sampling": 5.0}}},
        {"total": 10.0},
        host_name="host",
        strict_timing=False,
        update_baselines=False,
    )

    assert timing_ok is False
    assert timing_failed is True
    assert timing_status.endswith("sampling missing")


def test_evaluate_fixture_timing_saves_new_host_metrics(tmp_path: Path):
    metadata_path = tmp_path / "fixture.json"
    metadata_path.write_text("{}\n", encoding="utf-8")
    metadata = {"_metadata_path": str(metadata_path), "timings": {}}

    timing_ok, timing_failed, timing_status = run_e2e._evaluate_fixture_timing(
        metadata,
        {"total": 10.0, "sampling": 5.0},
        host_name="host",
        strict_timing=False,
        update_baselines=False,
    )

    assert timing_ok is True
    assert timing_failed is False
    assert timing_status == "NEW BASELINE"
    assert metadata["timings"] == {"host": {"total": 10.0, "sampling": 5.0}}


def test_evaluate_fixture_timing_adds_new_metric_for_existing_host(tmp_path: Path):
    metadata_path = tmp_path / "fixture.json"
    metadata_path.write_text("{}\n", encoding="utf-8")
    metadata = {
        "_metadata_path": str(metadata_path),
        "timings": {"host": {"total": 10.0}},
    }

    timing_ok, timing_failed, timing_status = run_e2e._evaluate_fixture_timing(
        metadata,
        {"total": 10.0, "sampling": 5.0},
        host_name="host",
        strict_timing=False,
        update_baselines=False,
    )

    assert timing_ok is True
    assert timing_failed is False
    assert timing_status == "sampling NEW BASELINE; total 10.0s vs 10.0s (+0.0%)"
    assert metadata["timings"] == {"host": {"total": 10.0, "sampling": 5.0}}


def test_render_report_row_uses_fail_badge_for_hard_timing_regression():
    row = {
        "name": "fixture.json",
        "perfect": True,
        "timed_out": False,
        "quality_detail": "ok",
        "timing_ok": False,
        "timing_failed": True,
        "timing_strict": False,
        "timing_status": "11.0s vs 10.0s baseline (+10.0%)",
        "elapsed": 11.0,
        "md5_ok": True,
        "md5_status": "OK",
    }

    rendered = run_e2e._render_report_row(row, name_width=20)

    assert "Timing : FAIL" in rendered[2]


def test_suite_timing_summary_includes_wall_and_decode_sum():
    summary = run_e2e._suite_timing_summary(
        [{"elapsed": 10.0}, {"elapsed": 12.3}, {"elapsed": 0.7}],
        wall_elapsed=24.8,
    )

    assert summary == "24.8s total (decode sum 23.0s)"


def test_parse_quality_includes_vbs_slot_sampling_counts():
    quality = run_e2e.parse_quality(
        """
  VBS Slots sampled: 46744 decoded, 44998 OK, 1746 bad CRC
  VBS Blocks: 15040/15040 (100%) detected
  VBS Block Checksums: 15040 (100%) OK
  MFM Sectors CRC: 1760 (100%) correct
  Disk Sectors: 1759 (99%) correct, 1 (0%) bad
"""
    )

    assert quality["vbs_slots_decoded"] == 46744
    assert quality["vbs_slots_ok"] == 44998
    assert quality["vbs_slots_bad_crc"] == 1746


def test_quality_mismatches_support_min_and_max_bounds():
    actual = {
        "vbs_ok_blocks": 15040,
        "disk_sectors_bad": 2,
    }

    assert run_e2e._quality_mismatches(actual, {"vbs_ok_blocks_min": 15040, "disk_sectors_bad_max": 2}) == []
    assert run_e2e._quality_mismatches(actual, {"disk_sectors_bad_max": 1}) == ["disk_sectors_bad=2 max 1"]


def test_parse_quality_includes_missing_and_unrecovered_disk_sectors():
    quality = run_e2e.parse_quality(
        """
  MFM Sectors CRC: 1618 (91%) correct, 109 (6%) bad, 33 (1%) missing
  Disk Sectors: 1605 (91%) correct, 122 (6%) bad, 33 (1%) missing
"""
    )

    assert quality["mfm_sectors_missing"] == 33
    assert quality["disk_sectors_missing"] == 33
    assert quality["disk_sectors_unrecovered"] == 155


def test_parse_multi_backup_summary_reads_final_aggregate():
    summary = run_e2e.parse_multi_backup_summary(
        """
Final multi-disk summary (2 disks):
  001: VBS - OK
  002: Space Hulk - OK
  Total VBS blocks detected: 30080 (100%)
  Total VBS blocks missed: 0 (0%)
  Total correct tracks: 320 (100%)
  Total bad tracks: 0 (0%)
  Total correct sectors: 3520 (100%)
  Total bad sectors: 0 (0%)
"""
    )

    assert summary == {
        "disk_count": 2,
        "labels": ["VBS", "Space Hulk"],
        "statuses": ["OK", "OK"],
        "total_vbs_blocks_detected": 30080,
        "total_vbs_blocks_missed": 0,
        "total_correct_tracks": 320,
        "total_bad_tracks": 0,
        "total_correct_sectors": 3520,
        "total_bad_sectors": 0,
    }


def test_parse_multi_backup_gap_video_seconds_uses_video_timestamps():
    gaps = run_e2e.parse_multi_backup_gap_video_seconds(
        """
[0120A, 00:04.800s] Sampling VBS Blocks from video finished
[0200A, 00:08.000s] noise
[0300A, 00:12.000s] Backup header found (AmigaDOS Floppy): Second
"""
    )

    assert gaps == [7.2]


def test_multi_backup_exact_gap_ignores_float_representation_noise():
    mismatches = run_e2e._multi_backup_gap_mismatches(
        [44.92000000000001],
        {"disk_count": 2, "gap_video_seconds": [44.92]},
    )

    assert mismatches == []


def test_evaluate_fixture_multi_backup_checks_summary_and_gap():
    output = """
[83774A, 55:50.960s] Sampling VBS Blocks from video finished
[83720A, 55:54.200s] Backup header found (AmigaDOS Floppy): Space Hulk
Final multi-disk summary (2 disks):
  001: VBS - OK
  002: Space Hulk - OK
  Total VBS blocks detected: 30080 (100%)
  Total VBS blocks missed: 0 (0%)
  Total correct tracks: 320 (100%)
  Total bad tracks: 0 (0%)
  Total correct sectors: 3520 (100%)
  Total bad sectors: 0 (0%)
"""

    perfect, detail = run_e2e._evaluate_fixture_quality(
        output,
        {
            "multi_backup": {
                "disk_count": 2,
                "labels": ["VBS", "Space Hulk"],
                "statuses": ["OK", "OK"],
                "total_correct_tracks": 320,
                "total_bad_tracks": 0,
                "total_correct_sectors": 3520,
                "total_bad_sectors": 0,
                "gap_video_seconds_max": 4.0,
            }
        },
        Path("fixture.avi"),
        fs_fixture=False,
        interrupted_expected=False,
        timed_out=False,
    )

    assert perfect is True
    assert "multi=2 disks" in detail
    assert "gaps=3.240s" in detail


def test_parse_sampling_processing_time_uses_slowest_backup():
    output = """
Sampling Processing Time: 00m 12s 345ms
Sampling Processing Time: 00m 15s 678ms
"""

    assert run_e2e.parse_sampling_processing_time(output) == 15.678


def test_update_fixture_baseline_replaces_bounds_with_exact_semantic_contract(tmp_path):
    video_path = tmp_path / "fixture.mp4"
    output_dir = tmp_path / "fixture"
    nested_output_dir = output_dir / "nested"
    nested_output_dir.mkdir(parents=True)
    adf_path = nested_output_dir / "disk.adf"
    adf_path.write_bytes(b"adf")
    metadata = {
        "args": ["--repair-block", "sync,number"],
        "timeout": 180,
        "timing_disabled": True,
        "vbs_ok_blocks_min": 15000,
        "disk_sectors_bad_max": 1,
        "adfw_similarity_percent_min": 75.0,
        "output_contains": [
            "Backup header found (AmigaDOS Floppy): Disk",
            "VBS Slots sampled: 100 decoded, 100 OK, 0 bad CRC",
            "Video position:",
        ],
    }
    output = """
[0100A] Backup header found (AmigaDOS Floppy): Disk
VBS Slots sampled: 100 decoded, 100 OK, 0 bad CRC
VBS Blocks: 15040/15040 (100%) detected
VBS Block Checksums: 15040 (100%) OK
MFM Sectors CRC: 1760 (100%) correct
Disk Sectors: 1760 (100%) correct
Sampling Processing Time: 00m 12s 345ms
ADF-W ID: Disk [88.5%]
TOSEC ID: Disk (1990)(Example)
Track 000 (T00.0): VBS Slots: 100/100
Track 001 (T00.1): VBS Slots: 100/100
"""

    run_e2e._prepare_fixture_baseline_update(metadata)
    run_e2e._update_fixture_baseline(
        output,
        metadata,
        video_path,
        fs_fixture=False,
        interrupted_expected=False,
    )

    assert metadata["args"] == ["--repair-blocks", "sync,number,known"]
    assert metadata["timeout"] == 120
    assert "timing_disabled" not in metadata
    assert metadata["md5"] == run_e2e.compute_md5([adf_path])
    assert metadata["vbs_ok_blocks"] == 15040
    assert metadata["disk_sectors_bad"] == 0
    assert metadata["vbs_slots_decoded"] == 100
    assert not any(key.endswith(("_min", "_max")) for key in metadata)
    assert "sampling_processing_time_max_seconds" not in metadata
    assert metadata["adfw_similarity_percent"] == 88.5
    assert metadata["backup_names"] == ["Disk"]
    assert metadata["tosec_match"] == "Disk (1990)(Example)"
    assert metadata["recognized_track_range"] == {"start": 0, "count": 2}
    assert metadata["output_contains"] == ["Video position:"]
    assert metadata["output_absent"] == ["Bad sector list:", "Missing full data frames:", "Tracks missing:"]


def test_interrupted_baseline_does_not_forbid_missing_track_report():
    metadata = {"output_absent": ["Tracks missing:"]}

    run_e2e._set_output_guard_baseline(metadata, interrupted_expected=True, perfect=False)

    assert "output_absent" not in metadata


def test_allowed_missing_tracks_accepts_only_declared_track_holes():
    metadata = {
        "recognized_track_range": {"start": 0, "count": 3},
        "allowed_missing_tracks": [1],
    }
    output = """
Track 000 (T00.0): VBS Slots: 100/100
Track 002 (T01.0): VBS Slots: 100/100
"""

    assert run_e2e._output_mismatches(output, metadata) == []
    metadata["allowed_missing_tracks"] = [2]
    assert run_e2e._output_mismatches(output, metadata) == ["recognized_tracks mismatch (missing=[1])"]


def test_allowed_missing_tracks_removes_only_track_output_guard():
    metadata = {"allowed_missing_tracks": [51]}

    run_e2e._set_output_guard_baseline(metadata, interrupted_expected=False, perfect=False)

    assert "output_absent" not in metadata


def test_interrupted_track_baseline_records_only_observed_holes():
    metadata: dict[str, object] = {}
    output = """
Track 001 (T00.1): VBS Slots: 100/100
Track 003 (T01.1): VBS Slots: 100/100
"""

    run_e2e._set_recognized_track_baseline(metadata, output, interrupted_expected=True)

    assert metadata["recognized_track_range"] == {"start": 1, "count": 3}
    assert metadata["allowed_missing_tracks"] == [2]


def test_multi_backup_baseline_uses_extended_timeout():
    metadata = {"args": [], "multi_backup": {}}

    run_e2e._prepare_fixture_baseline_update(metadata)

    assert metadata["timeout"] == 180


def test_adfw_similarity_percent_min_uses_adfw_id_line():
    output = "ADF-W ID: Civilization v855.01 (1992)(MicroProse)(Disk 1 of 4)[tr pl] [76.4%]"

    assert run_e2e._output_mismatches(output, {"adfw_similarity_percent_min": 76.4}) == []


def test_adfw_similarity_percent_min_reports_regression():
    output = "ADF-W ID: Civilization v855.01 (1992)(MicroProse)(Disk 1 of 4)[tr pl] [75.0%]"

    mismatches = run_e2e._output_mismatches(output, {"adfw_similarity_percent_min": 76.4})

    assert mismatches == ["adfw_similarity_percent=75.0 min 76.4"]


def test_tosec_match_expectation_uses_tosec_id_line():
    output = "TOSEC ID: Torvak the Warrior (1990)(Core)(Disk 1 of 2)[cr HZ][t +6 Supplex]"
    name = "Torvak the Warrior (1990)(Core)(Disk 1 of 2)[cr HZ][t +6 Supplex]"

    assert run_e2e._output_mismatches(output, {"tosec_match": name}) == []


def test_tosec_match_expectation_rejects_wrong_name():
    output = "TOSEC ID: Torvak the Warrior (1990)(Core)(Disk 1 of 2)"

    mismatches = run_e2e._output_mismatches(output, {"tosec_match": "Other"})

    assert mismatches == ["tosec_match='Torvak the Warrior (1990)(Core)(Disk 1 of 2)' expected 'Other'"]


def test_tosec_match_expectation_rejects_no_match():
    output = "TOSEC ID: no match"

    mismatches = run_e2e._output_mismatches(output, {"tosec_match": "Torvak"})

    assert mismatches == ["tosec_match=None expected 'Torvak'"]


def test_backup_names_expectation_uses_header_results_in_order_without_duplicates():
    output = """
[0100A] Backup header found (AmigaDOS Floppy): First
[0200A] Backup header found (AmigaDOS Floppy): First
[0300A] Backup header found (FileSystem Standard): Second
"""

    assert run_e2e._output_mismatches(output, {"backup_names": ["First", "Second"]}) == []


def test_coerce_console_output_replaces_chars_missing_from_console_encoding():
    coerced = run_e2e._coerce_console_output("ok \ufffd", encoding="cp1250")

    assert coerced == "ok ?"
