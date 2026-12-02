from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from vbsdecode import _cli_decode_pipeline as decode_pipeline
from vbsdecode import _cli_presentation as presentation
from vbsdecode import _identification_preload as identification_preload
from vbsdecode import _output_paths as output_paths
from vbsdecode import _phase1_disk_pipeline as phase1_disk_pipeline
from vbsdecode import _phase2_summary as phase2_summary
from vbsdecode import _sequence_pipeline as sequence_pipeline
from vbsdecode import file_restore as file_restore_module
from vbsdecode._backup_index import _build_backup_index_entry_bound
from vbsdecode._cancellation import CancelRequest, DecodeCancelled
from vbsdecode.header_decode import HEADER_BLOCK_INDICES
from vbsdecode.png_input import FrameSource
from vbsdecode.vbs_dump import VbsDiskDump, VbsFrameReport, VbsTrackDump


def _pipeline_options_dict(kwargs: dict[str, object]) -> dict[str, object]:
    options = kwargs.get("options")
    if options is None:
        return kwargs
    return vars(options)


def test_run_decode_pipeline_preloads_adfw_once_for_identification(monkeypatch, tmp_path: Path) -> None:
    input_path = tmp_path / "capture.avi"
    input_path.write_bytes(b"stub")
    preloaded_tosec = object()
    preloaded_adfw = object()
    preload_calls: list[tuple[bool, bool, bool]] = []
    captured_preloads: list[tuple[object | None, object | None]] = []

    class FakeSource(FrameSource):
        video_dir = tmp_path

    sequence = SimpleNamespace(
        header=SimpleNamespace(parsed=SimpleNamespace(type_code=2, name="Disk")),
    )

    def fake_preload(*, identify_disk: bool, brief: bool, preload_adfw: bool, **_kwargs):
        preload_calls.append((identify_disk, brief, preload_adfw))
        return preloaded_tosec, preloaded_adfw

    def fake_dispatch(*, request):
        captured_preloads.append((request.preloaded_tosec_index, request.preloaded_adfw_index))
        return None, True, None

    monkeypatch.setattr(identification_preload, "_preload_identification_indexes", fake_preload)
    monkeypatch.setattr(decode_pipeline, "analyze_sequence", lambda *args, **kwargs: sequence)
    monkeypatch.setattr(decode_pipeline, "_dispatch_decode_pipeline_branch", fake_dispatch)

    rc = decode_pipeline._run_decode_pipeline(
        FakeSource(),
        input_path,
        identify_disk=True,
        brief=True,
        dry_run=True,
    )

    assert rc == 0
    assert preload_calls == [(True, True, True)]
    assert captured_preloads == [(preloaded_tosec, preloaded_adfw)]


def test_run_decode_pipeline_warns_once_for_floppy_only_options_on_file_backup(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    input_path = tmp_path / "filesystem.avi"
    input_path.write_bytes(b"stub")
    sequences = {
        None: SimpleNamespace(
            header=SimpleNamespace(
                parsed=SimpleNamespace(type_code=1, type_name="FileSystem Standard", name="Backup 1")
            )
        ),
        100: SimpleNamespace(
            header=SimpleNamespace(
                parsed=SimpleNamespace(type_code=1, type_name="FileSystem Standard", name="Backup 2")
            )
        ),
    }

    class FakeSource(FrameSource):
        video_dir = tmp_path

    monkeypatch.setattr(identification_preload, "_preload_identification_indexes", lambda **kwargs: (None, None))
    monkeypatch.setattr(
        decode_pipeline,
        "analyze_sequence",
        lambda source, start=None, **kwargs: sequences[start],
    )
    monkeypatch.setattr(
        decode_pipeline,
        "_handle_file_backup_sequence",
        lambda *, request: (100, True, None) if request.result is sequences[None] else (None, True, None),
    )

    rc = decode_pipeline._run_decode_pipeline(
        FakeSource(),
        input_path,
        supplied_cli_options=(
            "--repair-blocks",
            "--log-errors",
            "--output-format",
            "--col-jitter",
            "--y0-jitter",
            "--slot-phase-jitter",
        ),
    )

    assert rc == 0
    warning = "Warning: FileSystem Standard ignores floppy-only options: --output-format"
    assert capsys.readouterr().err.count(warning) == 1


def test_backup_index_entry_uses_user_facing_frames_for_interlaced_source():
    class FakeInterlacedSource:
        scan_mode = "i"
        source_fps = 25.0

        def video_time_seconds(self, frame: int) -> float:
            return frame / 50.0

        def frame_index_from_seconds(self, seconds: float) -> int:
            return int(seconds * 50)

        def to_progressive_frame_number(self, frame: int) -> int:
            return frame // 2

    entry = _build_backup_index_entry_bound(
        FakeInterlacedSource(),
        label="Disk",
        backup_type="AmigaDOS Floppy",
        backup_type_code=None,
        interrupted=False,
        lead_in_seconds=4.0,
        start_frame=112_712,
        end_frame=484_009,
        display_backup_label=lambda label, *, interrupted: label,
    )

    assert entry["start"] == {"time": "00:37:30", "frame": 56_256}
    assert entry["end"] == {"time": "02:41:20", "frame": 242_004}


@pytest.fixture(autouse=True)
def _record_file_backup_dumps(monkeypatch):
    """Routing tests use partial fake restore summaries; record dump saves instead of building real dumps."""
    saved: list[object] = []

    def save(request, summary) -> Path:
        saved.append(summary)
        return Path("vbss") / "dump.vbss"

    monkeypatch.setattr(decode_pipeline, "_save_file_backup_dump", save)
    return saved


@pytest.fixture(autouse=True)
def _adapt_run_decode_pipeline_kwargs(monkeypatch):
    original = decode_pipeline._run_decode_pipeline

    def wrapper(source, input_path, *args, **kwargs):
        if "options" in kwargs:
            return original(source, input_path, *args, **kwargs)
        return original(
            source,
            input_path,
            *args,
            options=decode_pipeline._RunDecodePipelineOptions(**kwargs),
        )

    monkeypatch.setattr(decode_pipeline, "_run_decode_pipeline", wrapper)


def test_detect_vbs_version_prefers_majority_or_forced_mode():
    assert decode_pipeline._detect_vbs_version(sum_count=10, crc8_count=3, forced_mode="auto") == "2.0"
    assert decode_pipeline._detect_vbs_version(sum_count=3, crc8_count=10, forced_mode="auto") == "1.0"
    assert decode_pipeline._detect_vbs_version(sum_count=5, crc8_count=5, forced_mode="auto") == "unknown"
    assert decode_pipeline._detect_vbs_version(sum_count=100, crc8_count=0, forced_mode="crc8") == "1.0"
    assert decode_pipeline._detect_vbs_version(sum_count=0, crc8_count=100, forced_mode="sum") == "2.0"
    assert (
        decode_pipeline._detect_vbs_version(
            sum_count=0,
            crc8_count=100,
            forced_mode="crc8",
            top_white_marker_detected=True,
        )
        == "3.0+"
    )


def test_collect_missing_full_data_frame_ranges_text_reports_interlaced_pair_gaps():
    dump = VbsDiskDump(
        label="disk",
        source_path="capture.avi",
        first_data_frame=0,
        detected_vbs_version="1.0",
        invocation={"scan": "i", "field_order": "tff"},
        tracks=(
            VbsTrackDump(
                source_track_index=0,
                start_frame=3996,
                track_nr=0,
                present_block_count=0,
                missing_block_count=0,
                selected_bad_checksum=0,
                selected_sum_checksum=0,
                selected_crc8_checksum=0,
                blocks=(),
                frame_reports=tuple(
                    VbsFrameReport(frame_number=frame_number, start_index=0, block_count=16)
                    for frame_number in range(3997, 4014)
                ),
            ),
        ),
    )

    assert (
        phase2_summary._collect_missing_full_data_frame_ranges_text(
            (dump,),
            valid_group_keys={0},
            multi_file_merge=False,
        )
        == "1998A"
    )

    assert (
        phase2_summary._collect_missing_full_data_frame_ranges_text(
            (dump,),
            valid_group_keys={0},
            multi_file_merge=False,
            unrecovered_group_keys=set(),
        )
        is None
    )

    assert (
        phase2_summary._collect_missing_full_data_frame_ranges_text(
            (dump,),
            valid_group_keys={0},
            multi_file_merge=False,
            unrecovered_group_keys={0},
        )
        == "1998A"
    )


def test_collect_missing_full_data_frame_ranges_text_ignores_progressive_dumps():
    dump = VbsDiskDump(
        label="disk",
        source_path="capture.avi",
        first_data_frame=0,
        detected_vbs_version="1.0",
        invocation={"scan": "p"},
        tracks=(
            VbsTrackDump(
                source_track_index=0,
                start_frame=0,
                track_nr=0,
                present_block_count=0,
                missing_block_count=0,
                selected_bad_checksum=0,
                selected_sum_checksum=0,
                selected_crc8_checksum=0,
                blocks=(),
                frame_reports=(VbsFrameReport(frame_number=10, start_index=0, block_count=16),),
            ),
        ),
    )

    assert (
        phase2_summary._collect_missing_full_data_frame_ranges_text(
            (dump,),
            valid_group_keys={0},
            multi_file_merge=False,
        )
        is None
    )


def test_align_phase1_track_tasks_to_scan_window_adjusts_interlaced_edges() -> None:
    class FakeSource(FrameSource):
        scan_mode = "i"

    adjusted = phase1_disk_pipeline._align_phase1_track_tasks_to_scan_window(
        FakeSource(),
        [(0, 3195), (1, 3213), (158, 6039), (159, 6057)],
        track_stride=18,
        scan_stop=6047,
    )

    # Every scheduled track must survive: a nominal start overshooting scan_stop
    # (idx 159 at 6057) is clamped back inside the window instead of being dropped.
    # Dropping it previously lost the final real track (T79.1); the streaming driver
    # refines each start from the previous track's sharp boundary regardless.
    assert adjusted == [(0, 3195), (1, 3213), (158, 6039), (159, 6040)]


def test_run_decode_pipeline_passes_scan_window_to_analyze_sequence(monkeypatch, tmp_path: Path):
    input_path = tmp_path / "classes.avi"
    input_path.write_bytes(b"stub")
    calls: list[tuple[int | None, int | None]] = []

    sequence = SimpleNamespace(
        first_data_frame=300,
        analysis_bbox=(48, 9, 752, 553),
        header=SimpleNamespace(
            bbox=(48, 9, 752, 553),
            row_offset=2,
            parsed=SimpleNamespace(type_code=1, type_name="FileSystem Standard", name="Windowed Backup"),
        ),
    )

    class FakeSource(FrameSource):
        video_dir = tmp_path

    def fake_analyze_sequence(source, start=None, stop=None, logger=None, **_kwargs):
        calls.append((start, stop))
        if start == 15000:
            return sequence
        raise ValueError("could not find complete sync/header/data sequence")

    def fake_restore_standard_filesystem_backup(source, result, output_path, **kwargs):
        return SimpleNamespace(last_frame=15123, resume_frame=15124, total_time=0.0, write_output_time=0.0)

    monkeypatch.setattr(decode_pipeline, "analyze_sequence", fake_analyze_sequence)
    monkeypatch.setattr(
        file_restore_module, "restore_standard_filesystem_backup", fake_restore_standard_filesystem_backup
    )

    rc = decode_pipeline._run_decode_pipeline(
        FakeSource(),
        input_path,
        verbose=False,
        scan_start=15000,
        scan_stop=37500,
    )

    assert rc == 0
    assert calls == [(15000, 37500), (15124, 37500)]


def test_run_decode_pipeline_scans_only_selected_restore_windows(monkeypatch, tmp_path: Path):
    """--restore-backup 5,6,12 must not decode the backups between the selected windows."""
    input_path = tmp_path / "tape.avi"
    input_path.write_bytes(b"stub")
    calls: list[tuple[int | None, int | None]] = []

    def backup(first_data_frame: int, name: str):
        return SimpleNamespace(
            first_data_frame=first_data_frame,
            analysis_bbox=(48, 9, 752, 553),
            header=SimpleNamespace(
                bbox=(48, 9, 752, 553),
                row_offset=2,
                parsed=SimpleNamespace(type_code=1, type_name="FileSystem Standard", name=name),
            ),
        )

    sequences = {1000: backup(1010, "Five"), 1300: backup(1310, "Six"), 5000: backup(5010, "Twelve")}
    resume_frames = {1010: 1250, 1310: 1600, 5010: 5400}

    class FakeSource(FrameSource):
        video_dir = tmp_path

    def fake_analyze_sequence(source, start=None, stop=None, logger=None, **_kwargs):
        # Like a real scan: the first backup that starts inside [start, stop].
        calls.append((start, stop))
        for sequence_start in sorted(sequences):
            if start <= sequence_start <= stop:
                return sequences[sequence_start]
        raise ValueError("could not find complete sync/header/data sequence")

    output_names: list[str] = []

    def fake_restore(source, result, output_path, **kwargs):
        output_names.append(output_path.name)
        resume = resume_frames[result.first_data_frame]
        return SimpleNamespace(last_frame=resume - 1, resume_frame=resume, total_time=0.0, write_output_time=0.0)

    monkeypatch.setattr(decode_pipeline, "analyze_sequence", fake_analyze_sequence)
    monkeypatch.setattr(file_restore_module, "restore_standard_filesystem_backup", fake_restore)

    rc = decode_pipeline._run_decode_pipeline(
        FakeSource(),
        input_path,
        verbose=False,
        scan_start=1000,
        scan_stop=5500,
        scan_windows=((1000, 1600), (5000, 5500)),
        restore_backup_numbers=((1000, 1299, 5), (1300, 1600, 6), (5000, 5500, 12)),
    )

    assert rc == 0
    # Restored outputs keep the backup numbers of the index, not the running order 001, 002, 003.
    assert output_names == ["005 - Five", "006 - Six", "012 - Twelve"]
    # Backups 5 and 6 share the merged first window; after it the scan jumps straight to 5000.
    assert calls == [(1000, 1600), (1250, 1600), (1600, 1600), (5000, 5500), (5400, 5500)]
    assert all(start is None or not 1600 < start < 5000 for start, _stop in calls)


def test_scan_bounds_for_next_sequence_jumps_over_gaps_between_restore_windows():
    windows = ((100, 200), (500, 600))
    bounds = sequence_pipeline._scan_bounds_for_next_sequence

    assert bounds(100, 600, None) == (100, 600, False)
    assert bounds(150, 600, windows) == (150, 200, False)
    assert bounds(201, 600, windows) == (500, 600, False)
    assert bounds(None, 600, windows) == (100, 200, False)
    assert bounds(601, 600, windows)[2] is True


def _analysis_request(next_start: int) -> sequence_pipeline._SequenceAnalysisRequest:
    return sequence_pipeline._SequenceAnalysisRequest(
        source=None,
        next_start=next_start,
        scan_stop=None,
        verbose=False,
        show_timestamps=False,
        show_wall_time=False,
        start_time=0.0,
        brief=True,
        scan_start=next_start,
        analysis_bbox_override=None,
        detect_vbs3_marker=False,
        decoded_any=True,
        run_timings=sequence_pipeline._RunTimings(),
    )


def test_analyze_in_scan_windows_moves_to_next_window_when_one_has_no_more_backups():
    seen: list[tuple[int, int, bool]] = []

    def analyze(*, request):
        seen.append((request.next_start, request.scan_stop, request.continue_on_missing))
        return (None, None) if request.next_start < 500 else ("backup", None)

    result = sequence_pipeline._analyze_in_scan_windows(
        analyze, _analysis_request(150), default_scan_stop=600, scan_windows=((100, 200), (500, 600))
    )

    assert result == ("backup", None, 500, 600)
    assert seen == [(150, 200, True), (500, 600, False)]


def test_analyze_in_scan_windows_stops_on_cancel_and_after_last_window():
    def cancelled(*, request):
        return None, 0

    windows = ((100, 200), (500, 600))
    assert (
        sequence_pipeline._analyze_in_scan_windows(
            cancelled, _analysis_request(150), default_scan_stop=600, scan_windows=windows
        )[1]
        == 0
    )
    assert (
        sequence_pipeline._analyze_in_scan_windows(
            cancelled, _analysis_request(601), default_scan_stop=600, scan_windows=windows
        )[1]
        == -1
    )


def test_resolve_restore_scan_windows_sorts_and_merges_touching_windows():
    from vbsdecode._backup_index import _RestoreBackupWindow
    from vbsdecode._cli_video_mode import _merge_restore_scan_windows, _resolve_restore_backup_frames

    def window(number: int, start: int, end: int) -> _RestoreBackupWindow:
        return _RestoreBackupWindow(Path("index.json"), number, f"B{number}", start, end)

    deps = SimpleNamespace(
        parser=None,
        resolve_scan_window=lambda source, parser, scan_from, scan_to, start, end: (start * 2, end * 2 + 1),
    )
    windows = (window(12, 900, 950), window(5, 100, 200), window(6, 200, 300))

    frames = _resolve_restore_backup_frames(None, windows, deps=deps)

    assert frames == ((200, 401, 5), (400, 601, 6), (1800, 1901, 12))
    assert _merge_restore_scan_windows(frames) == ((200, 601), (1800, 1901))
    assert _resolve_restore_backup_frames(None, None, deps=deps) is None
    assert _merge_restore_scan_windows(None) is None


def test_restore_backup_number_follows_the_index_window_of_the_backup():
    numbers = ((200, 401, 5), (400, 601, 6), (1800, 1901, 12))
    number = sequence_pipeline._restore_backup_number

    assert number(SimpleNamespace(first_data_frame=250), numbers, 1) == 5
    assert number(SimpleNamespace(first_data_frame=500), numbers, 2) == 6
    assert number(SimpleNamespace(first_data_frame=1850), numbers, 3) == 12
    assert number(SimpleNamespace(first_data_frame=250), None, 7) == 7


def test_analyze_sequence_for_pipeline_disables_weak_data_only_after_first_backup(monkeypatch, tmp_path: Path):
    captured: list[tuple[bool, bool]] = []

    class FakeSource(FrameSource):
        video_dir = tmp_path

        def frame_numbers(self) -> list[int]:
            return []

    def fake_analyze_sequence(source, **kwargs):
        captured.append((kwargs["allow_start_without_sync"], kwargs["allow_weak_data_only_without_sync"]))
        return SimpleNamespace()

    monkeypatch.setattr(decode_pipeline, "analyze_sequence", fake_analyze_sequence)

    result, finish_rc = sequence_pipeline._analyze_sequence_for_pipeline(
        request=sequence_pipeline._SequenceAnalysisRequest(
            source=FakeSource(),
            next_start=100,
            scan_stop=200,
            verbose=False,
            show_timestamps=False,
            show_wall_time=False,
            start_time=0.0,
            brief=True,
            scan_start=100,
            analysis_bbox_override=None,
            detect_vbs3_marker=False,
            decoded_any=True,
            run_timings=decode_pipeline._RunTimings(),
        ),
        deps=decode_pipeline._sequence_analysis_deps(),
    )

    assert result is not None
    assert finish_rc is None
    assert captured == [(False, False)]


def _sequence_branch_request(tmp_path: Path, *, type_code: int) -> sequence_pipeline._RunDecodeBranchRequest:
    class FakeSource(FrameSource):
        video_dir = tmp_path

    return sequence_pipeline._RunDecodeBranchRequest(
        source=FakeSource(),
        result=SimpleNamespace(header=SimpleNamespace(parsed=SimpleNamespace(type_code=type_code))),
        input_path=tmp_path / "capture.avi",
        disk_index=1,
        output_root=None,
        scan_start=None,
        scan_stop=None,
        tracks=160,
        verbose=False,
        very_verbose=False,
        verify_amiga_dos=False,
        vbs_mode="auto",
        block_selection="vbss",
        repair=True,
        desperate_repair=False,
        repair_blocks=None,
        row_jitter=0,
        y0_jitter=0,
        col_jitter=0,
        log_errors=False,
        dry_run=True,
        brief=False,
        invocation_options=None,
        output_format="adf",
        window_scan=False,
        skip_redundant_repeats=False,
        repair_budget=None,
        split_log=False,
        split=False,
        identify_disk=False,
        id_threshold=0.85,
        preloaded_tosec_index=None,
        preloaded_adfw_index=None,
        start_time=0.0,
        show_timestamps=False,
        show_wall_time=False,
        run_timings=decode_pipeline._RunTimings(),
        decoded_summaries=[],
        backup_index_entries=[],
        supplied_cli_options=("--output-format",),
        file_backup_option_warning_state=set(),
    )


def test_dispatch_decode_pipeline_branch_routes_file_backup(tmp_path: Path) -> None:
    request = _sequence_branch_request(tmp_path, type_code=1)
    restore_handler = object()
    captured_requests: list[object] = []
    warnings: list[tuple[object, tuple[str, ...], set[str]]] = []

    def handle_file_backup_sequence(*, request):
        captured_requests.append(request)
        return 100, True, None

    def reject_disk_sequence(**_kwargs):
        raise AssertionError("disk branch should not run")

    result = sequence_pipeline._dispatch_decode_pipeline_branch(
        request=request,
        deps=sequence_pipeline._RunDecodeBranchDeps(
            file_backup_restore_handler=lambda _type_code: restore_handler,
            warn_ignored_file_backup_options=lambda result, options, state: warnings.append((result, options, state)),
            handle_file_backup_sequence=handle_file_backup_sequence,
            handle_disk_decode_sequence=reject_disk_sequence,
        ),
    )

    assert result == (100, True, None)
    assert len(captured_requests) == 1
    assert isinstance(captured_requests[0], sequence_pipeline._FileBackupSequenceRequest)
    assert captured_requests[0].file_backup_restore is restore_handler
    assert warnings == [(request.result, request.supplied_cli_options, request.file_backup_option_warning_state)]


def test_dispatch_decode_pipeline_branch_routes_floppy_backup(tmp_path: Path) -> None:
    request = _sequence_branch_request(tmp_path, type_code=2)
    captured_requests: list[object] = []

    def reject_file_sequence(**_kwargs):
        raise AssertionError("file branch should not run")

    def handle_disk_decode_sequence(*, request):
        captured_requests.append(request)
        return None, True, None

    result = sequence_pipeline._dispatch_decode_pipeline_branch(
        request=request,
        deps=sequence_pipeline._RunDecodeBranchDeps(
            file_backup_restore_handler=lambda _type_code: None,
            warn_ignored_file_backup_options=lambda *_args: None,
            handle_file_backup_sequence=reject_file_sequence,
            handle_disk_decode_sequence=handle_disk_decode_sequence,
        ),
    )

    assert result == (None, True, None)
    assert len(captured_requests) == 1
    assert isinstance(captured_requests[0], sequence_pipeline._DiskDecodeSequenceRequest)


def test_run_decode_pipeline_dumps_bbox_representatives_when_requested(monkeypatch, tmp_path: Path):
    input_path = tmp_path / "dumped.avi"
    input_path.write_bytes(b"stub")
    index_path = tmp_path / "dumped" / "index.json"
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text("stale\n", encoding="utf-8")

    sequence = SimpleNamespace(
        sync_frames=(144, 145),
        header_frame=146,
        first_data_frame=147,
        data_decode=SimpleNamespace(start_frame=147, bbox=(16, 18, 720, 562), row_offset=0),
        analysis_bbox=(16, 18, 720, 562),
        header=SimpleNamespace(
            sync_frame=145,
            bbox=(16, 18, 720, 562),
            variant="raw",
            block_indices=HEADER_BLOCK_INDICES,
            parsed=SimpleNamespace(type_code=2, name="Dump Disk"),
        ),
    )

    class FakeSource(FrameSource):
        video_dir = tmp_path

    def fake_analyze_sequence(source, start=None, stop=None, logger=None, **_kwargs):
        if start is None:
            return sequence
        raise ValueError("could not find complete sync/header/data sequence")

    def fake_decode_analyzed_disk(source, result, output_path, **kwargs):
        return decode_pipeline._DiskDecodeSummary(
            output_path=output_path,
            label=result.header.parsed.name,
            first_data_frame=result.data_decode.start_frame,
            last_frame=3475,
            correct_tracks=160,
            bad_tracks=0,
            correct_sectors=1760,
            bad_sectors=0,
            total_time=0.0,
            phase_timings=decode_pipeline._DiskPhaseTimings(track_count=160),
        )

    monkeypatch.setattr(decode_pipeline, "analyze_sequence", fake_analyze_sequence)
    monkeypatch.setattr(decode_pipeline, "_decode_analyzed_disk", fake_decode_analyzed_disk)

    rc = decode_pipeline._run_decode_pipeline(FakeSource(), input_path, tracks=160, verbose=False)

    assert rc == 0
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    assert len(payload["backups"]) == 1
    assert payload["backups"][0]["backup_name"] == "Dump Disk"
    assert index_path.with_suffix(".html").exists()


def test_run_decode_pipeline_passes_global_wall_start_time_to_disk_decode(monkeypatch, tmp_path: Path):
    input_path = tmp_path / "capture.avi"
    input_path.write_bytes(b"stub")

    sequence = SimpleNamespace(
        data_decode=SimpleNamespace(start_frame=596, bbox=(16, 15, 720, 559), row_offset=0),
        header=SimpleNamespace(parsed=SimpleNamespace(type_code=2, name="Wall Clock Disk")),
    )
    captured_kwargs: dict[str, object] = {}

    class FakeSource(FrameSource):
        video_dir = tmp_path

    perf_values = iter((10.0, 25.0, 25.0, 25.0, 25.0))

    def fake_perf_counter():
        return next(perf_values, 25.0)

    def fake_analyze_sequence(source, start=None, stop=None, logger=None, **_kwargs):
        if start is None:
            return sequence
        raise ValueError("could not find complete sync/header/data sequence")

    def fake_decode_analyzed_disk(source, result, output_path, **kwargs):
        captured_kwargs.update(_pipeline_options_dict(kwargs))
        return decode_pipeline._DiskDecodeSummary(
            output_path=output_path,
            label=result.header.parsed.name,
            first_data_frame=result.data_decode.start_frame,
            last_frame=3475,
            correct_tracks=160,
            bad_tracks=0,
            correct_sectors=1760,
            bad_sectors=0,
            total_time=0.0,
            phase_timings=decode_pipeline._DiskPhaseTimings(track_count=160),
        )

    monkeypatch.setattr(decode_pipeline.time, "perf_counter", fake_perf_counter)
    monkeypatch.setattr(decode_pipeline, "analyze_sequence", fake_analyze_sequence)
    monkeypatch.setattr(decode_pipeline, "_decode_analyzed_disk", fake_decode_analyzed_disk)

    rc = decode_pipeline._run_decode_pipeline(FakeSource(), input_path, tracks=160, verbose=False, show_wall_time=True)

    assert rc == 0
    assert captured_kwargs["start_time"] == 25.0
    assert captured_kwargs["wall_start_time"] == 10.0


def test_run_decode_pipeline_decodes_multiple_disks(monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    input_path = tmp_path / "64plus4-01-03.avi"
    input_path.write_bytes(b"stub")

    starts: list[int | None] = []
    outputs: list[tuple[Path, str | None]] = []

    sequences = {
        None: SimpleNamespace(
            data_decode=SimpleNamespace(start_frame=596, bbox=(16, 15, 720, 559), row_offset=0),
            header=SimpleNamespace(parsed=SimpleNamespace(type_code=2, name="64+4 PD Disk #1")),
        ),
        3476: SimpleNamespace(
            data_decode=SimpleNamespace(start_frame=4120, bbox=(16, 15, 720, 559), row_offset=0),
            header=SimpleNamespace(parsed=SimpleNamespace(type_code=2, name="64+4 PD Disk #2")),
        ),
    }

    class FakeSource(FrameSource):
        video_dir = tmp_path

        @property
        def source_fps(self) -> float:
            return 25.0

        def video_time_seconds(self, frame_number: int) -> float:
            return frame_number / 25.0

        def frame_index_from_seconds(self, seconds: float) -> int:
            return int(round(seconds * 25.0))

    def fake_analyze_sequence(source, start=None, stop=None, logger=None, **_kwargs):
        starts.append(start)
        if start not in sequences:
            raise ValueError("could not find complete sync/header/data sequence")
        return sequences[start]

    def fake_decode_analyzed_disk(source, result, output_path, **kwargs):
        outputs.append((output_path, kwargs["options"].previous_backup_label))
        if result.header.parsed.name.endswith("#1"):
            last_frame = 3475
            bad_sectors = 0
            disk_identification = {"selected_source": "tosec"}
        else:
            last_frame = 6999
            bad_sectors = 2
            disk_identification = {"selected_source": "adfw", "selected_similarity_ratio": 0.981}
        return decode_pipeline._DiskDecodeSummary(
            output_path=output_path,
            label=result.header.parsed.name,
            first_data_frame=result.data_decode.start_frame,
            last_frame=last_frame,
            correct_tracks=160,
            bad_tracks=0,
            correct_sectors=1760 - bad_sectors,
            bad_sectors=bad_sectors,
            total_time=0.0,
            phase_timings=decode_pipeline._DiskPhaseTimings(track_count=160),
            total_vbs_blocks_detected=15040,
            total_vbs_blocks_missed=0,
            sum_checksum_matches=15040,
            crc8_checksum_matches=0,
            detected_vbs_version="2.0",
            disk_identification=disk_identification,
            quality_score_bp=10_000 if result.header.parsed.name.endswith("#1") else 9_810,
        )

    monkeypatch.setattr(decode_pipeline, "analyze_sequence", fake_analyze_sequence)
    monkeypatch.setattr(decode_pipeline, "_decode_analyzed_disk", fake_decode_analyzed_disk)

    rc = decode_pipeline._run_decode_pipeline(FakeSource(), input_path, tracks=160, verbose=False)

    assert rc == 0
    assert starts == [None, 3476, 7000]
    assert outputs == [
        (tmp_path / "64plus4-01-03" / "001 - 64+4 PD Disk #1.adf", None),
        (tmp_path / "64plus4-01-03" / "002 - 64+4 PD Disk #2.adf", "64+4 PD Disk #1"),
    ]
    index_path = tmp_path / "64plus4-01-03" / "index.json"
    assert index_path.exists()
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    assert payload["title"] == "Tape Log of 64plus4-01-03"
    assert payload["video"] == "64plus4-01-03.avi - 4 B"
    assert [
        (entry["backup_number"], entry["backup_name"], entry["start"]["frame"], entry["end"]["frame"])
        for entry in payload["backups"]
    ] == [
        (1, "64+4 PD Disk #1", 496, 3475),
        (2, "64+4 PD Disk #2", 4020, 6999),
    ]
    assert payload["backups"][0]["identification"] == "TOSEC 100%"
    assert payload["backups"][1]["identification"] == "ADF-W 98.1%"
    assert payload["summary"]["Indexed backups"] == 2
    assert payload["summary"]["Detected VBS version"] == "2.0"
    assert payload["summary"]["Total VBS blocks detected"] == "30080 (100.00%)"
    assert payload["summary"]["Total VBS blocks missed"] == "0 (0.00%)"
    assert payload["summary"]["Recovered backups"] == 2
    assert payload["summary"]["Interrupted"] == 0
    assert payload["summary"]["Scored backups"] == 2
    assert payload["summary"]["100% score"] == 1
    assert payload["summary"]["With errors"] == 1
    assert payload["summary"]["Bad sectors"] == 2
    assert payload["totals"]["Total Score"] == "99.05%"
    assert payload["totals"]["Total Time Taken"]
    assert payload["created_at"]
    content = index_path.with_suffix(".html").read_text(encoding="utf-8")
    assert f"{presentation._PROGRAM_VERSION_TITLE} by ZeeWolf/PAFPG" in content
    assert "data:image/png;base64," in content
    captured = capsys.readouterr().out
    assert "Final multi-disk summary (2 disks):" in captured
    assert "Saved backup index:" in captured
    assert "001: 64+4 PD Disk #1 - OK" in captured
    assert "002: 64+4 PD Disk #2 - 2 bad sectors" in captured
    assert "Total VBS blocks detected: 30080 (100%)" in captured
    assert "Total correct tracks:      320 (100%)" in captured
    assert "Total correct sectors:     3518 (99%)" in captured
    assert "Total bad sectors:         2 (0%)" in captured
    assert captured.index("Detected VBS version:      2.0 (sum=30080, crc8=0)") < captured.index(
        "Total VBS blocks detected: 30080 (100%)"
    )
    assert "Backups interrupted:       0" in captured
    assert "Backups scored:            2" in captured
    assert "Backups at 100% score:     1" in captured
    assert "Backups with errors:       1" in captured
    assert "Total score:               99.05%" in captured
    assert "Hints:" not in captured
    assert "Total Time Taken:" in captured


def test_run_decode_pipeline_unexpected_exception_still_writes_partial_index(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    input_path = tmp_path / "crash-late.avi"
    input_path.write_bytes(b"stub")

    class FakeSource(FrameSource):
        video_dir = tmp_path

        @property
        def video_info(self) -> str:
            return "720x576, 25.00 fps, 25000 frames, 1000.0s"

    def _sequence(name: str):
        return SimpleNamespace(
            header=SimpleNamespace(parsed=SimpleNamespace(type_code=2, type_name="Floppy", name=name))
        )

    sequences = {
        None: _sequence("Disk 1"),
        101: _sequence("Disk 2"),
        201: _sequence("Disk 3"),
    }

    def fake_analyze_sequence(source, start=None, stop=None, logger=None, **_kwargs):
        return sequences[start]

    monkeypatch.setattr(decode_pipeline, "analyze_sequence", fake_analyze_sequence)
    monkeypatch.setattr(identification_preload, "_preload_identification_indexes", lambda **_kwargs: (None, None))

    call_count = 0

    def fake_dispatch(*, request):
        nonlocal call_count
        call_count += 1
        if call_count == 3:
            raise RuntimeError("boom near end")
        label = f"Disk {call_count}"
        last_frame = 100 * call_count
        request.decoded_summaries.append(
            decode_pipeline._DiskDecodeSummary(
                output_path=tmp_path / f"{label}.adf",
                label=label,
                first_data_frame=10 * call_count,
                last_frame=last_frame,
                correct_tracks=160,
                bad_tracks=0,
                correct_sectors=1760,
                bad_sectors=0,
                total_time=0.0,
                phase_timings=decode_pipeline._DiskPhaseTimings(track_count=160),
            )
        )
        request.backup_index_entries.append(
            {
                "backup_name": label,
                "backup_type": "💾",
                "bad_sectors": 0,
                "disk_identification": None,
                "start": {"time": f"00:00:0{call_count}", "frame": 10 * call_count},
                "end": {"time": f"00:00:1{call_count}", "frame": last_frame},
            }
        )
        return last_frame + 1, True, None

    monkeypatch.setattr(decode_pipeline, "_dispatch_decode_pipeline_branch", fake_dispatch)

    rc = decode_pipeline._run_decode_pipeline(FakeSource(), input_path, verbose=False)

    assert rc == 1
    captured = capsys.readouterr()
    out = captured.out
    err = captured.err
    index_path = tmp_path / "crash-late" / "index.json"
    assert index_path.exists()
    content = index_path.read_text(encoding="utf-8")
    assert "Disk 1" in content
    assert "Disk 2" in content
    assert "Disk 3" not in content
    assert "Saved backup index:" in out
    assert "Final multi-disk summary (2 disks):" in out
    assert "Fatal decode error; writing partial summary and backup index before exit." in err
    assert "RuntimeError: boom near end" in err


@pytest.mark.parametrize("parity", [0, 1, None])
def test_split_backup_log_reports_repeated_fields_only_when_detected(parity):
    source = SimpleNamespace(
        repeated_field_parity=parity,
        repeated_field_detection_frame=6794,
        display_frame_id=str,
        video_time_seconds=lambda frame: frame / 50,
    )
    result = SimpleNamespace(header=SimpleNamespace(parsed=SimpleNamespace(name="Disk", type_name="Floppy")))

    text = decode_pipeline._format_split_backup_header_log_text(source, result, show_timestamps=False)

    assert ("Repeated fields detected: using one new field per video frame" in text) is (parity is not None)
    if parity is not None:
        assert "[6794, 02:15.880s] Repeated fields detected:" in text


def test_run_decode_pipeline_writes_split_backup_log_next_to_vbss(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    input_path = tmp_path / "capture.avi"
    input_path.write_bytes(b"stub")

    result = SimpleNamespace(
        data_decode=SimpleNamespace(start_frame=120, bbox=(16, 15, 720, 559), row_offset=0),
        header=SimpleNamespace(
            header_frame=100,
            parsed=SimpleNamespace(type_code=2, name="Workbench3.0", type_name="AmigaDOS Floppy"),
        ),
    )
    starts: list[int | None] = []

    class FakeSource(FrameSource):
        video_dir = tmp_path

        def video_time_seconds(self, frame_number: int) -> float:
            return frame_number / 25.0

        def display_frame_id(self, frame_number: int) -> str:
            return f"{frame_number}A"

        def frame_index_from_seconds(self, seconds: float) -> int:
            return int(round(seconds * 25.0))

    def fake_analyze_sequence(source, start=None, stop=None, logger=None, **_kwargs):
        starts.append(start)
        if start is None:
            return result
        raise ValueError("could not find complete sync/header/data sequence")

    def fake_decode_analyzed_disk(source, result, output_path, **kwargs):
        print("split-backup-log-line")
        assert _pipeline_options_dict(kwargs)["split_log"] is True
        return decode_pipeline._DiskDecodeSummary(
            output_path=output_path,
            label=result.header.parsed.name,
            first_data_frame=result.data_decode.start_frame,
            last_frame=650,
            correct_tracks=160,
            bad_tracks=0,
            correct_sectors=1760,
            bad_sectors=0,
            total_time=0.0,
            phase_timings=decode_pipeline._DiskPhaseTimings(track_count=160),
            vbs_dump_path=tmp_path / "capture" / "vbss" / "001 - Workbench3.0.vbss",
        )

    monkeypatch.setattr(decode_pipeline, "analyze_sequence", fake_analyze_sequence)
    monkeypatch.setattr(decode_pipeline, "_decode_analyzed_disk", fake_decode_analyzed_disk)

    rc = decode_pipeline._run_decode_pipeline(FakeSource(), input_path, split_log=True, verbose=False)

    assert rc == 0
    assert starts == [None, 651]
    split_log_path = tmp_path / "capture" / "logs" / "001 - Workbench3.0.log"
    assert split_log_path.exists()
    content = split_log_path.read_text(encoding="utf-8")
    assert "Command:" in content
    header_line = "[0100A] Backup header found (AmigaDOS Floppy): Workbench3.0"
    assert header_line in content
    assert "split-backup-log-line" in content
    assert content.index(header_line) < content.index("split-backup-log-line")
    assert (
        decode_pipeline._format_split_backup_header_log_text(FakeSource(), result, show_timestamps=True).strip()
        == "[0100A, 00:04.000s] Backup header found (AmigaDOS Floppy): Workbench3.0"
    )
    captured = capsys.readouterr().out
    assert "Saved backup log:" in captured


def test_run_decode_pipeline_floppy_continues_from_last_frame_not_resume_frame(monkeypatch, tmp_path: Path):
    input_path = tmp_path / "resume.avi"
    input_path.write_bytes(b"stub")

    starts: list[int | None] = []

    sequences = {
        None: SimpleNamespace(
            data_decode=SimpleNamespace(start_frame=596, bbox=(16, 15, 720, 559), row_offset=0),
            header=SimpleNamespace(parsed=SimpleNamespace(type_code=2, name="Backup 1")),
        ),
        3476: SimpleNamespace(
            data_decode=SimpleNamespace(start_frame=4120, bbox=(16, 15, 720, 559), row_offset=0),
            header=SimpleNamespace(parsed=SimpleNamespace(type_code=2, name="Backup 2")),
        ),
    }

    class FakeSource(FrameSource):
        video_dir = tmp_path

    def fake_analyze_sequence(source, start=None, stop=None, logger=None, **_kwargs):
        starts.append(start)
        if start not in sequences:
            raise ValueError("could not find complete sync/header/data sequence")
        return sequences[start]

    def fake_decode_analyzed_disk(source, result, output_path, **kwargs):
        if result.header.parsed.name == "Backup 1":
            return decode_pipeline._DiskDecodeSummary(
                output_path=output_path,
                label=result.header.parsed.name,
                first_data_frame=result.data_decode.start_frame,
                last_frame=3475,
                correct_tracks=160,
                bad_tracks=0,
                correct_sectors=1760,
                bad_sectors=0,
                total_time=0.0,
                phase_timings=decode_pipeline._DiskPhaseTimings(track_count=160),
                resume_frame=2000,
            )
        return decode_pipeline._DiskDecodeSummary(
            output_path=output_path,
            label=result.header.parsed.name,
            first_data_frame=result.data_decode.start_frame,
            last_frame=6999,
            correct_tracks=160,
            bad_tracks=0,
            correct_sectors=1760,
            bad_sectors=0,
            total_time=0.0,
            phase_timings=decode_pipeline._DiskPhaseTimings(track_count=160),
        )

    monkeypatch.setattr(decode_pipeline, "analyze_sequence", fake_analyze_sequence)
    monkeypatch.setattr(decode_pipeline, "_decode_analyzed_disk", fake_decode_analyzed_disk)

    rc = decode_pipeline._run_decode_pipeline(FakeSource(), input_path, tracks=160, verbose=False)

    assert rc == 0
    assert starts == [None, 3476, 7000]


def test_run_decode_pipeline_prints_total_time_for_single_non_verbose_run(
    monkeypatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
):
    input_path = tmp_path / "single.avi"
    input_path.write_bytes(b"stub")

    sequence = SimpleNamespace(
        data_decode=SimpleNamespace(start_frame=596, bbox=(16, 15, 720, 559), row_offset=0),
        header=SimpleNamespace(parsed=SimpleNamespace(type_code=2, name="Single Disk")),
    )
    perf_values = iter((10.0, 10.1, 10.2, 11.0, 11.1, 12.5))

    class FakeSource(FrameSource):
        video_dir = tmp_path

    def fake_analyze_sequence(source, start=None, stop=None, logger=None, **_kwargs):
        if start is None:
            return sequence
        raise ValueError("could not find complete sync/header/data sequence")

    def fake_decode_analyzed_disk(source, result, output_path, **kwargs):
        return decode_pipeline._DiskDecodeSummary(
            output_path=output_path,
            label=result.header.parsed.name,
            first_data_frame=result.data_decode.start_frame,
            last_frame=3475,
            correct_tracks=160,
            bad_tracks=0,
            correct_sectors=1760,
            bad_sectors=0,
            total_time=0.0,
            phase_timings=decode_pipeline._DiskPhaseTimings(track_count=160),
        )

    monkeypatch.setattr(decode_pipeline, "analyze_sequence", fake_analyze_sequence)
    monkeypatch.setattr(decode_pipeline, "_decode_analyzed_disk", fake_decode_analyzed_disk)
    monkeypatch.setattr(decode_pipeline.time, "perf_counter", lambda: next(perf_values, 12.5))

    rc = decode_pipeline._run_decode_pipeline(FakeSource(), input_path, tracks=160, verbose=False)

    assert rc == 0
    captured = capsys.readouterr().out
    assert "Total Time Taken: 00m 02s 500ms" in captured


def test_run_decode_pipeline_treats_tracks_as_per_disk_limit(monkeypatch, tmp_path: Path):
    input_path = tmp_path / "pang.avi"
    input_path.write_bytes(b"stub")
    analyze_calls: list[int | None] = []

    sequences = {
        None: SimpleNamespace(
            data_decode=SimpleNamespace(start_frame=537, bbox=(48, 10, 752, 554), row_offset=2),
            header=SimpleNamespace(parsed=SimpleNamespace(type_code=2, name="NDOS #1")),
        ),
        555: SimpleNamespace(
            data_decode=SimpleNamespace(start_frame=900, bbox=(48, 10, 752, 554), row_offset=2),
            header=SimpleNamespace(parsed=SimpleNamespace(type_code=2, name="NDOS #2")),
        ),
    }
    outputs: list[Path] = []

    class FakeSource(FrameSource):
        video_dir = tmp_path

    def fake_analyze_sequence(source, start=None, stop=None, logger=None, **_kwargs):
        analyze_calls.append(start)
        if start not in sequences:
            raise ValueError("could not find complete sync/header/data sequence")
        return sequences[start]

    def fake_decode_analyzed_disk(source, result, output_path, **kwargs):
        assert _pipeline_options_dict(kwargs)["tracks"] == 1
        outputs.append(output_path)
        last_frame = 554 if result.header.parsed.name.endswith("#1") else 1110
        return decode_pipeline._DiskDecodeSummary(
            output_path=output_path,
            label=result.header.parsed.name,
            first_data_frame=result.data_decode.start_frame,
            last_frame=last_frame,
            correct_tracks=1,
            bad_tracks=0,
            correct_sectors=11,
            bad_sectors=0,
            total_time=0.0,
            phase_timings=decode_pipeline._DiskPhaseTimings(track_count=1),
        )

    monkeypatch.setattr(decode_pipeline, "analyze_sequence", fake_analyze_sequence)
    monkeypatch.setattr(decode_pipeline, "_decode_analyzed_disk", fake_decode_analyzed_disk)

    rc = decode_pipeline._run_decode_pipeline(FakeSource(), input_path, tracks=1, verbose=False)

    assert rc == 0
    assert analyze_calls == [None, 555, 1111]
    assert outputs == [
        tmp_path / "pang" / "001 - NDOS #1.adf",
        tmp_path / "pang" / "002 - NDOS #2.adf",
    ]


def test_split_video_for_disk_uses_ffmpeg_copy_without_audio(monkeypatch, tmp_path: Path):
    input_path = tmp_path / "capture.avi"
    input_path.write_bytes(b"stub")
    captured: dict[str, object] = {}
    ffmpeg_path = tmp_path / "tools" / "ffmpeg.exe"

    class FakeSource(FrameSource):
        @property
        def source_fps(self) -> float:
            return 50.0

        def source_frame_span(self, first_frame: int, last_frame: int) -> tuple[int, int]:
            captured["frame_span"] = (first_frame, last_frame)
            return 120, 240

    def fake_run(command, check, capture_output, text):
        captured["command"] = command
        captured["check"] = check
        captured["capture_output"] = capture_output
        captured["text"] = text
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(output_paths, "_ffmpeg_copy_executable", lambda: ffmpeg_path)
    monkeypatch.setattr(decode_pipeline.subprocess, "run", fake_run)

    output_path = output_paths._split_video_for_disk(
        FakeSource(),
        input_path,
        disk_index=3,
        disk_label="Workbench 1.3",
        first_frame=600,
        last_frame=1199,
        output_root=tmp_path / "capture (1)",
    )

    assert output_path == tmp_path / "capture (1)" / "video" / "003_Workbench_1.3.avi"
    assert captured["frame_span"] == (600, 1199)
    assert captured["command"] == [
        str(ffmpeg_path),
        "-copyts",
        "-start_at_zero",
        "-ss",
        "0.390000",
        "-i",
        str(input_path),
        "-ss",
        "1.390000",
        "-to",
        "5.790000",
        "-map",
        "0:v:0",
        "-c",
        "copy",
        "-an",
        str(output_path),
    ]
    assert captured["check"] is True
    assert captured["capture_output"] is True
    assert captured["text"] is True


def test_split_video_for_disk_applies_visual_header_lead_in(monkeypatch, tmp_path: Path):
    input_path = tmp_path / "capture.avi"
    input_path.write_bytes(b"stub")
    captured: dict[str, object] = {}
    ffmpeg_path = tmp_path / "tools" / "ffmpeg.exe"

    class FakeSource(FrameSource):
        @property
        def source_fps(self) -> float:
            return 50.0

        @property
        def duration_seconds(self) -> float:
            return 5.2

        def source_frame_span(self, first_frame: int, last_frame: int) -> tuple[int, int]:
            captured["frame_span"] = (first_frame, last_frame)
            return 120, 240

    def fake_run(command, check, capture_output, text):
        captured["command"] = command
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(output_paths, "_ffmpeg_copy_executable", lambda: ffmpeg_path)
    monkeypatch.setattr(decode_pipeline.subprocess, "run", fake_run)

    output_paths._split_video_for_disk(
        FakeSource(),
        input_path,
        disk_index=1,
        disk_label="NDOS",
        first_frame=600,
        last_frame=1199,
        lead_in_seconds=4.0,
    )

    assert captured["command"][0:11] == [
        str(ffmpeg_path),
        "-copyts",
        "-start_at_zero",
        "-ss",
        "0.000000",
        "-i",
        str(input_path),
        "-ss",
        "0.000000",
        "-to",
        "5.190000",
    ]


def test_video_frame_range_command_pads_already_resolved_index_window(tmp_path: Path):
    source = SimpleNamespace(
        source_fps=25.0,
        duration_seconds=100.0,
        source_frame_span=lambda first, last: (first, last + 1),
    )
    command = output_paths.video_frame_range_command(
        source,
        tmp_path / "capture.avi",
        tmp_path / "backup.avi",
        first_frame=200,
        last_frame=399,
    )

    assert command[command.index("-i") + 2 : command.index("-map")] == ["-ss", "6.980000", "-to", "16.980000"]


def test_ffmpeg_copy_executable_prefers_vbs_env_override(monkeypatch, tmp_path: Path):
    configured_ffmpeg = tmp_path / "bin" / "ffmpeg-custom.exe"

    monkeypatch.setenv("VBS_FFMPEG", str(configured_ffmpeg))

    assert output_paths._ffmpeg_copy_executable() == configured_ffmpeg


def test_split_visual_header_lead_in_seconds_uses_four_seconds_for_real_header():
    result = SimpleNamespace(header=SimpleNamespace(variant="raw"))

    assert decode_pipeline._split_visual_header_lead_in_seconds(result) == 4.0


def test_split_visual_header_lead_in_seconds_skips_data_only_header():
    result = SimpleNamespace(header=SimpleNamespace(variant="data-only"))

    assert decode_pipeline._split_visual_header_lead_in_seconds(result) == 0.0


def test_run_decode_pipeline_splits_video_after_disk_decode(monkeypatch, tmp_path: Path):
    input_path = tmp_path / "64plus4-01-03.avi"
    input_path.write_bytes(b"stub")
    split_calls: list[tuple[int, str, int, int, float]] = []

    sequence = SimpleNamespace(
        sync_frames=(580, 581),
        data_decode=SimpleNamespace(start_frame=596, bbox=(16, 15, 720, 559), row_offset=0),
        header=SimpleNamespace(parsed=SimpleNamespace(type_code=2, name="64+4 PD Disk #1"), sync_frame=581),
    )

    class FakeSource(FrameSource):
        video_dir = tmp_path

    def fake_analyze_sequence(source, start=None, stop=None, logger=None, **_kwargs):
        if start is None:
            return sequence
        raise ValueError("could not find complete sync/header/data sequence")

    def fake_decode_analyzed_disk(source, result, output_path, **kwargs):
        return decode_pipeline._DiskDecodeSummary(
            output_path=output_path,
            label=result.header.parsed.name,
            first_data_frame=result.data_decode.start_frame,
            last_frame=3475,
            correct_tracks=160,
            bad_tracks=0,
            correct_sectors=1760,
            bad_sectors=0,
            total_time=0.0,
            phase_timings=decode_pipeline._DiskPhaseTimings(track_count=160),
        )

    def fake_split_video_for_disk(
        source, input_path, *, disk_index, disk_label, first_frame, last_frame, lead_in_seconds=0.0, output_root=None
    ):
        split_calls.append((disk_index, disk_label, first_frame, last_frame, lead_in_seconds, output_root))
        return tmp_path / "64plus4-01-03" / "001_64+4_PD_Disk_#1.avi"

    monkeypatch.setattr(decode_pipeline, "analyze_sequence", fake_analyze_sequence)
    monkeypatch.setattr(decode_pipeline, "_decode_analyzed_disk", fake_decode_analyzed_disk)
    monkeypatch.setattr(output_paths, "_split_video_for_disk", fake_split_video_for_disk)

    output_root = tmp_path / "64plus4-01-03 (2)"

    rc = decode_pipeline._run_decode_pipeline(
        FakeSource(), input_path, tracks=160, verbose=False, split=True, output_root=output_root
    )

    assert rc == 0
    assert split_calls == [(1, "64+4 PD Disk #1", 580, 3475, 4.0, output_root)]


def test_run_decode_pipeline_passes_very_verbose_to_disk_decode(monkeypatch, tmp_path: Path):
    input_path = tmp_path / "64plus4-01-03.avi"
    input_path.write_bytes(b"stub")

    sequence = SimpleNamespace(
        data_decode=SimpleNamespace(start_frame=596, bbox=(16, 15, 720, 559), row_offset=0),
        header=SimpleNamespace(parsed=SimpleNamespace(type_code=2, name="64+4 PD Disk #1")),
    )
    received: list[bool] = []

    class FakeSource(FrameSource):
        video_dir = tmp_path

    def fake_analyze_sequence(source, start=None, stop=None, logger=None, **_kwargs):
        if start is None:
            return sequence
        raise ValueError("could not find complete sync/header/data sequence")

    def fake_decode_analyzed_disk(source, result, output_path, **kwargs):
        received.append(_pipeline_options_dict(kwargs)["very_verbose"])
        return decode_pipeline._DiskDecodeSummary(
            output_path=output_path,
            label=result.header.parsed.name,
            first_data_frame=result.data_decode.start_frame,
            last_frame=6999,
            correct_tracks=160,
            bad_tracks=0,
            correct_sectors=1760,
            bad_sectors=0,
            total_time=0.0,
            phase_timings=decode_pipeline._DiskPhaseTimings(),
        )

    monkeypatch.setattr(decode_pipeline, "analyze_sequence", fake_analyze_sequence)
    monkeypatch.setattr(decode_pipeline, "_decode_analyzed_disk", fake_decode_analyzed_disk)

    rc = decode_pipeline._run_decode_pipeline(FakeSource(), input_path, tracks=160, verbose=True, very_verbose=True)

    assert rc == 0
    assert received == [True]


def test_run_decode_pipeline_passes_log_errors_to_disk_decode(monkeypatch, tmp_path: Path):
    input_path = tmp_path / "64plus4-01-03.avi"
    input_path.write_bytes(b"stub")

    sequence = SimpleNamespace(
        data_decode=SimpleNamespace(start_frame=596, bbox=(16, 15, 720, 559), row_offset=0),
        header=SimpleNamespace(parsed=SimpleNamespace(type_code=2, name="64+4 PD Disk #1")),
    )
    received: list[bool] = []

    class FakeSource(FrameSource):
        video_dir = tmp_path

    def fake_analyze_sequence(source, start=None, stop=None, logger=None, **_kwargs):
        if start is None:
            return sequence
        raise ValueError("could not find complete sync/header/data sequence")

    def fake_decode_analyzed_disk(source, result, output_path, **kwargs):
        received.append(_pipeline_options_dict(kwargs)["log_errors"])
        return decode_pipeline._DiskDecodeSummary(
            output_path=output_path,
            label=result.header.parsed.name,
            first_data_frame=result.data_decode.start_frame,
            last_frame=6999,
            correct_tracks=160,
            bad_tracks=0,
            correct_sectors=1760,
            bad_sectors=0,
            total_time=0.0,
            phase_timings=decode_pipeline._DiskPhaseTimings(),
        )

    monkeypatch.setattr(decode_pipeline, "analyze_sequence", fake_analyze_sequence)
    monkeypatch.setattr(decode_pipeline, "_decode_analyzed_disk", fake_decode_analyzed_disk)

    rc = decode_pipeline._run_decode_pipeline(FakeSource(), input_path, tracks=160, verbose=False, log_errors=True)

    assert rc == 0
    assert received == [True]


def test_run_decode_pipeline_routes_file_backup_to_directory_restore(monkeypatch, tmp_path: Path):
    input_path = tmp_path / "classes.avi"
    input_path.write_bytes(b"stub")

    starts: list[int | None] = []
    outputs: list[Path] = []

    sequence = SimpleNamespace(
        first_data_frame=314,
        analysis_bbox=(48, 9, 752, 553),
        header=SimpleNamespace(
            bbox=(48, 9, 752, 553),
            row_offset=2,
            parsed=SimpleNamespace(type_code=1, type_name="FileSystem Standard", name="ZeeWolf-Classes"),
        ),
    )

    class FakeSource(FrameSource):
        video_dir = tmp_path

    def fake_analyze_sequence(source, start=None, stop=None, logger=None, **_kwargs):
        starts.append(start)
        if start is None:
            return sequence
        raise ValueError("could not find complete sync/header/data sequence")

    def fake_restore_standard_filesystem_backup(source, result, output_path, **kwargs):
        outputs.append(output_path)
        return SimpleNamespace(last_frame=1446, resume_frame=None, total_time=0.0, write_output_time=0.0)

    monkeypatch.setattr(decode_pipeline, "analyze_sequence", fake_analyze_sequence)
    monkeypatch.setattr(
        file_restore_module, "restore_standard_filesystem_backup", fake_restore_standard_filesystem_backup
    )

    rc = decode_pipeline._run_decode_pipeline(FakeSource(), input_path, verbose=False)

    assert rc == 0
    assert starts == [None]
    assert outputs == [tmp_path / "classes" / "001 - ZeeWolf-Classes"]


def test_run_decode_pipeline_continues_after_interrupted_disk_decode(monkeypatch, tmp_path: Path):
    input_path = tmp_path / "capture.avi"
    input_path.write_bytes(b"stub")
    starts: list[int | None] = []
    sequences = {
        None: SimpleNamespace(
            first_data_frame=314,
            data_decode=SimpleNamespace(
                start_frame=314, row_offset=2, to_analysis_bbox=lambda: (48, 9, 752, 553), anchor_xs=(48, 224, 400, 576)
            ),
            header=SimpleNamespace(
                parsed=SimpleNamespace(type_code=2, type_name="AmigaDOS Floppy", name="InterruptedDisk")
            ),
            top_white_marker_shift=0,
        ),
        506: SimpleNamespace(
            first_data_frame=900,
            data_decode=SimpleNamespace(
                start_frame=900, row_offset=2, to_analysis_bbox=lambda: (48, 9, 752, 553), anchor_xs=(48, 224, 400, 576)
            ),
            header=SimpleNamespace(parsed=SimpleNamespace(type_code=2, type_name="AmigaDOS Floppy", name="NextDisk")),
            top_white_marker_shift=0,
        ),
    }

    class FakeSource(FrameSource):
        video_dir = tmp_path

    def fake_analyze_sequence(source, start=None, stop=None, logger=None, **_kwargs):
        starts.append(start)
        sequence = sequences.get(start)
        if sequence is not None:
            return sequence
        raise ValueError("could not find complete sync/header/data sequence")

    def fake_decode_analyzed_disk(source, result, output_path, **_kwargs):
        last_frame = 505 if result.header.parsed.name == "InterruptedDisk" else 1080
        interrupted = result.header.parsed.name == "InterruptedDisk"
        return decode_pipeline._DiskDecodeSummary(
            output_path=output_path,
            label=result.header.parsed.name,
            first_data_frame=result.first_data_frame,
            last_frame=last_frame,
            correct_tracks=1,
            bad_tracks=0,
            correct_sectors=11,
            bad_sectors=0,
            total_time=0.0,
            phase_timings=decode_pipeline._DiskPhaseTimings(track_count=1),
            interrupted=interrupted,
            interrupted_frame=505 if interrupted else None,
        )

    monkeypatch.setattr(decode_pipeline, "analyze_sequence", fake_analyze_sequence)
    monkeypatch.setattr(decode_pipeline, "_decode_analyzed_disk", fake_decode_analyzed_disk)

    rc = decode_pipeline._run_decode_pipeline(FakeSource(), input_path, verbose=False)

    assert rc == 0
    assert starts[:2] == [None, 506]


def test_run_decode_pipeline_stops_after_interrupted_disk_decode_when_restore_count_reached(
    monkeypatch, tmp_path: Path
):
    input_path = tmp_path / "capture.avi"
    input_path.write_bytes(b"stub")
    starts: list[int | None] = []
    sequences = {
        None: SimpleNamespace(
            first_data_frame=314,
            data_decode=SimpleNamespace(
                start_frame=314, row_offset=2, to_analysis_bbox=lambda: (48, 9, 752, 553), anchor_xs=(48, 224, 400, 576)
            ),
            header=SimpleNamespace(
                parsed=SimpleNamespace(type_code=2, type_name="AmigaDOS Floppy", name="InterruptedDisk")
            ),
            top_white_marker_shift=0,
        ),
        506: SimpleNamespace(
            first_data_frame=900,
            data_decode=SimpleNamespace(
                start_frame=900, row_offset=2, to_analysis_bbox=lambda: (48, 9, 752, 553), anchor_xs=(48, 224, 400, 576)
            ),
            header=SimpleNamespace(parsed=SimpleNamespace(type_code=2, type_name="AmigaDOS Floppy", name="NextDisk")),
            top_white_marker_shift=0,
        ),
    }

    class FakeSource(FrameSource):
        video_dir = tmp_path

    def fake_analyze_sequence(source, start=None, stop=None, logger=None, **_kwargs):
        starts.append(start)
        sequence = sequences.get(start)
        if sequence is not None:
            return sequence
        raise ValueError("could not find complete sync/header/data sequence")

    def fake_decode_analyzed_disk(source, result, output_path, **_kwargs):
        interrupted = result.header.parsed.name == "InterruptedDisk"
        last_frame = 505 if interrupted else 1080
        return decode_pipeline._DiskDecodeSummary(
            output_path=output_path,
            label=result.header.parsed.name,
            first_data_frame=result.first_data_frame,
            last_frame=last_frame,
            correct_tracks=1,
            bad_tracks=0,
            correct_sectors=11,
            bad_sectors=0,
            total_time=0.0,
            phase_timings=decode_pipeline._DiskPhaseTimings(track_count=1),
            interrupted=interrupted,
            interrupted_frame=505 if interrupted else None,
        )

    monkeypatch.setattr(decode_pipeline, "analyze_sequence", fake_analyze_sequence)
    monkeypatch.setattr(decode_pipeline, "_decode_analyzed_disk", fake_decode_analyzed_disk)

    rc = decode_pipeline._run_decode_pipeline(FakeSource(), input_path, restore_count=1, verbose=False)

    assert rc == 0
    assert starts == [None]


def test_run_decode_pipeline_finishes_gracefully_when_analysis_cancelled(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    input_path = tmp_path / "cancelled-analysis.avi"
    input_path.write_bytes(b"stub")

    class FakeSource(FrameSource):
        video_dir = tmp_path

    def fake_analyze_sequence(source, start=None, stop=None, logger=None, **_kwargs):
        raise DecodeCancelled(
            CancelRequest(source="keyboard", key_label="Esc"), stage="frame analysis", frame_number=123
        )

    monkeypatch.setattr(decode_pipeline, "analyze_sequence", fake_analyze_sequence)

    rc = decode_pipeline._run_decode_pipeline(FakeSource(), input_path, verbose=False)

    assert rc == 0
    assert "Cancelled by user (Esc) during frame analysis at frame 123" in capsys.readouterr().out


def test_run_decode_pipeline_stops_after_user_cancelled_disk_decode(monkeypatch, tmp_path: Path):
    input_path = tmp_path / "cancelled-disk.avi"
    input_path.write_bytes(b"stub")
    starts: list[int | None] = []

    sequences = {
        None: SimpleNamespace(
            first_data_frame=314,
            data_decode=SimpleNamespace(
                start_frame=314, row_offset=2, to_analysis_bbox=lambda: (48, 9, 752, 553), anchor_xs=(48, 224, 400, 576)
            ),
            header=SimpleNamespace(
                parsed=SimpleNamespace(type_code=2, type_name="AmigaDOS Floppy", name="CancelledDisk")
            ),
            top_white_marker_shift=0,
        ),
        506: SimpleNamespace(
            first_data_frame=900,
            data_decode=SimpleNamespace(
                start_frame=900, row_offset=2, to_analysis_bbox=lambda: (48, 9, 752, 553), anchor_xs=(48, 224, 400, 576)
            ),
            header=SimpleNamespace(parsed=SimpleNamespace(type_code=2, type_name="AmigaDOS Floppy", name="NextDisk")),
            top_white_marker_shift=0,
        ),
    }

    class FakeSource(FrameSource):
        video_dir = tmp_path

    def fake_analyze_sequence(source, start=None, stop=None, logger=None, **_kwargs):
        starts.append(start)
        sequence = sequences.get(start)
        if sequence is not None:
            return sequence
        raise ValueError("could not find complete sync/header/data sequence")

    def fake_decode_analyzed_disk(source, result, output_path, **_kwargs):
        return decode_pipeline._DiskDecodeSummary(
            output_path=output_path,
            label=result.header.parsed.name,
            first_data_frame=result.first_data_frame,
            last_frame=505,
            correct_tracks=1,
            bad_tracks=0,
            correct_sectors=11,
            bad_sectors=0,
            total_time=0.0,
            phase_timings=decode_pipeline._DiskPhaseTimings(track_count=1),
            interrupted=True,
            interrupted_frame=505,
            cancelled_by_user=True,
        )

    monkeypatch.setattr(decode_pipeline, "analyze_sequence", fake_analyze_sequence)
    monkeypatch.setattr(decode_pipeline, "_decode_analyzed_disk", fake_decode_analyzed_disk)

    rc = decode_pipeline._run_decode_pipeline(FakeSource(), input_path, verbose=False)

    assert rc == 0
    assert starts == [None]


def test_run_decode_pipeline_index_marks_interrupted_disk_backups(monkeypatch, tmp_path: Path):
    input_path = tmp_path / "capture.avi"
    input_path.write_bytes(b"stub")

    sequences = {
        None: SimpleNamespace(
            first_data_frame=314,
            data_decode=SimpleNamespace(
                start_frame=314, row_offset=2, to_analysis_bbox=lambda: (48, 9, 752, 553), anchor_xs=(48, 224, 400, 576)
            ),
            header=SimpleNamespace(parsed=SimpleNamespace(type_code=2, type_name="AmigaDOS Floppy", name="Gobliiins1")),
            top_white_marker_shift=0,
        ),
        506: SimpleNamespace(
            first_data_frame=900,
            data_decode=SimpleNamespace(
                start_frame=900, row_offset=2, to_analysis_bbox=lambda: (48, 9, 752, 553), anchor_xs=(48, 224, 400, 576)
            ),
            header=SimpleNamespace(parsed=SimpleNamespace(type_code=2, type_name="AmigaDOS Floppy", name="NextDisk")),
            top_white_marker_shift=0,
        ),
    }

    class FakeSource(FrameSource):
        video_dir = tmp_path

        def video_time_seconds(self, frame_nr: int) -> float:
            return frame_nr / 25.0

        def frame_index_from_seconds(self, seconds: float) -> int:
            return int(round(seconds * 25.0))

    def fake_analyze_sequence(source, start=None, stop=None, logger=None, **_kwargs):
        sequence = sequences.get(start)
        if sequence is not None:
            return sequence
        raise ValueError("could not find complete sync/header/data sequence")

    def fake_decode_analyzed_disk(source, result, output_path, **_kwargs):
        interrupted = result.header.parsed.name == "Gobliiins1"
        return decode_pipeline._DiskDecodeSummary(
            output_path=(
                tmp_path / "capture" / "001 - Gobliiins1 [interrupted][b 308 sectors].adf"
                if interrupted
                else tmp_path / "capture" / "002 - NextDisk.adf"
            ),
            label=result.header.parsed.name,
            first_data_frame=result.first_data_frame,
            last_frame=505 if interrupted else 1200,
            correct_tracks=100 if interrupted else 160,
            bad_tracks=60 if interrupted else 0,
            correct_sectors=1452 if interrupted else 1760,
            bad_sectors=308 if interrupted else 0,
            total_time=0.0,
            phase_timings=decode_pipeline._DiskPhaseTimings(track_count=160),
            interrupted=interrupted,
            interrupted_frame=505 if interrupted else None,
        )

    monkeypatch.setattr(decode_pipeline, "analyze_sequence", fake_analyze_sequence)
    monkeypatch.setattr(decode_pipeline, "_decode_analyzed_disk", fake_decode_analyzed_disk)

    rc = decode_pipeline._run_decode_pipeline(FakeSource(), input_path, verbose=False)

    assert rc == 0
    payload = json.loads((tmp_path / "capture" / "index.json").read_text(encoding="utf-8"))
    assert payload["backups"][0]["backup_name"] == "Gobliiins1 [interrupted]"
    assert payload["backups"][0]["bad_sectors"] == 308


def test_run_decode_pipeline_continues_after_interrupted_file_backup_restore(monkeypatch, tmp_path: Path):
    input_path = tmp_path / "classes.avi"
    input_path.write_bytes(b"stub")

    starts: list[int | None] = []
    outputs: list[Path] = []
    sequences = {
        None: SimpleNamespace(
            first_data_frame=314,
            analysis_bbox=(48, 9, 752, 553),
            header=SimpleNamespace(
                bbox=(48, 9, 752, 553),
                row_offset=2,
                parsed=SimpleNamespace(type_code=1, type_name="FileSystem Standard", name="Backup 1"),
            ),
        ),
        1501: SimpleNamespace(
            first_data_frame=1600,
            analysis_bbox=(48, 9, 752, 553),
            header=SimpleNamespace(
                bbox=(48, 9, 752, 553),
                row_offset=2,
                parsed=SimpleNamespace(type_code=1, type_name="FileSystem Standard", name="Backup 2"),
            ),
        ),
    }

    class FakeSource(FrameSource):
        video_dir = tmp_path

    def fake_analyze_sequence(source, start=None, stop=None, logger=None, **_kwargs):
        starts.append(start)
        sequence = sequences.get(start)
        if sequence is not None:
            return sequence
        raise ValueError("could not find complete sync/header/data sequence")

    def fake_restore_standard_filesystem_backup(source, result, output_path, **kwargs):
        outputs.append(output_path)
        interrupted = result.header.parsed.name == "Backup 1"
        return SimpleNamespace(
            output_path=output_path,
            label=result.header.parsed.name,
            first_data_frame=result.first_data_frame,
            last_frame=1500 if interrupted else 2890,
            resume_frame=None,
            total_time=0.0,
            write_output_time=0.0,
            interrupted=interrupted,
            interrupted_frame=1500 if interrupted else None,
        )

    monkeypatch.setattr(decode_pipeline, "analyze_sequence", fake_analyze_sequence)
    monkeypatch.setattr(
        file_restore_module, "restore_standard_filesystem_backup", fake_restore_standard_filesystem_backup
    )

    rc = decode_pipeline._run_decode_pipeline(FakeSource(), input_path, verbose=False)

    assert rc == 0
    assert starts[:2] == [None, 1501]
    assert outputs == [
        tmp_path / "classes" / "001 - Backup 1",
        tmp_path / "classes" / "002 - Backup 2",
    ]


def test_run_decode_pipeline_skips_error_sync_run_after_interrupted_floppy_backup(monkeypatch, tmp_path: Path):
    input_path = tmp_path / "resume-after-error.avi"
    input_path.write_bytes(b"stub")

    starts: list[int | None] = []
    sequences = {
        None: SimpleNamespace(
            data_decode=SimpleNamespace(start_frame=314, bbox=(16, 15, 720, 559), row_offset=0),
            header=SimpleNamespace(parsed=SimpleNamespace(type_code=2, name="Backup 1")),
        ),
        509: SimpleNamespace(
            data_decode=SimpleNamespace(start_frame=900, bbox=(16, 15, 720, 559), row_offset=0),
            header=SimpleNamespace(parsed=SimpleNamespace(type_code=2, name="Backup 2")),
        ),
    }

    class FakeSource(FrameSource):
        video_dir = tmp_path

        def has_frame(self, n: int) -> bool:
            return n <= 2000

        def load_gray(self, n: int) -> int:
            return n

    def fake_analyze_sequence(source, start=None, stop=None, logger=None, **_kwargs):
        starts.append(start)
        if start not in sequences:
            raise ValueError("could not find complete sync/header/data sequence")
        return sequences[start]

    def fake_decode_analyzed_disk(source, result, output_path, **kwargs):
        interrupted = result.header.parsed.name == "Backup 1"
        return decode_pipeline._DiskDecodeSummary(
            output_path=output_path,
            label=result.header.parsed.name,
            first_data_frame=result.data_decode.start_frame,
            last_frame=505 if interrupted else 1200,
            correct_tracks=1,
            bad_tracks=0,
            correct_sectors=11,
            bad_sectors=0,
            total_time=0.0,
            phase_timings=decode_pipeline._DiskPhaseTimings(track_count=1),
            interrupted=interrupted,
            interrupted_frame=505 if interrupted else None,
        )

    monkeypatch.setattr(decode_pipeline, "analyze_sequence", fake_analyze_sequence)
    monkeypatch.setattr(decode_pipeline, "_decode_analyzed_disk", fake_decode_analyzed_disk)
    monkeypatch.setattr(
        decode_pipeline, "_sync_kind_from_gray", lambda _source, gray: "error" if gray in (506, 507, 508) else None
    )

    rc = decode_pipeline._run_decode_pipeline(FakeSource(), input_path, tracks=160, verbose=False)

    assert rc == 0
    assert starts[:2] == [None, 509]


def test_run_decode_pipeline_skips_noisy_error_sync_tail_after_interrupted_floppy_backup(monkeypatch, tmp_path: Path):
    input_path = tmp_path / "resume-after-noisy-error.avi"
    input_path.write_bytes(b"stub")

    starts: list[int | None] = []
    sequences = {
        None: SimpleNamespace(
            data_decode=SimpleNamespace(start_frame=314, bbox=(16, 15, 720, 559), row_offset=0),
            header=SimpleNamespace(parsed=SimpleNamespace(type_code=2, name="Backup 1")),
        ),
        511: SimpleNamespace(
            data_decode=SimpleNamespace(start_frame=900, bbox=(16, 15, 720, 559), row_offset=0),
            header=SimpleNamespace(parsed=SimpleNamespace(type_code=2, name="Backup 2")),
        ),
    }

    class FakeSource(FrameSource):
        video_dir = tmp_path

        def has_frame(self, n: int) -> bool:
            return n <= 2000

        def load_gray(self, n: int) -> int:
            return n

    def fake_analyze_sequence(source, start=None, stop=None, logger=None, **_kwargs):
        starts.append(start)
        if start not in sequences:
            raise ValueError("could not find complete sync/header/data sequence")
        return sequences[start]

    def fake_decode_analyzed_disk(source, result, output_path, **kwargs):
        interrupted = result.header.parsed.name == "Backup 1"
        return decode_pipeline._DiskDecodeSummary(
            output_path=output_path,
            label=result.header.parsed.name,
            first_data_frame=result.data_decode.start_frame,
            last_frame=505 if interrupted else 1200,
            correct_tracks=1,
            bad_tracks=0,
            correct_sectors=11,
            bad_sectors=0,
            total_time=0.0,
            phase_timings=decode_pipeline._DiskPhaseTimings(track_count=1),
            interrupted=interrupted,
            interrupted_frame=505 if interrupted else None,
        )

    monkeypatch.setattr(decode_pipeline, "analyze_sequence", fake_analyze_sequence)
    monkeypatch.setattr(decode_pipeline, "_decode_analyzed_disk", fake_decode_analyzed_disk)
    monkeypatch.setattr(
        decode_pipeline,
        "_sync_kind_from_gray",
        lambda _source, gray: "error" if gray in (506, 508, 510) else None,
    )

    rc = decode_pipeline._run_decode_pipeline(FakeSource(), input_path, tracks=160, verbose=False)

    assert rc == 0
    assert starts[:2] == [None, 511]


def test_run_decode_pipeline_stops_after_interrupted_floppy_backup_at_eof(monkeypatch, tmp_path: Path):
    input_path = tmp_path / "resume-after-terminal-error.avi"
    input_path.write_bytes(b"stub")

    starts: list[int | None] = []
    sequences = {
        None: SimpleNamespace(
            data_decode=SimpleNamespace(start_frame=314, bbox=(16, 15, 720, 559), row_offset=0),
            header=SimpleNamespace(parsed=SimpleNamespace(type_code=2, name="Backup 1")),
        ),
    }

    class FakeSource(FrameSource):
        video_dir = tmp_path

        def has_frame(self, n: int) -> bool:
            return n <= 508

        def load_gray(self, n: int) -> int:
            return n

    def fake_analyze_sequence(source, start=None, stop=None, logger=None, **_kwargs):
        starts.append(start)
        if start not in sequences:
            raise ValueError("could not find complete sync/header/data sequence")
        return sequences[start]

    def fake_decode_analyzed_disk(source, result, output_path, **kwargs):
        return decode_pipeline._DiskDecodeSummary(
            output_path=output_path,
            label=result.header.parsed.name,
            first_data_frame=result.data_decode.start_frame,
            last_frame=505,
            correct_tracks=1,
            bad_tracks=0,
            correct_sectors=11,
            bad_sectors=0,
            total_time=0.0,
            phase_timings=decode_pipeline._DiskPhaseTimings(track_count=1),
            interrupted=True,
            interrupted_frame=505,
        )

    monkeypatch.setattr(decode_pipeline, "analyze_sequence", fake_analyze_sequence)
    monkeypatch.setattr(decode_pipeline, "_decode_analyzed_disk", fake_decode_analyzed_disk)
    monkeypatch.setattr(
        decode_pipeline, "_sync_kind_from_gray", lambda _source, gray: "error" if gray in (506, 507, 508) else None
    )

    rc = decode_pipeline._run_decode_pipeline(FakeSource(), input_path, tracks=160, verbose=False)

    assert rc == 0
    assert starts == [None]


@pytest.mark.parametrize("dry_run", (False, True))
def test_run_decode_pipeline_continues_after_header_only_interrupted_backup(
    monkeypatch, tmp_path: Path, capsys: pytest.CaptureFixture[str], dry_run: bool
):
    input_path = tmp_path / "header-only-interrupted.avi"
    input_path.write_bytes(b"stub")

    starts: list[int | None] = []
    outputs: list[Path] = []
    sequences = {
        None: SimpleNamespace(
            interrupted=True,
            interrupted_frame=505,
            data_decode=None,
            header=SimpleNamespace(parsed=SimpleNamespace(type_code=2, name="D2")),
        ),
        509: SimpleNamespace(
            interrupted=False,
            interrupted_frame=None,
            data_decode=SimpleNamespace(start_frame=900, bbox=(16, 15, 720, 559), row_offset=0),
            header=SimpleNamespace(parsed=SimpleNamespace(type_code=2, name="Backup 2")),
        ),
    }

    class FakeSource(FrameSource):
        video_dir = tmp_path

        def has_frame(self, n: int) -> bool:
            return n <= 2000

        def load_gray(self, n: int) -> int:
            return n

    def fake_analyze_sequence(source, start=None, stop=None, logger=None, **_kwargs):
        starts.append(start)
        if start not in sequences:
            raise ValueError("could not find complete sync/header/data sequence")
        return sequences[start]

    def fake_decode_analyzed_disk(source, result, output_path, **kwargs):
        outputs.append(output_path)
        return decode_pipeline._DiskDecodeSummary(
            output_path=output_path,
            label=result.header.parsed.name,
            first_data_frame=result.data_decode.start_frame,
            last_frame=1200,
            correct_tracks=1,
            bad_tracks=0,
            correct_sectors=11,
            bad_sectors=0,
            total_time=0.0,
            phase_timings=decode_pipeline._DiskPhaseTimings(track_count=1),
        )

    monkeypatch.setattr(decode_pipeline, "analyze_sequence", fake_analyze_sequence)
    monkeypatch.setattr(decode_pipeline, "_decode_analyzed_disk", fake_decode_analyzed_disk)
    monkeypatch.setattr(
        decode_pipeline, "_sync_kind_from_gray", lambda _source, gray: "error" if gray in (506, 507, 508) else None
    )

    rc = decode_pipeline._run_decode_pipeline(FakeSource(), input_path, tracks=160, verbose=False, dry_run=dry_run)

    assert rc == 0
    assert starts[:2] == [None, 509]
    assert outputs[0].name == "002 - Backup 2.adf"
    notices = [path for path in tmp_path.rglob("*.txt") if path.name == "001 - D2 [interrupted].txt"]
    assert len(notices) == (0 if dry_run else 1)
    if not dry_run:
        assert notices[0].read_text(encoding="utf-8") == (
            "Backup D2 has been interrupted before any data was stored on tape"
        )
    assert "Skipping interrupted backup D2: no data frames detected before ERRORSYNC" in capsys.readouterr().out


@pytest.mark.parametrize("partial_summary", (False, True))
def test_run_decode_pipeline_continues_after_skipped_interrupted_file_backup_restore(
    monkeypatch, tmp_path: Path, partial_summary: bool
):
    input_path = tmp_path / "classes.avi"
    input_path.write_bytes(b"stub")

    starts: list[int | None] = []
    outputs: list[Path] = []
    sequences = {
        None: SimpleNamespace(
            first_data_frame=314,
            analysis_bbox=(48, 9, 752, 553),
            header=SimpleNamespace(
                bbox=(48, 9, 752, 553),
                row_offset=2,
                parsed=SimpleNamespace(type_code=5, type_name="FileSystem FAST", name="Backup 1"),
            ),
        ),
        1501: SimpleNamespace(
            first_data_frame=1600,
            analysis_bbox=(48, 9, 752, 553),
            header=SimpleNamespace(
                bbox=(48, 9, 752, 553),
                row_offset=2,
                parsed=SimpleNamespace(type_code=5, type_name="FileSystem FAST", name="Backup 2"),
            ),
        ),
    }

    class FakeSource(FrameSource):
        video_dir = tmp_path

    def fake_analyze_sequence(source, start=None, stop=None, logger=None, **_kwargs):
        starts.append(start)
        sequence = sequences.get(start)
        if sequence is not None:
            return sequence
        raise ValueError("could not find complete sync/header/data sequence")

    def fake_restore_fast_filesystem_backup(source, result, output_path, **kwargs):
        interrupted = result.header.parsed.name == "Backup 1"
        if interrupted and not partial_summary:
            raise decode_pipeline.FileBackupResumeSignal(
                label=result.header.parsed.name,
                resume_frame=1501,
                last_frame=1500,
                reason="could not recover FAST RS blocks: missing 471",
            )
        outputs.append(output_path)
        return SimpleNamespace(
            output_path=output_path,
            label=result.header.parsed.name,
            first_data_frame=result.first_data_frame,
            last_frame=1501 if interrupted else 2890,
            resume_frame=1501 if interrupted else None,
            total_time=0.0,
            write_output_time=0.0,
            interrupted=interrupted,
            interrupted_frame=1501 if interrupted else None,
        )

    monkeypatch.setattr(decode_pipeline, "analyze_sequence", fake_analyze_sequence)
    monkeypatch.setattr(file_restore_module, "restore_fast_filesystem_backup", fake_restore_fast_filesystem_backup)

    rc = decode_pipeline._run_decode_pipeline(FakeSource(), input_path, verbose=False)

    assert rc == 0
    assert starts[:2] == [None, 1501]
    expected_names = ["001 - Backup 1", "002 - Backup 2"] if partial_summary else ["002 - Backup 2"]
    assert outputs == [tmp_path / "classes" / name for name in expected_names]
    if not partial_summary:
        failed_dir = tmp_path / "classes" / "001 - Backup 1 [interrupted]"
        assert "missing 471" in (failed_dir / "decode-error.txt").read_text(encoding="utf-8")
        index = json.loads((tmp_path / "classes" / "index.json").read_text(encoding="utf-8"))
        assert index["backups"][0]["decoded"] is False
        assert index["backups"][0]["error"] == "could not recover FAST RS blocks: missing 471"
        assert index["backups"][0]["status"] == "❌ File backup not decoded"
        assert index["backups"][0]["restore_time_seconds"] >= 0
        assert index["summary"]["Interrupted"] == 1
        assert index["summary"]["With errors"] == 1
        html = (tmp_path / "classes" / "index.html").read_text(encoding="utf-8")
        assert "File backup not decoded" in html
        assert "could not recover FAST RS blocks: missing 471" in html


def test_file_backup_index_retains_distinct_repair_metrics():
    summary = SimpleNamespace(
        directory_count=0,
        recovered_directory_count=0,
        file_count=6,
        recovered_file_count=6,
        error_count=5710,
        uncorrected_errors=0,
        damaged_files=(),
        interrupted=False,
    )
    counts = decode_pipeline._file_backup_index_counts(summary, backup_type_code=6)
    assert counts is not None
    assert counts["rs_corrections"] == 5710
    assert counts["uncorrected_errors"] == 0
    summary.interrupted = True
    assert decode_pipeline._file_backup_index_counts(summary, backup_type_code=6)["uncorrected_errors"] is None


@pytest.mark.parametrize("repair", (False, True))
@pytest.mark.parametrize("methods", (("bit-vote", "line-mix"), ("sync", "number"), ("sync", "number", "bit-vote")))
def test_run_decode_pipeline_passes_log_errors_to_file_backup_restore(monkeypatch, tmp_path: Path, repair, methods):
    input_path = tmp_path / "classes.avi"
    input_path.write_bytes(b"stub")
    captured: dict[str, object] = {}

    sequence = SimpleNamespace(
        first_data_frame=314,
        analysis_bbox=(48, 9, 752, 553),
        header=SimpleNamespace(
            bbox=(48, 9, 752, 553),
            row_offset=2,
            parsed=SimpleNamespace(type_code=1, type_name="FileSystem Standard", name="ZeeWolf-Classes"),
        ),
    )

    class FakeSource(FrameSource):
        video_dir = tmp_path

    def fake_analyze_sequence(source, start=None, stop=None, logger=None, **_kwargs):
        if start is None:
            return sequence
        raise ValueError("could not find complete sync/header/data sequence")

    def fake_restore_standard_filesystem_backup(source, result, output_path, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(last_frame=1446, resume_frame=None, total_time=0.0, write_output_time=0.0)

    monkeypatch.setattr(decode_pipeline, "analyze_sequence", fake_analyze_sequence)
    monkeypatch.setattr(
        file_restore_module, "restore_standard_filesystem_backup", fake_restore_standard_filesystem_backup
    )

    rc = decode_pipeline._run_decode_pipeline(
        FakeSource(),
        input_path,
        verbose=False,
        log_errors=True,
        repair=repair,
        repair_blocks=methods,
        row_jitter=2,
        y0_jitter=1,
        col_jitter=3,
        repair_budget=sequence_pipeline.RepairBudget(max_candidates_per_block=2, max_combinations=128),
    )

    assert rc == 0
    assert captured["log_errors"] is True
    options = captured["options"].repair_options
    assert options.methods == (frozenset(methods) if repair else frozenset(methods) & {"sync", "number"})
    assert options.max_sources == 2
    assert options.max_combinations == 128
    jitter = captured["options"].jitter_options
    assert (jitter.row_jitter, jitter.y0_jitter, jitter.col_jitter) == (2, 1, 3)


def test_run_decode_pipeline_continues_after_file_backup_restore_without_single(monkeypatch, tmp_path: Path):
    input_path = tmp_path / "classes.avi"
    input_path.write_bytes(b"stub")

    starts: list[int | None] = []
    outputs: list[Path] = []
    sequences = {
        None: SimpleNamespace(
            first_data_frame=314,
            analysis_bbox=(48, 9, 752, 553),
            header=SimpleNamespace(
                bbox=(48, 9, 752, 553),
                row_offset=2,
                parsed=SimpleNamespace(type_code=1, type_name="FileSystem Standard", name="Backup 1"),
            ),
        ),
        1600: SimpleNamespace(
            first_data_frame=1600,
            analysis_bbox=(48, 9, 752, 553),
            header=SimpleNamespace(
                bbox=(48, 9, 752, 553),
                row_offset=2,
                parsed=SimpleNamespace(type_code=1, type_name="FileSystem Standard", name="Backup 2"),
            ),
        ),
    }

    class FakeSource(FrameSource):
        video_dir = tmp_path

    def fake_analyze_sequence(source, start=None, stop=None, logger=None, **_kwargs):
        starts.append(start)
        sequence = sequences.get(start)
        if sequence is not None:
            return sequence
        raise ValueError("could not find complete sync/header/data sequence")

    def fake_restore_standard_filesystem_backup(source, result, output_path, **kwargs):
        outputs.append(output_path)
        last_frame = 1446 if result.header.parsed.name == "Backup 1" else 2890
        resume_frame = 1600 if result.header.parsed.name == "Backup 1" else None
        return SimpleNamespace(
            output_path=output_path,
            label=result.header.parsed.name,
            first_data_frame=result.first_data_frame,
            last_frame=last_frame,
            resume_frame=resume_frame,
            total_time=0.0,
            write_output_time=0.0,
        )

    monkeypatch.setattr(decode_pipeline, "analyze_sequence", fake_analyze_sequence)
    monkeypatch.setattr(
        file_restore_module, "restore_standard_filesystem_backup", fake_restore_standard_filesystem_backup
    )

    rc = decode_pipeline._run_decode_pipeline(FakeSource(), input_path, verbose=False)

    assert rc == 0
    assert starts[:2] == [None, 1600]
    assert outputs == [
        tmp_path / "classes" / "001 - Backup 1",
        tmp_path / "classes" / "002 - Backup 2",
    ]


def test_run_decode_pipeline_stops_after_file_backup_restore_when_restore_has_no_resume_frame(
    monkeypatch, tmp_path: Path
):
    input_path = tmp_path / "classes.avi"
    input_path.write_bytes(b"stub")

    starts: list[int | None] = []
    sequence = SimpleNamespace(
        first_data_frame=314,
        analysis_bbox=(48, 9, 752, 553),
        header=SimpleNamespace(
            bbox=(48, 9, 752, 553),
            row_offset=2,
            parsed=SimpleNamespace(type_code=1, type_name="FileSystem Standard", name="Backup 1"),
        ),
    )

    class FakeSource(FrameSource):
        video_dir = tmp_path

    def fake_analyze_sequence(source, start=None, stop=None, logger=None, **_kwargs):
        starts.append(start)
        if start is None:
            return sequence
        raise AssertionError("pipeline should not rescan after FileSystem restore when resume_frame is None")

    def fake_restore_standard_filesystem_backup(source, result, output_path, **kwargs):
        return SimpleNamespace(
            output_path=output_path,
            label=result.header.parsed.name,
            first_data_frame=result.first_data_frame,
            last_frame=1446,
            resume_frame=None,
            total_time=0.0,
            write_output_time=0.0,
        )

    monkeypatch.setattr(decode_pipeline, "analyze_sequence", fake_analyze_sequence)
    monkeypatch.setattr(
        file_restore_module, "restore_standard_filesystem_backup", fake_restore_standard_filesystem_backup
    )

    rc = decode_pipeline._run_decode_pipeline(FakeSource(), input_path, verbose=False)

    assert rc == 0
    assert starts == [None]


def test_run_decode_pipeline_splits_video_after_file_backup_restore(monkeypatch, tmp_path: Path):
    input_path = tmp_path / "classes.avi"
    input_path.write_bytes(b"stub")

    sequence = SimpleNamespace(
        sync_frames=(300, 301),
        first_data_frame=314,
        analysis_bbox=(48, 9, 752, 553),
        header=SimpleNamespace(
            sync_frame=301,
            bbox=(48, 9, 752, 553),
            row_offset=2,
            variant="raw",
            parsed=SimpleNamespace(type_code=1, type_name="FileSystem Standard", name="ZeeWolf-Classes"),
        ),
    )
    split_calls: list[dict[str, object]] = []

    class FakeSource(FrameSource):
        video_dir = tmp_path

    def fake_analyze_sequence(source, start=None, stop=None, logger=None, **_kwargs):
        if start is None:
            return sequence
        raise ValueError("could not find complete sync/header/data sequence")

    def fake_restore_standard_filesystem_backup(source, result, output_path, **kwargs):
        return SimpleNamespace(
            output_path=output_path,
            label=result.header.parsed.name,
            first_data_frame=result.first_data_frame,
            last_frame=1446,
            resume_frame=None,
            total_time=0.0,
            write_output_time=0.0,
        )

    def fake_split_video_for_disk(source, input_path_arg, **kwargs):
        split_calls.append({"input_path": input_path_arg, **kwargs})
        return tmp_path / "classes" / "001_ZeeWolf-Classes.avi"

    monkeypatch.setattr(decode_pipeline, "analyze_sequence", fake_analyze_sequence)
    monkeypatch.setattr(
        file_restore_module, "restore_standard_filesystem_backup", fake_restore_standard_filesystem_backup
    )
    monkeypatch.setattr(output_paths, "_split_video_for_disk", fake_split_video_for_disk)

    rc = decode_pipeline._run_decode_pipeline(FakeSource(), input_path, verbose=False, split=True)

    assert rc == 0
    assert split_calls == [
        {
            "input_path": input_path,
            "disk_index": 1,
            "disk_label": "ZeeWolf-Classes",
            "first_frame": 300,
            "last_frame": 1446,
            "lead_in_seconds": output_paths._VISUAL_HEADER_DURATION_SECONDS,
            "output_root": None,
        }
    ]


def test_run_decode_pipeline_routes_fast_file_backup_to_directory_restore(monkeypatch, tmp_path: Path):
    input_path = tmp_path / "classes.avi"
    input_path.write_bytes(b"stub")

    starts: list[int | None] = []
    outputs: list[Path] = []

    sequence = SimpleNamespace(
        first_data_frame=300,
        analysis_bbox=(48, 9, 752, 553),
        header=SimpleNamespace(
            bbox=(48, 9, 752, 553),
            row_offset=2,
            parsed=SimpleNamespace(type_code=5, type_name="FileSystem FAST", name="ZeeWolf-Classes-68020-Fast"),
        ),
    )

    class FakeSource(FrameSource):
        video_dir = tmp_path

    def fake_analyze_sequence(source, start=None, stop=None, logger=None, **_kwargs):
        starts.append(start)
        if start is None:
            return sequence
        raise ValueError("could not find complete sync/header/data sequence")

    def fake_restore_fast_filesystem_backup(source, result, output_path, **kwargs):
        outputs.append(output_path)
        return SimpleNamespace(last_frame=1254, resume_frame=None, total_time=0.0, write_output_time=0.0)

    monkeypatch.setattr(decode_pipeline, "analyze_sequence", fake_analyze_sequence)
    monkeypatch.setattr(file_restore_module, "restore_fast_filesystem_backup", fake_restore_fast_filesystem_backup)

    rc = decode_pipeline._run_decode_pipeline(FakeSource(), input_path, verbose=False)

    assert rc == 0
    assert starts == [None]
    assert outputs == [tmp_path / "classes" / "001 - ZeeWolf-Classes-68020-Fast"]


def test_run_decode_pipeline_routes_fast_compressed_file_backup_to_directory_restore(monkeypatch, tmp_path: Path):
    input_path = tmp_path / "classes.avi"
    input_path.write_bytes(b"stub")

    starts: list[int | None] = []
    outputs: list[Path] = []

    sequence = SimpleNamespace(
        first_data_frame=285,
        analysis_bbox=(48, 9, 752, 553),
        header=SimpleNamespace(
            bbox=(48, 9, 752, 553),
            row_offset=2,
            parsed=SimpleNamespace(
                type_code=6, type_name="FileSystem FAST Compressed", name="ZeeWolf-Classes-68020 Compr"
            ),
        ),
    )

    class FakeSource(FrameSource):
        video_dir = tmp_path

    def fake_analyze_sequence(source, start=None, stop=None, logger=None, **_kwargs):
        starts.append(start)
        if start is None:
            return sequence
        raise ValueError("could not find complete sync/header/data sequence")

    def fake_restore_fast_compressed_filesystem_backup(source, result, output_path, **kwargs):
        outputs.append(output_path)
        return SimpleNamespace(last_frame=1246, resume_frame=None, total_time=0.0, write_output_time=0.0)

    monkeypatch.setattr(decode_pipeline, "analyze_sequence", fake_analyze_sequence)
    monkeypatch.setattr(
        file_restore_module, "restore_fast_compressed_filesystem_backup", fake_restore_fast_compressed_filesystem_backup
    )

    rc = decode_pipeline._run_decode_pipeline(FakeSource(), input_path, verbose=False)

    assert rc == 0
    assert starts == [None]
    assert outputs == [tmp_path / "classes" / "001 - ZeeWolf-Classes-68020 Compr"]


@pytest.mark.parametrize(
    ("type_code", "type_name", "correct_sectors", "expected"),
    (
        (0, "Unknown", 1165, ("AmigaDOS Floppy", 2)),  # data-only start, sectors decoded
        (None, None, 33, ("AmigaDOS Floppy", 2)),
        (0, "Unknown", 0, ("Unknown", 0)),  # nothing decoded: the type stays unknown
        (3, "MS-DOS Floppy", 0, ("MS-DOS Floppy", 3)),  # a decoded header type is kept
    ),
)
def test_disk_backup_index_type_uses_decoded_sectors_when_header_type_is_unknown(
    type_code, type_name, correct_sectors, expected
):
    result = SimpleNamespace(header=SimpleNamespace(parsed=SimpleNamespace(type_code=type_code, type_name=type_name)))
    summary = SimpleNamespace(correct_sectors=correct_sectors)

    assert decode_pipeline._disk_backup_index_type(result, summary) == expected
