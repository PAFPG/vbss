from __future__ import annotations

from types import SimpleNamespace

from vbsdecode import _phase2_merge as phase2_merge


def test_ambiguity_parallel_worker_count_ignores_legacy_repair_profile_environment(monkeypatch) -> None:
    monkeypatch.setenv("VBS_REPAIR_PROFILE", "1")
    monkeypatch.setattr(phase2_merge.os, "cpu_count", lambda: 4)

    assert phase2_merge._ambiguity_parallel_worker_count(2) == 2


def test_scan_ambiguity_variants_skips_work_without_identification(monkeypatch) -> None:
    variant_calls = 0
    progress_calls: list[tuple[str, int, int]] = []
    clear_calls = 0

    def fake_find_checksum_valid_track_variants(*args, **kwargs):
        nonlocal variant_calls
        variant_calls += 1
        return ()

    def fake_show_progress(label: str, completed: int, total: int) -> None:
        progress_calls.append((label, completed, total))

    def fake_clear_progress() -> None:
        nonlocal clear_calls
        clear_calls += 1

    monkeypatch.setattr(
        phase2_merge,
        "find_checksum_valid_track_variants",
        fake_find_checksum_valid_track_variants,
    )

    merged_track = SimpleNamespace(
        raw_track=b"",
        group_key=0,
        selected_blocks=(),
        candidate_blocks={0: ()},
    )

    result = phase2_merge._scan_ambiguity_variants(
        phase2_merge._MergeAmbiguityScanRequest(
            dumps=(object(),),
            merged_tracks=(merged_track,),
            identify_disk=False,
            verify_amiga_dos=False,
            dos_disk_detected=None,
            repair_budget=None,
            show_progress=fake_show_progress,
            clear_progress=fake_clear_progress,
        )
    )

    assert result.ambiguity_variants_by_track == {}
    assert result.checksum_alternatives_summary is None
    assert variant_calls == 0
    assert progress_calls == []
    assert clear_calls == 0


def test_scan_ambiguity_variants_uses_process_pool_for_multiple_tracks(monkeypatch) -> None:
    progress_calls: list[tuple[str, int, int]] = []
    clear_calls = 0
    captured: dict[str, object] = {}
    selected_block = SimpleNamespace(normalized_data=b"A", normalized_checksum_matches=True)
    alternative_block = SimpleNamespace(normalized_data=b"B", normalized_checksum_matches=True)

    def fake_show_progress(label: str, completed: int, total: int) -> None:
        progress_calls.append((label, completed, total))

    def fake_clear_progress() -> None:
        nonlocal clear_calls
        clear_calls += 1

    def fake_run_ambiguity_process_pool(worker_fn, job_specs, *, worker_count, on_job_done=None):
        captured["worker_fn"] = worker_fn
        captured["job_specs"] = job_specs
        captured["worker_count"] = worker_count
        if on_job_done is not None:
            on_job_done(1, len(job_specs))
            on_job_done(2, len(job_specs))
        return (
            phase2_merge._AmbiguityTrackScanResult(
                group_key=0,
                visible_variants=(SimpleNamespace(raw_track=b"variant-a"),),
            ),
            phase2_merge._AmbiguityTrackScanResult(
                group_key=1,
                visible_variants=(SimpleNamespace(raw_track=b"variant-b"),),
            ),
        )

    monkeypatch.setattr(phase2_merge, "_ambiguity_parallel_worker_count", lambda total_items: 2)
    monkeypatch.setattr(phase2_merge, "_run_ambiguity_process_pool", fake_run_ambiguity_process_pool)

    merged_tracks = (
        SimpleNamespace(
            raw_track=b"track-a",
            group_key=0,
            selected_blocks={0: selected_block},
            candidate_blocks={0: (selected_block, alternative_block)},
        ),
        SimpleNamespace(
            raw_track=b"track-b",
            group_key=1,
            selected_blocks={0: selected_block},
            candidate_blocks={0: (selected_block, alternative_block)},
        ),
    )

    result = phase2_merge._scan_ambiguity_variants(
        phase2_merge._MergeAmbiguityScanRequest(
            dumps=(object(),),
            merged_tracks=merged_tracks,
            identify_disk=True,
            verify_amiga_dos=False,
            dos_disk_detected=None,
            repair_budget=None,
            show_progress=fake_show_progress,
            clear_progress=fake_clear_progress,
        )
    )

    assert captured["worker_fn"] is phase2_merge._scan_track_ambiguity_variants_worker
    assert captured["worker_count"] == 2
    assert len(captured["job_specs"]) == 2
    assert set(result.ambiguity_variants_by_track) == {0, 1}
    # Checksum-valid payload conflicts also enable the weaker-variant scan.
    assert all(job_spec[-1] is True for job_spec in captured["job_specs"])
    assert result.checksum_alternatives_summary is None
    assert progress_calls == [
        ("Scanning checksum-valid alternatives", 0, 2),
        ("Scanning checksum-valid alternatives", 1, 2),
        ("Scanning checksum-valid alternatives", 2, 2),
    ]
    assert clear_calls == 1
