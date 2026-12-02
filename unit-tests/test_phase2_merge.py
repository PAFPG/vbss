from __future__ import annotations

from types import SimpleNamespace

import pytest

from vbsdecode import _phase2_merge as phase2_merge
from vbsdecode import _phase2_resources as phase2_resources
from vbsdecode import _vbs_merge as vbs_merge
from vbsdecode.floppy_restore import bad_sector_marker_bytes


@pytest.mark.parametrize(
    ("available_mib", "cpu_count", "total_items", "expected"),
    ((2457, 32, 160, 3), (512, 32, 160, 1), (0, 32, 160, 1), (8192, 32, 160, 12), (8192, 2, 160, 2), (8192, 32, 2, 2)),
)
def test_phase2_workers_respect_memory_cpu_and_job_limits(
    monkeypatch, capsys, available_mib, cpu_count, total_items, expected
) -> None:
    monkeypatch.setattr(phase2_resources, "_available_memory_bytes", lambda: available_mib * 1024 * 1024)
    monkeypatch.setattr(phase2_merge.os, "cpu_count", lambda: cpu_count)

    assert vbs_merge._phase2_parallel_worker_count(total_items, show_progress=True) == expected
    assert phase2_merge._ambiguity_parallel_worker_count(total_items) == expected
    output = capsys.readouterr().out
    assert f"Phase 2 workers (track assembly/repair): {expected}" in output
    assert f"Phase 2 workers (checksum alternatives): {expected}" in output


def test_phase2_serial_mode_does_not_query_memory(monkeypatch) -> None:
    def fail_query():
        raise AssertionError("Memory query must not run for disabled or empty work")

    monkeypatch.setattr(phase2_resources, "_available_memory_bytes", fail_query)
    assert vbs_merge._phase2_parallel_worker_count(160, show_progress=False) == 1
    assert phase2_merge._ambiguity_parallel_worker_count(0) == 1


def test_windows_available_memory_is_positive() -> None:
    assert phase2_resources._available_memory_bytes() > 0


def test_collect_merge_diagnostics_reconstructs_verbose_frame_reports() -> None:
    blocks = (object(), object())
    frame_report = SimpleNamespace(
        frame_number=12,
        start_index=1,
        block_count=1,
        empty_slot_indices=(0,),
        frame_top=15,
        slot_errors=(),
    )
    track = SimpleNamespace(
        source_track_index=7,
        track_nr=3,
        blocks=blocks,
        frame_reports=(frame_report,),
    )

    result = phase2_merge._collect_merge_diagnostics(
        phase2_merge._MergeDiagnosticsRequest(
            dumps=(SimpleNamespace(tracks=(track,)),),
            merged_tracks=(),
            verify_amiga_dos=False,
            verbose=True,
            very_verbose=False,
            log_errors=False,
            adf_track_count=160,
        )
    )

    assert result.blocks_by_group_key == {3: blocks}
    assert len(result.frame_reports_by_group_key[3]) == 1
    reconstructed = result.frame_reports_by_group_key[3][0]
    assert reconstructed.frame_number == 12
    assert reconstructed.start_index == 1
    assert reconstructed.blocks == (blocks[1],)
    assert reconstructed.empty_slot_indices == (0,)
    assert reconstructed.frame_top == 15


def test_collect_merge_diagnostics_collects_in_range_dos_inputs() -> None:
    good_payload = b"A" * 512
    bad_payload = b"B" * 512
    merged_tracks = (
        SimpleNamespace(
            group_key=0,
            sectors=(
                SimpleNamespace(sector_nr=0, payload=good_payload, checksum_ok=True),
                SimpleNamespace(sector_nr=1, payload=bad_payload, checksum_ok=False),
                SimpleNamespace(sector_nr=11, payload=b"ignored", checksum_ok=False),
            ),
        ),
        SimpleNamespace(group_key=160, sectors=()),
    )

    result = phase2_merge._collect_merge_diagnostics(
        phase2_merge._MergeDiagnosticsRequest(
            dumps=(),
            merged_tracks=merged_tracks,
            verify_amiga_dos=True,
            verbose=False,
            very_verbose=False,
            log_errors=False,
            adf_track_count=160,
        )
    )

    assert result.decoded_sector_payloads_by_track == {0: {0: good_payload, 1: bad_payload}}
    assert result.mfm_bad_sector_nrs_by_track == {0: {1}}
    assert result.dos_disk_detected is False


def test_assemble_merged_track_writes_payloads_and_updates_stats() -> None:
    sector_size = 4
    adf_data = bytearray(2 * 11 * sector_size)
    raw_tracks_by_track_nr: dict[int, bytes] = {}
    decoded_sector_payloads_by_track: dict[int, dict[int, bytes]] = {}
    mfm_bad_sector_nrs_by_track: dict[int, set[int]] = {}
    merged_track = SimpleNamespace(
        group_key=1,
        raw_track=b"raw-track",
        sectors=(
            SimpleNamespace(sector_nr=0, payload=b"AAAA", checksum_ok=True),
            SimpleNamespace(sector_nr=2, payload=b"BBBB", checksum_ok=False),
            SimpleNamespace(sector_nr=11, payload=b"skip", checksum_ok=False),
        ),
        present_block_count=90,
        missing_block_count=4,
        repair_report=None,
        known_repaired_sector_nrs=(2,),
    )
    finalized = phase2_merge._MergedTrackFinalizeStats()

    result = phase2_merge._assemble_merged_track(
        phase2_merge._MergedTrackAssemblyRequest(
            merged_track=merged_track,
            adf_track_count=2,
            adf_sector_size=sector_size,
            adf_data=adf_data,
            raw_tracks_by_track_nr=raw_tracks_by_track_nr,
            decoded_sector_payloads_by_track=decoded_sector_payloads_by_track,
            mfm_bad_sector_nrs_by_track=mfm_bad_sector_nrs_by_track,
            dos_bad_sector_nrs={0, 2},
        ),
        finalized,
    )

    assert result is not None
    assert result.track_nr == 1
    assert result.sector_payloads == {0: b"AAAA", 2: b"BBBB"}
    assert result.mfm_bad_sector_nrs == {2}
    assert result.combined_bad_sector_nrs == {0, 2}
    assert result.good_sectors == 9
    assert raw_tracks_by_track_nr == {1: b"raw-track"}
    assert decoded_sector_payloads_by_track == {1: {0: b"AAAA", 2: b"BBBB"}}
    assert mfm_bad_sector_nrs_by_track == {1: {2}}
    track_offset = 11 * sector_size
    assert adf_data[track_offset : track_offset + sector_size] == b"AAAA"
    assert adf_data[track_offset + 2 * sector_size : track_offset + 3 * sector_size] == b"BBBB"
    assert finalized.total_good_sectors == 9
    assert finalized.total_bad_sectors == 2
    assert finalized.total_mfm_bad_sectors == 1
    assert finalized.total_vbs_present == 90
    assert finalized.total_vbs_missing == 4
    assert finalized.total_known_repaired_sectors == 1
    assert finalized.correct_tracks == 0
    assert finalized.bad_tracks == 1
    assert finalized.all_bad_sectors == [(1, 0), (1, 2)]
    assert finalized.mfm_bad_sectors == [(1, 2)]
    assert finalized.dos_bad_sectors == [(1, 0), (1, 2)]


def test_assemble_merged_track_rejects_invalid_track_without_mutation() -> None:
    adf_data = bytearray(44)
    finalized = phase2_merge._MergedTrackFinalizeStats()
    raw_tracks_by_track_nr: dict[int, bytes] = {}

    result = phase2_merge._assemble_merged_track(
        phase2_merge._MergedTrackAssemblyRequest(
            merged_track=SimpleNamespace(group_key=160),
            adf_track_count=160,
            adf_sector_size=4,
            adf_data=adf_data,
            raw_tracks_by_track_nr=raw_tracks_by_track_nr,
            decoded_sector_payloads_by_track={},
            mfm_bad_sector_nrs_by_track={},
            dos_bad_sector_nrs=set(),
        ),
        finalized,
    )

    assert result is None
    assert raw_tracks_by_track_nr == {}
    assert adf_data == bytearray(44)
    assert finalized == phase2_merge._MergedTrackFinalizeStats()


def test_fill_missing_tracks_writes_only_missing_expected_tracks() -> None:
    sector_size = 4
    track_size = 11 * sector_size
    adf_data = bytearray(3 * track_size)

    missing_track_nrs = phase2_merge._fill_missing_tracks(
        adf_data,
        adf_track_count=3,
        expected_track_count=3,
        adf_sector_size=sector_size,
        present_track_nrs=(0, 2),
    )

    assert missing_track_nrs == (1,)
    assert adf_data[:track_size] == bytes(track_size)
    assert adf_data[track_size : 2 * track_size] == bad_sector_marker_bytes(track_size)
    assert adf_data[2 * track_size :] == bytes(track_size)


def test_finalize_merged_tracks_assembles_reports_and_fills_missing_tracks() -> None:
    sector_size = 4
    track_size = 11 * sector_size
    adf_data = bytearray(2 * track_size)
    valid_track = SimpleNamespace(
        group_key=0,
        raw_track=b"raw-track",
        sectors=(SimpleNamespace(sector_nr=0, payload=b"DATA", checksum_ok=True),),
        present_block_count=98,
        missing_block_count=0,
        repair_report=None,
        known_repaired_sector_nrs=(),
    )
    invalid_track = SimpleNamespace(group_key=2)
    progress: list[tuple[str, int, int]] = []
    invalid_tracks: list[int] = []
    assembled_tracks: list[tuple[int, set[int], set[int]]] = []
    clear_calls: list[None] = []

    finalized = phase2_merge._finalize_merged_tracks(
        phase2_merge._MergeTrackFinalizeRequest(
            merged_tracks=(valid_track, invalid_track),
            adf_track_count=2,
            expected_track_count=2,
            adf_sector_size=sector_size,
            adf_data=adf_data,
            raw_tracks_by_track_nr={},
            dos_summary=SimpleNamespace(bad_sector_nrs_by_track={0: frozenset({1})}),
            decoded_sector_payloads_by_track={},
            mfm_bad_sector_nrs_by_track={},
            brief=True,
            show_progress=lambda label, current, total: progress.append((label, current, total)),
            clear_progress=lambda: clear_calls.append(None),
            report_invalid_track=invalid_tracks.append,
            report_assembled_track=lambda track, assembly, dos_bad: assembled_tracks.append(
                (track.group_key, assembly.combined_bad_sector_nrs, dos_bad)
            ),
        )
    )

    assert assembled_tracks == [(0, {1}, {1})]
    assert invalid_tracks == [2]
    assert progress == [
        ("Finalizing merged tracks", 0, 2),
        ("Finalizing merged tracks", 1, 2),
    ]
    assert clear_calls == [None]
    assert adf_data[:sector_size] == b"DATA"
    assert adf_data[track_size:] == bad_sector_marker_bytes(track_size)
    assert finalized.correct_tracks == 0
    assert finalized.bad_tracks == 1
    assert finalized.total_good_sectors == 10
    assert finalized.total_bad_sectors == 1
