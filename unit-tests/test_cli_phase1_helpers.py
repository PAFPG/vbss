from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from vbsdecode import _backup_boundary as backup_boundary
from vbsdecode import _cli_decode_pipeline as decode_pipeline
from vbsdecode import _cli_phase1_sampling as phase1_sampling
from vbsdecode import _phase1_disk_pipeline as phase1_disk_pipeline
from vbsdecode import _phase1_disk_sampling as phase1_disk_sampling
from vbsdecode import _phase2_summary as phase2_summary
from vbsdecode import _track_decode as track_decode
from vbsdecode import constants as _constants
from vbsdecode._decode_types import _FrameDecodeBlocks, _TrackDecodeResult
from vbsdecode.block_decode import DecodedBlock, MatchResult
from vbsdecode.constants import BLOCKS_PER_TRACK, HEADERSYNC0, TRACK_REPEAT_COUNT, TRACKSYNC
from vbsdecode.vbs_dump import VbsFrameReport, VbsFrameSlotError, VbsTrackDump


@pytest.mark.parametrize("header_valid", [False, True])
def test_backup_boundary_requires_decoded_header(monkeypatch, header_valid) -> None:
    frames = {number: np.full((2, 2), number, dtype=np.uint8) for number in range(10, 15)}
    source = SimpleNamespace(
        load_gray=frames.__getitem__,
        has_frame=frames.__contains__,
        _header_search_gray="previous",
    )
    sync = SimpleNamespace(kind="track", bbox=(0, 0, 2, 2))
    monkeypatch.setattr(backup_boundary, "probe_sync_full_frame", lambda gray: object())
    monkeypatch.setattr(backup_boundary, "detect_fast_sync_from_array", lambda gray: sync if gray[0, 0] == 11 else None)
    monkeypatch.setattr(backup_boundary, "derive_analysis_bbox_from_array", lambda *args, **kwargs: sync.bbox)
    monkeypatch.setattr(backup_boundary, "detect_sync_anchor_xs_from_array", lambda *args: (0, 1, 2, 3))
    monkeypatch.setattr(backup_boundary, "header_marker_gate_from_source", lambda *args, **kwargs: args[1] == 12)
    monkeypatch.setattr(
        backup_boundary,
        "_find_header_detection_from_source",
        lambda *args: SimpleNamespace() if header_valid else None,
    )
    guarded = backup_boundary.BackupBoundarySource(source, 10)
    assert guarded.load_gray(10) is frames[10]
    if header_valid:
        with pytest.raises(backup_boundary.NewBackupDetected) as caught:
            guarded.load_gray(11)
        assert caught.value.frame_number == 11
    else:
        assert guarded.load_gray(11) is frames[11]
        assert guarded.load_gray(12) is frames[12]
    assert source._header_search_gray == "previous"


def test_backup_boundary_keeps_plain_tracksync_and_empty_frames(monkeypatch) -> None:
    frames = {number: np.zeros((2, 2), dtype=np.uint8) for number in range(10, 14)}
    source = SimpleNamespace(load_gray=frames.__getitem__, has_frame=frames.__contains__)
    sync = SimpleNamespace(kind="track", bbox=(0, 0, 2, 2))
    calls = iter((sync, None, None, None))
    monkeypatch.setattr(backup_boundary, "probe_sync_full_frame", lambda gray: object())
    monkeypatch.setattr(backup_boundary, "detect_fast_sync_from_array", lambda gray: next(calls))
    monkeypatch.setattr(backup_boundary, "derive_analysis_bbox_from_array", lambda *args, **kwargs: sync.bbox)
    monkeypatch.setattr(backup_boundary, "detect_sync_anchor_xs_from_array", lambda *args: None)
    monkeypatch.setattr(backup_boundary, "header_marker_gate_from_source", lambda *args, **kwargs: False)

    def unexpected_decode(*args):
        pytest.fail("A plain separator must not trigger header decoding")

    monkeypatch.setattr(backup_boundary, "_find_header_detection_from_source", unexpected_decode)
    guarded = backup_boundary.BackupBoundarySource(source, 10)
    assert guarded.load_gray(10) is frames[10]
    assert not hasattr(source, "_header_search_gray")


def test_sampling_new_backup_resumes_at_sync_without_appending_current_window() -> None:
    def interrupted_results(*args, **kwargs):
        raise backup_boundary.NewBackupDetected(111)

    state = SimpleNamespace(interrupted_frame=None, last_frame=108, vbs_track_dumps=["previous track"])
    request = SimpleNamespace(
        source=object(),
        track_tasks=[],
        vbs_mode="crc8",
        top_white_marker_detected=False,
        phase1_config=None,
        phase1_deps=None,
        phase1_sampling_deps=None,
        recovery_progress=None,
    )
    state.effective_vbs_mode = "crc8"
    phase1_disk_sampling._run_phase1_disk_sampling(
        request,
        state,
        deps=SimpleNamespace(iter_phase1_track_results=interrupted_results),
    )
    assert state.interrupted_frame == 110
    assert state.last_frame == 108
    assert state.vbs_track_dumps == ["previous track"]
    summary = SimpleNamespace(interrupted=True, interrupted_frame=state.interrupted_frame)
    assert decode_pipeline._next_start_for_disk_decode_summary(object(), summary) == 111


def test_phase1_track_crc_stats_ignores_non_data_slots() -> None:
    def make_block(*, block_number: int, checksum_delta: int = 0, header_sync: int = HEADERSYNC0) -> DecodedBlock:
        block_high = (block_number >> 8) & 0xFF
        block_low = block_number & 0xFF
        data = b"\x00" * 64
        checksum = (block_high + block_low + sum(data) + checksum_delta) & 0xFF
        return DecodedBlock(
            header_sync=MatchResult(header_sync, 0),
            checksum=MatchResult(checksum, 0),
            block_high=MatchResult(block_high, 0),
            block_low=MatchResult(block_low, 0),
            data=data,
        )

    decoded_count, crc_ok_count, crc_bad_count, coverage_count = phase1_disk_sampling._phase1_track_crc_stats(
        (
            make_block(block_number=0),
            make_block(block_number=1, checksum_delta=1),
            make_block(block_number=BLOCKS_PER_TRACK),
            make_block(block_number=2, header_sync=0),
        )
    )

    assert decoded_count == 2
    assert crc_ok_count == 1
    assert crc_bad_count == 1
    assert coverage_count == 1


def test_frame_error_summary_reports_tracksync_marker_slots() -> None:
    block = DecodedBlock(
        header_sync=MatchResult(TRACKSYNC, 0),
        checksum=MatchResult(0, 0),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(0, 0),
        data=b"\x00" * 64,
    )

    summary = track_decode._frame_error_summary_from_blocks(frame_number=6108, blocks=(block,))

    assert summary.has_errors()
    assert summary.tracksync_slots == 1
    assert summary.unknown_slots == 0
    assert summary.slot_errors == (VbsFrameSlotError("Tracksync", 0, None),)


def test_frame_error_summary_reports_empty_slots() -> None:
    block = DecodedBlock(
        header_sync=MatchResult(0x1FF, 8),
        checksum=MatchResult(0xFF, 8),
        block_high=MatchResult(0xFF, 8),
        block_low=MatchResult(0xFF, 8),
        data=b"\x00" * 64,
        data_distances=(88,) * 64,
    )

    summary = track_decode._frame_error_summary_from_blocks(
        frame_number=6115,
        blocks=(block,),
        empty_slot_indices=(0,),
    )

    assert summary.has_errors()
    assert summary.empty_slots == 1
    assert summary.unknown_slots == 0
    assert summary.slot_errors == (VbsFrameSlotError("Empty", 0, None),)


def test_canonicalize_vbs_slot_errors_prefers_out_of_range_over_bad_checksum() -> None:
    report = _FrameDecodeBlocks(
        frame_number=6115,
        start_index=0,
        blocks=(),
        slot_errors=(
            VbsFrameSlotError("Out of range", 15, None),
            VbsFrameSlotError("Bad checksum", 15, None),
        ),
    )

    # Out of range shadows the Bad checksum for the same slot. With no clean blocks
    # and no learned layout, the expected block cannot be reconstructed (stays None).
    canonical = decode_pipeline._canonicalize_vbs_slot_errors(report, report_index=1)

    assert canonical == (VbsFrameSlotError("Out of range", 15, None),)

    # A learned track layout lets the expected block be reconstructed.
    layout = {1: (16, 10)}
    canonical_with_layout = decode_pipeline._canonicalize_vbs_slot_errors(
        report,
        report_index=1,
        track_block_layout=layout,
    )
    assert canonical_with_layout == (VbsFrameSlotError("Out of range", 15, 25),)


def test_canonicalize_vbs_slot_errors_infers_expected_block_from_frame_layout() -> None:
    report = _FrameDecodeBlocks(
        frame_number=5815,
        start_index=0,
        blocks=(
            DecodedBlock(
                header_sync=MatchResult(HEADERSYNC0, 0),
                checksum=MatchResult(1, 0),
                block_high=MatchResult(0, 0),
                block_low=MatchResult(70, 0),
                data=b"\x70" * 64,
            ),
            DecodedBlock(
                header_sync=MatchResult(HEADERSYNC0, 0),
                checksum=MatchResult(1, 0),
                block_high=MatchResult(0, 0),
                block_low=MatchResult(71, 0),
                data=b"\x71" * 64,
            ),
            DecodedBlock(
                header_sync=MatchResult(HEADERSYNC0, 0),
                checksum=MatchResult(1, 0),
                block_high=MatchResult(0, 0),
                block_low=MatchResult(72, 0),
                data=b"\x72" * 64,
            ),
            DecodedBlock(
                header_sync=MatchResult(HEADERSYNC0, 0),
                checksum=MatchResult(1, 0),
                block_high=MatchResult(0, 0),
                block_low=MatchResult(201, 0),
                data=b"\xc9" * 64,
            ),
            DecodedBlock(
                header_sync=MatchResult(HEADERSYNC0, 0),
                checksum=MatchResult(1, 0),
                block_high=MatchResult(0, 0),
                block_low=MatchResult(74, 0),
                data=b"\x74" * 64,
            ),
            DecodedBlock(
                header_sync=MatchResult(HEADERSYNC0, 0),
                checksum=MatchResult(1, 0),
                block_high=MatchResult(0, 0),
                block_low=MatchResult(75, 0),
                data=b"\x75" * 64,
            ),
        ),
        slot_errors=(VbsFrameSlotError("Out of range", 3, None),),
    )

    # The frame's own clean blocks (70,71,72,_,74,75) let slot 3 be inferred as 73,
    # with no VBS-version branch and no learned track layout required.
    canonical = decode_pipeline._canonicalize_vbs_slot_errors(report, report_index=1)

    assert canonical == (VbsFrameSlotError("Out of range", 3, 73),)


def test_canonicalize_vbs_slot_errors_uses_learned_layout_for_sparse_frame() -> None:
    # A fully damaged frame's expected block is reconstructed from the track's
    # learned per-frame layout (from _infer_track_block_layout), with no VBS-version
    # branch. Here report_index 2 was learned as frame_base=32, slot_offset=11, so
    # slot 8 -> 32 + ((8 + 11) % 16) = 32 + 3 = 35.
    layout = {2: (32, 11)}
    sparse_report = _FrameDecodeBlocks(
        frame_number=6117,
        start_index=32,
        blocks=(
            DecodedBlock(
                header_sync=MatchResult(HEADERSYNC0, 0),
                checksum=MatchResult(1, 0),
                block_high=MatchResult(0, 0),
                block_low=MatchResult(0, 0),
                data=b"\x00" * 64,
            ),
        )
        * 16,
        slot_errors=(VbsFrameSlotError("Out of range", 8, None),),
    )

    canonical = decode_pipeline._canonicalize_vbs_slot_errors(
        sparse_report,
        report_index=2,
        track_block_layout=layout,
    )

    assert canonical == (VbsFrameSlotError("Out of range", 8, 35),)


def test_trim_trailing_non_data_frame_reports_keeps_last_data_frame() -> None:
    data_block = DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 0),
        checksum=MatchResult(5, 0),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(5, 0),
        data=b"\x00" * 64,
    )
    empty_block = DecodedBlock(
        header_sync=MatchResult(0x1FF, 8),
        checksum=MatchResult(0xFF, 8),
        block_high=MatchResult(0xFF, 8),
        block_low=MatchResult(0xFF, 8),
        data=b"\x00" * 64,
    )
    reports = (
        _FrameDecodeBlocks(frame_number=6114, start_index=0, blocks=(data_block,)),
        _FrameDecodeBlocks(
            frame_number=6115, start_index=1, blocks=(empty_block,), slot_errors=(VbsFrameSlotError("Empty", 0, None),)
        ),
        _FrameDecodeBlocks(
            frame_number=6116,
            start_index=2,
            blocks=(empty_block,),
            slot_errors=(VbsFrameSlotError("Tracksync", 0, None),),
        ),
    )

    trimmed = decode_pipeline._trim_trailing_non_data_frame_reports(reports)

    assert tuple(report.frame_number for report in trimmed) == (6114,)


def test_trim_trailing_non_data_frame_reports_keeps_unknown_tail() -> None:
    unknown_block = DecodedBlock(
        header_sync=MatchResult(0x1FF, 8),
        checksum=MatchResult(0xFF, 8),
        block_high=MatchResult(0xFF, 8),
        block_low=MatchResult(0xFF, 8),
        data=b"\x00" * 64,
    )
    reports = (
        _FrameDecodeBlocks(
            frame_number=6114,
            start_index=0,
            blocks=(unknown_block,),
            slot_errors=(VbsFrameSlotError("Unknown", 0, None),),
        ),
    )

    trimmed = decode_pipeline._trim_trailing_non_data_frame_reports(reports)

    assert trimmed == reports


def test_collect_unknown_only_frame_ranges_groups_contiguous_frames() -> None:
    reports = (
        _FrameDecodeBlocks(
            frame_number=501,
            start_index=0,
            blocks=(),
            slot_errors=tuple(
                VbsFrameSlotError("Unknown", slot_index, None) for slot_index in range(_constants.BLOCKS_PER_FRAME)
            ),
        ),
        _FrameDecodeBlocks(
            frame_number=502,
            start_index=1,
            blocks=(),
            slot_errors=tuple(
                VbsFrameSlotError("Unknown", slot_index, None) for slot_index in range(_constants.BLOCKS_PER_FRAME)
            ),
        ),
        _FrameDecodeBlocks(
            frame_number=504,
            start_index=2,
            blocks=(),
            slot_errors=(VbsFrameSlotError("Unknown", 0, None),),
        ),
        _FrameDecodeBlocks(
            frame_number=505,
            start_index=3,
            blocks=(),
            slot_errors=tuple(
                VbsFrameSlotError("Unknown", slot_index, None) for slot_index in range(_constants.BLOCKS_PER_FRAME)
            ),
        ),
    )
    dump = SimpleNamespace(
        tracks=(
            SimpleNamespace(
                group_key=0,
                track_nr=0,
                source_track_index=0,
                frame_reports=reports,
                blocks=(),
            ),
        )
    )

    ranges = phase2_summary._collect_unknown_only_frame_ranges_text(
        (dump,),
        valid_group_keys={0},
        multi_file_merge=False,
    )

    assert ranges == "501-502, 505"


def test_collect_unknown_only_frame_ranges_accepts_saved_vbss_reports() -> None:
    reports = (
        VbsFrameReport(
            frame_number=601,
            start_index=0,
            block_count=_constants.BLOCKS_PER_FRAME,
            slot_blocks=(),
            slot_errors=tuple(
                VbsFrameSlotError("Unknown", slot_index, None) for slot_index in range(_constants.BLOCKS_PER_FRAME)
            ),
        ),
        VbsFrameReport(
            frame_number=602,
            start_index=0,
            block_count=_constants.BLOCKS_PER_FRAME,
            slot_blocks=(),
            slot_errors=(VbsFrameSlotError("Unknown", 0, None),),
        ),
    )
    dump = SimpleNamespace(
        tracks=(
            SimpleNamespace(
                group_key=0,
                track_nr=0,
                source_track_index=0,
                frame_reports=reports,
                blocks=(),
            ),
        )
    )

    ranges = phase2_summary._collect_unknown_only_frame_ranges_text(
        (dump,),
        valid_group_keys={0},
        multi_file_merge=False,
    )

    assert ranges == "601"


def test_collect_unknown_only_frame_ranges_formats_interlaced_fields() -> None:
    reports = (
        VbsFrameReport(
            frame_number=13950,
            start_index=0,
            block_count=_constants.BLOCKS_PER_FRAME,
            slot_blocks=(),
            slot_errors=tuple(
                VbsFrameSlotError("Unknown", slot_index, None) for slot_index in range(_constants.BLOCKS_PER_FRAME)
            ),
        ),
    )
    dump = SimpleNamespace(
        invocation={"scan": "i"},
        tracks=(
            SimpleNamespace(
                group_key=0,
                track_nr=0,
                source_track_index=0,
                frame_reports=reports,
                blocks=(),
            ),
        ),
    )

    ranges = phase2_summary._collect_unknown_only_frame_ranges_text(
        (dump,),
        valid_group_keys={0},
        multi_file_merge=False,
    )

    assert ranges == "6975A"


def test_handle_empty_phase1_track_result_stops_after_terminal_single_sided_tail() -> None:
    track_result = _TrackDecodeResult(
        track_index=159,
        start_frame=13340,
        sectors=(),
        raw_track=b"",
        blocks=(),
        present_block_count=0,
        missing_block_count=BLOCKS_PER_TRACK,
        selected_bad_checksum=0,
        raw_bad_checksum=0,
        selected_sum_checksum=0,
        selected_crc8_checksum=0,
        repair_report=None,
        detected_track_nr=None,
        frame_reports=(
            _FrameDecodeBlocks(
                frame_number=13340,
                start_index=0,
                blocks=(),
                slot_errors=(VbsFrameSlotError("Unknown", 0, None),),
            ),
        ),
    )

    interrupted_frame, last_frame, should_stop = phase1_disk_sampling._handle_empty_phase1_track_result(
        phase1_disk_sampling._EmptyPhase1TrackRequest(
            source=SimpleNamespace(),
            track_result=track_result,
            track_stride=18,
            sync_kind_cache={},
            interrupted_frame=None,
            last_frame=13339,
            recovery_progress=None,
            seen_required_track_nrs=set(range(0, 160, 2)),
            requested_track_count=160,
            adf_track_count=160,
        ),
        find_error_sync_frame_in_window=decode_pipeline._find_error_sync_frame_in_window,
    )

    assert interrupted_frame is None
    assert last_frame == 13339
    assert should_stop is True


def test_handle_empty_phase1_track_result_keeps_sampling_after_empty_window(monkeypatch) -> None:
    monkeypatch.setattr(decode_pipeline, "_find_error_sync_frame_in_window", lambda *args, **kwargs: None)

    track_result = _TrackDecodeResult(
        track_index=0,
        start_frame=100,
        sectors=(),
        raw_track=b"",
        blocks=(),
        present_block_count=0,
        missing_block_count=BLOCKS_PER_TRACK,
        selected_bad_checksum=0,
        raw_bad_checksum=0,
        selected_sum_checksum=0,
        selected_crc8_checksum=0,
        repair_report=None,
        detected_track_nr=None,
        frame_reports=(),
    )

    interrupted_frame, last_frame, should_stop = phase1_disk_sampling._handle_empty_phase1_track_result(
        phase1_disk_sampling._EmptyPhase1TrackRequest(
            source=SimpleNamespace(),
            track_result=track_result,
            track_stride=18,
            sync_kind_cache={},
            interrupted_frame=None,
            last_frame=99,
            recovery_progress=None,
            seen_required_track_nrs=set(),
            requested_track_count=160,
            adf_track_count=160,
        ),
        find_error_sync_frame_in_window=decode_pipeline._find_error_sync_frame_in_window,
    )

    assert interrupted_frame is None
    assert last_frame == 99
    assert should_stop is False


def test_prepare_phase1_disk_decode_doubles_stride_for_interlaced_ntsc_in_pal_source() -> None:
    source = SimpleNamespace(scan_mode="i", ntsc_in_pal=True, has_frame=lambda frame_number: True)

    track_tasks, _phase1_config, _phase1_deps, _phase1_sampling_deps = phase1_disk_pipeline._prepare_phase1_disk_decode(
        source,
        first_data_frame=1000,
        scan_stop=None,
        bbox=(0, 0, 352, 272),
        row_offset=0,
        sync_kind_cache={},
        decode_options=decode_pipeline._DecodeAnalyzedDiskOptions(),
        deps=decode_pipeline._phase1_disk_prepare_deps(),
    )

    assert len(track_tasks) == 160
    assert track_tasks[1][1] - track_tasks[0][1] == _constants.FRAMES_PER_TRACK * TRACK_REPEAT_COUNT * 2
    assert track_tasks[-1][1] == 1000 + 159 * _constants.FRAMES_PER_TRACK * TRACK_REPEAT_COUNT * 2


def test_append_missing_extra_track_candidate_dumps_keeps_unique_existing_track_candidate() -> None:
    def track_dump(track_nr: int, start_frame: int) -> VbsTrackDump:
        return VbsTrackDump(
            source_track_index=track_nr,
            start_frame=start_frame,
            track_nr=track_nr,
            present_block_count=0,
            missing_block_count=0,
            selected_bad_checksum=0,
            selected_sum_checksum=0,
            selected_crc8_checksum=0,
            blocks=(),
            frame_reports=(),
        )

    track_dumps = [track_dump(10, 100)]
    extra_track_candidates = [track_dump(10, 106), track_dump(11, 112)]

    updated = phase1_disk_sampling._append_missing_extra_track_candidate_dumps(
        track_dumps,
        extra_track_candidates,
        required_track_nrs={10, 11},
    )

    assert [(track.track_nr, track.start_frame) for track in updated] == [(10, 100), (10, 106), (11, 112)]


def test_iter_phase1_track_results_uses_dynamic_next_start_from_previous_track() -> None:
    decode_calls: list[tuple[int, int]] = []
    cache_ids: list[int] = []
    gray_cache_ids: list[int] = []

    def make_result(track_index: int, track_start: int, frame_numbers: tuple[int, ...]) -> _TrackDecodeResult:
        return _TrackDecodeResult(
            track_index=track_index,
            start_frame=track_start,
            sectors=(),
            raw_track=b"",
            blocks=(),
            present_block_count=1,
            missing_block_count=BLOCKS_PER_TRACK - 1,
            selected_bad_checksum=0,
            raw_bad_checksum=0,
            selected_sum_checksum=0,
            selected_crc8_checksum=0,
            repair_report=None,
            frame_reports=tuple(
                _FrameDecodeBlocks(frame_number=frame_number, start_index=index, blocks=())
                for index, frame_number in enumerate(frame_numbers)
            ),
        )

    result_frames = {
        0: (100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116),
        1: (119, 120, 121),
    }

    def fake_decode_phase1_track(
        source,
        track_index,
        track_start,
        *,
        carry_override_top,
        carry_decoded_frame,
        frame_decode_cache,
        gray_frame_cache,
        config,
        deps,
    ):
        _ = (source, carry_override_top, carry_decoded_frame, config, deps)
        decode_calls.append((track_index, track_start))
        cache_ids.append(id(frame_decode_cache))
        gray_cache_ids.append(id(gray_frame_cache))
        return make_result(track_index, track_start, result_frames[track_index]), None, None, None

    deps = phase1_sampling._Phase1SamplingDeps(
        decode_phase1_track=fake_decode_phase1_track,
        resolve_auto_checksum_mode_for_blocks=lambda blocks, **kwargs: "sum",
        set_active_checksum_mode=lambda mode: None,
        resolve_next_track_start=lambda source, previous_result, *, fallback_start: fallback_start + 2,
    )

    results = list(
        phase1_sampling._iter_phase1_track_results(
            SimpleNamespace(),
            [(0, 100), (1, 118)],
            vbs_mode="sum",
            effective_vbs_mode="sum",
            top_white_marker_detected=False,
            phase1_config=SimpleNamespace(),
            phase1_deps=SimpleNamespace(),
            deps=deps,
        )
    )

    assert [result.start_frame for result, _mode in results] == [100, 119]
    assert decode_calls == [(0, 100), (1, 119)]
    assert len(set(cache_ids)) == 1
    assert len(set(gray_cache_ids)) == 1


def test_iter_phase1_track_results_reuses_carried_frame_start() -> None:
    decode_calls: list[tuple[int, int, object | None]] = []
    carry_marker = object()

    def make_result(track_index: int, track_start: int, frame_numbers: tuple[int, ...]) -> _TrackDecodeResult:
        return _TrackDecodeResult(
            track_index=track_index,
            start_frame=track_start,
            sectors=(),
            raw_track=b"",
            blocks=(),
            present_block_count=1,
            missing_block_count=BLOCKS_PER_TRACK - 1,
            selected_bad_checksum=0,
            raw_bad_checksum=0,
            selected_sum_checksum=0,
            selected_crc8_checksum=0,
            repair_report=None,
            frame_reports=tuple(
                _FrameDecodeBlocks(frame_number=frame_number, start_index=index, blocks=())
                for index, frame_number in enumerate(frame_numbers)
            ),
        )

    def fake_decode_phase1_track(
        source,
        track_index,
        track_start,
        *,
        carry_override_top,
        carry_decoded_frame,
        frame_decode_cache,
        gray_frame_cache,
        config,
        deps,
    ):
        _ = (source, carry_override_top, frame_decode_cache, gray_frame_cache, config, deps)
        decode_calls.append((track_index, track_start, carry_decoded_frame))
        if track_index == 0:
            return make_result(track_index, track_start, (100, 101, 102)), None, carry_marker, 105
        return make_result(track_index, track_start, (105, 106, 107)), None, None, None

    deps = phase1_sampling._Phase1SamplingDeps(
        decode_phase1_track=fake_decode_phase1_track,
        resolve_auto_checksum_mode_for_blocks=lambda blocks, **kwargs: "sum",
        set_active_checksum_mode=lambda mode: None,
        resolve_next_track_start=lambda source, previous_result, *, fallback_start: fallback_start + 100,
    )

    results = list(
        phase1_sampling._iter_phase1_track_results(
            SimpleNamespace(),
            [(0, 100), (1, 118)],
            vbs_mode="sum",
            effective_vbs_mode="sum",
            top_white_marker_detected=False,
            phase1_config=SimpleNamespace(),
            phase1_deps=SimpleNamespace(),
            deps=deps,
        )
    )

    assert [result.start_frame for result, _mode in results] == [100, 105]
    assert decode_calls == [(0, 100, None), (1, 105, carry_marker)]


def test_iter_phase1_track_results_allows_earlier_task_overlap() -> None:
    decode_calls: list[tuple[int, int]] = []
    resolve_calls: list[int] = []

    def make_result(track_index: int, track_start: int, frame_numbers: tuple[int, ...]) -> _TrackDecodeResult:
        return _TrackDecodeResult(
            track_index=track_index,
            start_frame=track_start,
            sectors=(),
            raw_track=b"",
            blocks=(),
            present_block_count=1,
            missing_block_count=BLOCKS_PER_TRACK - 1,
            selected_bad_checksum=0,
            raw_bad_checksum=0,
            selected_sum_checksum=0,
            selected_crc8_checksum=0,
            repair_report=None,
            frame_reports=tuple(
                _FrameDecodeBlocks(frame_number=frame_number, start_index=index, blocks=())
                for index, frame_number in enumerate(frame_numbers)
            ),
        )

    def fake_decode_phase1_track(
        source,
        track_index,
        track_start,
        *,
        carry_override_top,
        carry_decoded_frame,
        frame_decode_cache,
        gray_frame_cache,
        config,
        deps,
    ):
        _ = (source, carry_override_top, carry_decoded_frame, frame_decode_cache, gray_frame_cache, config, deps)
        decode_calls.append((track_index, track_start))
        if track_index == 0:
            return make_result(track_index, track_start, (100, 101, 102, 103)), None, None, None
        return make_result(track_index, track_start, (102, 103, 104, 105)), None, None, None

    deps = phase1_sampling._Phase1SamplingDeps(
        decode_phase1_track=fake_decode_phase1_track,
        resolve_auto_checksum_mode_for_blocks=lambda blocks, **kwargs: "sum",
        set_active_checksum_mode=lambda mode: None,
        resolve_next_track_start=lambda source, previous_result, *, fallback_start: (
            resolve_calls.append(fallback_start) or fallback_start + 10
        ),
    )

    results = list(
        phase1_sampling._iter_phase1_track_results(
            SimpleNamespace(),
            [(0, 100), (1, 102)],
            vbs_mode="sum",
            effective_vbs_mode="sum",
            top_white_marker_detected=False,
            phase1_config=SimpleNamespace(),
            phase1_deps=SimpleNamespace(),
            deps=deps,
        )
    )

    assert [result.start_frame for result, _mode in results] == [100, 102]
    assert decode_calls == [(0, 100), (1, 102)]
    assert resolve_calls == []


def test_resolve_next_phase1_track_start_skips_sync_run(monkeypatch) -> None:
    sync_kinds = {118: "track", 119: "backup", 120: None}

    class FakeSource:
        def has_frame(self, frame_number: int) -> bool:
            return frame_number <= 120

        def load_gray(self, frame_number: int) -> int:
            return frame_number

    monkeypatch.setattr(decode_pipeline, "_sync_kind_from_gray", lambda source, gray: sync_kinds.get(gray))

    start = decode_pipeline._resolve_next_phase1_track_start(
        FakeSource(),
        _TrackDecodeResult(
            track_index=0,
            start_frame=100,
            sectors=(),
            raw_track=b"",
            blocks=(),
            present_block_count=1,
            missing_block_count=BLOCKS_PER_TRACK - 1,
            selected_bad_checksum=0,
            raw_bad_checksum=0,
            selected_sum_checksum=0,
            selected_crc8_checksum=0,
            repair_report=None,
        ),
        fallback_start=118,
        sync_kind_cache={},
    )

    assert start == 120


def test_repair_track_frame_blocks_repairs_sync_only_unknown_block() -> None:
    data = bytes([7]) * 64
    checksum = (0 + 7 + sum(data)) & 0xFF
    block = DecodedBlock(
        header_sync=MatchResult(0x07, 0),
        checksum=MatchResult(checksum, 0),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(7, 0),
        data=data,
        data_distances=(4,) * 64,
    )
    report = _FrameDecodeBlocks(frame_number=7000, start_index=0, blocks=(block,))

    repaired_blocks, repaired_reports, repaired_summaries = decode_pipeline._repair_track_frame_blocks(
        (block,),
        (report,),
    )

    repaired = repaired_blocks[0]
    assert repaired.normalized_header_sync == HEADERSYNC0
    assert repaired.normalized_block_number == 7
    assert repaired.normalized_checksum_matches is True
    assert repaired.repair_actions == ("sync",)
    assert repaired_reports[0].blocks[0] == repaired
    assert repaired_summaries == ()


def test_repair_track_frame_blocks_rebuilds_missing_header_from_slot_layout() -> None:
    def make_valid(block_number: int) -> DecodedBlock:
        data = bytes([block_number & 0xFF]) * 64
        checksum = (0 + block_number + sum(data)) & 0xFF
        return DecodedBlock(
            header_sync=MatchResult(HEADERSYNC0, 0),
            checksum=MatchResult(checksum, 0),
            block_high=MatchResult(0, 0),
            block_low=MatchResult(block_number, 0),
            data=data,
            data_distances=(4,) * 64,
        )

    unknown = DecodedBlock(
        header_sync=MatchResult(0x1FF, 0),
        checksum=MatchResult(0xFF, 0),
        block_high=MatchResult(0xFF, 0),
        block_low=MatchResult(0xFF, 0),
        data=b"\xc9" * 64,
        data_distances=(4,) * 64,
    )
    report = _FrameDecodeBlocks(
        frame_number=5815,
        start_index=0,
        blocks=(
            make_valid(70),
            make_valid(71),
            make_valid(72),
            unknown,
            make_valid(74),
            make_valid(75),
        ),
    )

    repaired_blocks, repaired_reports, repaired_summaries = decode_pipeline._repair_track_frame_blocks(
        report.blocks,
        (report,),
    )

    repaired = repaired_blocks[3]
    assert repaired.normalized_header_sync == HEADERSYNC0
    assert repaired.normalized_block_number == 73
    assert repaired.checksum == unknown.checksum
    assert repaired.data == unknown.data
    assert repaired.normalized_checksum_matches is False
    assert repaired.repair_actions == ("sync", "block number")
    assert repaired_reports[0].blocks[3] == repaired
    assert len(repaired_summaries) == 1
    assert repaired_summaries[0].bad_checksum_slots == 1


def test_repair_track_frame_blocks_repairs_out_of_range_block_from_slot_layout() -> None:
    def make_valid(block_number: int) -> DecodedBlock:
        data = bytes([block_number & 0xFF]) * 64
        checksum = (0 + block_number + sum(data)) & 0xFF
        return DecodedBlock(
            header_sync=MatchResult(HEADERSYNC0, 0),
            checksum=MatchResult(checksum, 0),
            block_high=MatchResult((block_number >> 8) & 0xFF, 0),
            block_low=MatchResult(block_number & 0xFF, 0),
            data=data,
            data_distances=(4,) * 64,
        )

    out_of_range_data = b"\xc9" * 64
    out_of_range_checksum = (0 + 107 + sum(out_of_range_data)) & 0xFF
    out_of_range = DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 0),
        checksum=MatchResult(out_of_range_checksum, 0),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(107, 0),
        data=out_of_range_data,
        data_distances=(4,) * 64,
    )
    report = _FrameDecodeBlocks(
        frame_number=5815,
        start_index=0,
        blocks=(
            make_valid(70),
            make_valid(71),
            make_valid(72),
            out_of_range,
            make_valid(74),
            make_valid(75),
        ),
    )

    repaired_blocks, repaired_reports, repaired_summaries = decode_pipeline._repair_track_frame_blocks(
        report.blocks,
        (report,),
    )

    repaired = repaired_blocks[3]
    assert repaired.normalized_header_sync == HEADERSYNC0
    assert repaired.normalized_block_number == 73
    assert repaired.checksum == out_of_range.checksum
    assert repaired.data == out_of_range.data
    assert repaired.normalized_checksum_matches is False
    assert repaired.repair_actions == ("block number",)
    assert repaired_reports[0].blocks[3] == repaired
    assert len(repaired_summaries) == 1
    assert repaired_summaries[0].bad_checksum_slots == 1
