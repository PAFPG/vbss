from __future__ import annotations

from datetime import datetime
from io import StringIO
from types import SimpleNamespace

import numpy as np
import pytest

from vbsdecode import file_restore as file_restore_module
from vbsdecode.file_restore import (
    RS_CHUNK_HEADER_ROW,
    RS_CORRECTED_CHUNK_SIZE,
    RS_RAW_CHUNK_SIZE,
    FastChunkHeader,
    FileBackupDecodeSummary,
    MemoryChunkAlignment,
    _ChunkDecodeProgressDisplay,
    _dcg_uncompress_block,
    _dcg_uncompress_stream,
    _decode_chunk_with_alignment,
    _decode_fast_chunk,
    _decode_fast_rs_chunk,
    _decode_standard_payload_segments,
    _fast_chunk_header_top_shift,
    _fast_rs_layout,
    _fast_rs_repeat_anchor_xs_from_data_anchor_xs,
    _file_payload_error_counts,
    _FileBackupRestoreFinalizeOptions,
    _finalize_file_backup_restore,
    _fmt_source_frame_prefix,
    _load_rs_frame_bitplane,
    _looks_like_header_frame,
    _ordered_fast_chunks,
    _parse_rs_block_number,
    _print_restore_table,
    _report_decoded_tree,
    _report_standard_chunk_details,
    _resolve_absolute_block_index,
    _resolve_fast_rs_anchor_xs,
    _split_content_segment,
    _split_fast_content_segment,
    _StandardPayloadDecodeRequest,
    _unpack_segment_split,
    parse_tree_chunks,
    restore_fast_compressed_filesystem_backup,
    restore_fast_filesystem_backup,
    restore_standard_filesystem_backup,
)


def _dir_record(
    name: str,
    *,
    dir_count: int,
    file_count: int,
    protection: int = 0,
    flags: int = 0x40,
    date: tuple[int, int, int] = (0, 0, 0),
    comment: str | None = None,
) -> bytes:
    name_bytes = name.encode("latin-1")
    comment_bytes = b"" if comment is None else comment.encode("latin-1") + b"\x00"
    record_length = 40 + len(name_bytes) + len(comment_bytes)
    record = bytearray(record_length)
    record[0] = record_length
    record[8:12] = dir_count.to_bytes(4, "big", signed=False)
    record[12:16] = file_count.to_bytes(4, "big", signed=False)
    record[16:20] = protection.to_bytes(4, "big", signed=True)
    record[20:24] = date[0].to_bytes(4, "big", signed=False)
    record[24:28] = date[1].to_bytes(4, "big", signed=False)
    record[28:32] = date[2].to_bytes(4, "big", signed=False)
    record[36] = flags | (0x04 if comment is not None else 0)
    record[37] = len(name_bytes)
    name_start = 38
    record[name_start : name_start + len(name_bytes)] = name_bytes
    record[name_start + len(name_bytes)] = 0
    if comment_bytes:
        comment_start = name_start + len(name_bytes) + 1
        record[comment_start : comment_start + len(comment_bytes)] = comment_bytes
    return bytes(record)


def _file_record(
    name: str,
    *,
    size: int,
    protection: int = 0,
    flags: int = 0x40,
    date: tuple[int, int, int] = (0, 0, 0),
    comment: str | None = None,
) -> bytes:
    name_bytes = name.encode("latin-1")
    comment_bytes = b"" if comment is None else comment.encode("latin-1") + b"\x00"
    record_length = 32 + len(name_bytes) + len(comment_bytes)
    record = bytearray(record_length)
    record[0] = record_length
    record[4:8] = size.to_bytes(4, "big", signed=False)
    record[8:12] = protection.to_bytes(4, "big", signed=True)
    record[12:16] = date[0].to_bytes(4, "big", signed=False)
    record[16:20] = date[1].to_bytes(4, "big", signed=False)
    record[20:24] = date[2].to_bytes(4, "big", signed=False)
    record[28] = flags | (0x04 if comment is not None else 0)
    record[29] = len(name_bytes)
    name_start = 30
    record[name_start : name_start + len(name_bytes)] = name_bytes
    record[name_start + len(name_bytes)] = 0
    if comment_bytes:
        comment_start = name_start + len(name_bytes) + 1
        record[comment_start : comment_start + len(comment_bytes)] = comment_bytes
    return bytes(record)


def _summary_from_finalize_options(options) -> FileBackupDecodeSummary:
    return FileBackupDecodeSummary(
        output_path=options.output_path,
        label=options.label,
        first_data_frame=options.first_data_frame,
        last_frame=options.last_frame,
        resume_frame=options.resume_frame,
        directory_count=len(options.tree.directories) + 1,
        file_count=len(options.tree.files),
        total_bytes=options.total_bytes,
        error_count=options.summary_metric_value,
        total_time=0.0,
        write_output_time=0.0,
        expected_total_bytes=options.expected_total_bytes,
        interrupted=options.interrupted,
        interrupted_frame=options.interrupted_frame,
    )


def _fake_memory_chunk(**fields):
    """DecodedMemoryChunk stand-in with every field the restore reads, overridable per test."""
    defaults = {
        "start_frame": 0,
        "end_frame": 0,
        "bbox": (0, 0, 0, 0),
        "row_offset": 0,
        "present_blocks": 0,
        "prefix_blocks": 0,
        "checksum_blocks": 0,
        "data": b"",
        "frame_reports": (),
        "bad_block_numbers": (),
        "repairs": (),
    }
    defaults.update(fields)
    return SimpleNamespace(**defaults)


def test_parse_tree_chunks_handles_nested_directories_across_chunk_boundary():
    root = _dir_record("Workbench:Classes/", dir_count=1, file_count=1)
    top_file = _file_record("root.info", size=123)
    child_dir = _dir_record("DataTypes", dir_count=0, file_count=1, comment="subdir")
    child_file = _file_record("text.datatype", size=456, date=(10, 60, 50))

    tree = parse_tree_chunks((root + top_file + b"\x00padding ignored", child_dir + child_file))

    assert tree.name == "Workbench:Classes/"
    assert len(tree.files) == 1
    assert tree.files[0].name == "root.info"
    assert tree.files[0].size == 123
    assert len(tree.directories) == 1
    assert tree.directories[0].name == "DataTypes"
    assert tree.directories[0].comment == "subdir"
    assert len(tree.directories[0].files) == 1
    assert tree.directories[0].files[0].name == "text.datatype"
    assert tree.directories[0].files[0].size == 456
    assert tree.directories[0].files[0].timestamp == datetime(1978, 1, 11, 1, 0, 1)


def test_parse_rs_block_number_accepts_expected_fast_header_rows():
    assert _parse_rs_block_number(bytes.fromhex("df0bf4"), bytes.fromhex("ae3704")) == 4
    assert _parse_rs_block_number(bytes.fromhex("de0af5"), bytes.fromhex("af3605")) == 5
    assert _parse_rs_block_number(bytes.fromhex("2ca0b0"), bytes.fromhex("000000")) is None


@pytest.mark.parametrize("damaged_index", range(6))
def test_parse_rs_block_number_uses_original_two_matching_pairs(damaged_index):
    header = bytearray.fromhex("df0bf4ae3704")
    header[damaged_index] ^= 0x80
    assert _parse_rs_block_number(bytes(header[:3]), bytes(header[3:])) == 4


def test_parse_rs_block_number_rejects_two_damaged_pairs():
    header = bytearray.fromhex("df0bf4ae3704")
    header[0] ^= 0x80
    header[2] ^= 0x40
    assert _parse_rs_block_number(bytes(header[:3]), bytes(header[3:])) is None


@pytest.mark.parametrize("damaged", ["mid_header", "bottom_header", "top_trailer", "mid_trailer"])
def test_fast_frame_accepts_one_damaged_header_or_trailer(damaged):
    layout = _fast_rs_layout()
    rows = [bytes(3) for _ in range(layout.bottom_data_end_row)]
    rows[layout.mid_header_row : layout.mid_header_row + 2] = [bytes.fromhex("df0bf4"), bytes.fromhex("ae3704")]
    rows[layout.bottom_header_row : layout.bottom_header_row + 2] = [bytes.fromhex("de0af5"), bytes.fromhex("af3605")]
    rows[layout.top_trailer_row] = file_restore_module.RS_TRAILER_LINE
    rows[layout.mid_trailer_row] = file_restore_module.RS_TRAILER_LINE
    rows[getattr(layout, f"{damaged}_row")] = bytes(3)

    assert file_restore_module._fast_frame_block_numbers_from_rows(tuple(rows)) == (3, 4, 5)
    assert tuple(number for number, _ in file_restore_module._extract_fast_frame_blocks(tuple(rows))) == (3, 4, 5)


def test_fast_frame_rejects_inconsistent_headers_and_missing_trailers():
    layout = _fast_rs_layout()
    rows = [bytes(3) for _ in range(layout.bottom_data_end_row)]
    rows[layout.mid_header_row : layout.mid_header_row + 2] = [bytes.fromhex("df0bf4"), bytes.fromhex("ae3704")]
    rows[layout.bottom_header_row : layout.bottom_header_row + 2] = [bytes.fromhex("df0bf4"), bytes.fromhex("ae3704")]
    rows[layout.top_trailer_row] = file_restore_module.RS_TRAILER_LINE
    assert file_restore_module._fast_frame_block_numbers_from_rows(tuple(rows)) is None
    rows[layout.bottom_header_row : layout.bottom_header_row + 2] = [bytes.fromhex("de0af5"), bytes.fromhex("af3605")]
    rows[layout.top_trailer_row] = bytes(3)
    assert file_restore_module._fast_frame_block_numbers_from_rows(tuple(rows)) == (3, 4, 5)
    rows[layout.mid_header_row] = bytes(3)
    assert file_restore_module._fast_frame_block_numbers_from_rows(tuple(rows)) is None


def test_ordered_fast_chunks_uses_fixed_rs_chunk_windows():
    chunks = {
        0: b"tree",
        239 * 1024: b"next",
        3 * 239 * 1024: b"gap should stop ordering",
    }

    ordered = _ordered_fast_chunks(chunks)

    assert ordered == (b"tree", b"next")


def test_dcg_uncompress_block_handles_raw_copy_block():
    block = (5).to_bytes(4, "big", signed=True) + b"hello"

    next_offset, output = _dcg_uncompress_block(block)

    assert next_offset == len(block)
    assert output == b"hello"


def test_dcg_uncompress_block_handles_back_reference_tokens():
    block = bytearray()
    block.extend((-1).to_bytes(4, "big", signed=True))
    block.extend((0x0008).to_bytes(2, "big"))
    block.extend(b"abc")
    block.extend((0x0030).to_bytes(2, "big"))
    block.extend(b"mnopqrstuvwx")
    block.extend((0).to_bytes(2, "big"))

    next_offset, output = _dcg_uncompress_block(bytes(block))

    assert next_offset == len(block)
    assert output == b"abcabcmnopqrstuvwx"


def test_dcg_uncompress_stream_truncates_to_requested_output_length():
    raw_first = (3).to_bytes(4, "big", signed=True) + b"abc"
    raw_second = (4).to_bytes(4, "big", signed=True) + b"defg"

    output = _dcg_uncompress_stream(raw_first + raw_second, 5)

    assert output == b"abcde"


def test_report_decoded_tree_prints_multiline_summary(capsys):
    tree = parse_tree_chunks((_dir_record("/", dir_count=0, file_count=1) + _file_record("data.bin", size=123),))

    directory_count, file_count, total_bytes = _report_decoded_tree(tree, verbose=False)

    assert (directory_count, file_count, total_bytes) == (0, 1, 123)
    assert capsys.readouterr().out == (
        "File backup tree decoded!\n  Root: /\n  Directories: 0\n  Files: 1\n  Total size: 123 bytes\n"
    )


def test_report_decoded_tree_accepts_prefixed_summary(capsys):
    tree = parse_tree_chunks((_dir_record("Workbench:Classes/", dir_count=0, file_count=0),))

    _report_decoded_tree(tree, verbose=False, prefix="[901, 36:02.040s]")

    assert capsys.readouterr().out.startswith("[901, 36:02.040s] File backup tree decoded!\n")


def test_finalize_file_backup_restore_prints_time_taken(monkeypatch, tmp_path, capsys):
    tree = parse_tree_chunks((_dir_record("/", dir_count=0, file_count=1) + _file_record("data.bin", size=4),))
    perf_values = iter((10.0, 10.1, 10.4, 10.4, 10.5))

    monkeypatch.setattr("vbsdecode.file_restore.time.perf_counter", lambda: next(perf_values))
    monkeypatch.setattr("vbsdecode.file_restore._write_tree_contents", lambda *args, **kwargs: 4)

    summary = _finalize_file_backup_restore(
        _FileBackupRestoreFinalizeOptions(
            source=None,
            tree=tree,
            output_path=tmp_path / "out",
            payload=b"test",
            total_bytes=4,
            restore_message="Restoring files from decoded payload...",
            summary_metric_label="Errors:",
            summary_metric_value=0,
            first_data_frame=100,
            last_frame=120,
            label="Demo",
            start_time=0.0,
            restore_started=9.0,
            show_timestamps=False,
        )
    )

    output = capsys.readouterr().out
    assert "Time Taken (backup):" in output
    assert "00m 01s 400ms" in output
    assert "Bytes restored:" in output
    assert summary.total_time == pytest.approx(1.4)


def test_finalize_file_backup_restore_dry_run_does_not_create_output(tmp_path, capsys):
    tree = parse_tree_chunks((_dir_record("/", dir_count=0, file_count=1) + _file_record("data.bin", size=4),))
    output_path = tmp_path / "out"

    summary = _finalize_file_backup_restore(
        _FileBackupRestoreFinalizeOptions(
            source=None,
            tree=tree,
            output_path=output_path,
            payload=b"test",
            total_bytes=4,
            restore_message="Restoring files from decoded payload...",
            summary_metric_label="Errors:",
            summary_metric_value=0,
            first_data_frame=100,
            last_frame=120,
            label="Demo",
            start_time=0.0,
            restore_started=0.0,
            show_timestamps=False,
            dry_run=True,
        )
    )

    output = capsys.readouterr().out
    assert summary.output_path == output_path
    assert not output_path.exists()
    assert "Dry run: would restore to" in output


def test_finalize_file_backup_restore_prefixes_restore_message_with_video_timestamp(monkeypatch, tmp_path, capsys):
    tree = parse_tree_chunks(
        (_dir_record("Workbench:Classes/", dir_count=0, file_count=1) + _file_record("data.bin", size=4),)
    )
    source = SimpleNamespace(
        display_frame_id=lambda frame_number: str(frame_number),
        video_time_seconds=lambda frame_number: frame_number / 25.0,
    )
    perf_values = iter((10.0, 10.1, 10.2, 10.3, 10.4))

    monkeypatch.setattr("vbsdecode.file_restore.time.perf_counter", lambda: next(perf_values))
    monkeypatch.setattr("vbsdecode.file_restore._write_tree_contents", lambda *args, **kwargs: 4)

    _finalize_file_backup_restore(
        _FileBackupRestoreFinalizeOptions(
            source=source,
            tree=tree,
            output_path=tmp_path / "out",
            payload=b"test",
            total_bytes=4,
            restore_message="Restoring files from decoded FAST compressed payload...",
            summary_metric_label="RS corrections:",
            summary_metric_value=0,
            first_data_frame=285,
            last_frame=1246,
            label="Workbench:Classes/",
            start_time=0.0,
            restore_started=9.0,
            show_timestamps=True,
            dry_run=True,
        )
    )

    output = capsys.readouterr().out
    assert "[1246, 00:49.840s] Restoring files from decoded FAST compressed payload..." in output


def test_fast_restore_reports_codewords_near_correction_limit(tmp_path, capsys):
    tree = parse_tree_chunks((_dir_record("/", dir_count=0, file_count=0),))
    _finalize_file_backup_restore(
        _FileBackupRestoreFinalizeOptions(
            source=None,
            tree=tree,
            output_path=tmp_path / "out",
            payload=b"",
            total_bytes=0,
            restore_message="Restoring",
            summary_metric_label="RS corrections:",
            summary_metric_value=3,
            first_data_frame=0,
            last_frame=1,
            label="FAST",
            start_time=0,
            restore_started=0,
            show_timestamps=False,
            dry_run=True,
            rs_chunk_count=1,
            rs_budget_used=(0, 11, 12, 16),
        )
    )
    output = capsys.readouterr().out
    assert "RS codeword peak:     16/16 parity symbols used" in output
    assert "RS near limit:        2/4 codewords >= 12/16; 1 at 16/16" in output


def test_decode_chunk_with_alignment_calls_progress_callback(monkeypatch):
    calls: list[tuple[int, int, int]] = []

    class FakeSource:
        def load_frame(self, frame_number: int, bbox):
            return SimpleNamespace(frame_number=frame_number, bbox=bbox)

    monkeypatch.setattr("vbsdecode.file_restore.decode_frame_blocks", lambda loaded, row_offset: ())

    chunk = _decode_chunk_with_alignment(
        FakeSource(),
        10,
        12,
        MemoryChunkAlignment(bbox=(0, 0, 1, 1), row_offset=0, prefix_blocks=0, present_blocks=0, checksum_blocks=0),
        progress_callback=lambda frame_number, current_index, total_frames: calls.append(
            (frame_number, current_index, total_frames)
        ),
    )

    assert chunk.start_frame == 10
    assert chunk.end_frame == 12
    assert calls == [(10, 1, 3), (11, 2, 3), (12, 3, 3)]


def test_load_rs_frame_bitplane_uses_ntsc_frame_height(monkeypatch):
    from vbsdecode import constants as constants_module

    original_video_system = constants_module.VIDEO_SYSTEM

    class FakeSource:
        sync_anchor_xs = None

        def load_gray(self, frame_number: int):
            return np.full((442, 704), 255, dtype=np.uint8)

    try:
        constants_module.set_video_system("ntsc")
        bitplane = _load_rs_frame_bitplane(FakeSource(), 10, (0, 0, 704, 442))
    finally:
        constants_module.set_video_system(original_video_system)

    assert bitplane.shape == (221, 44)


def test_fast_rs_layout_uses_ntsc_block_geometry():
    from vbsdecode import constants as constants_module

    original_video_system = constants_module.VIDEO_SYSTEM
    try:
        constants_module.set_video_system("ntsc")
        layout = _fast_rs_layout()
    finally:
        constants_module.set_video_system(original_video_system)

    assert layout.frame_height == 221
    assert layout.block_data_rows == 69
    assert layout.block_data_bytes == 207
    assert layout.block_count == 1262
    assert layout.top_data_end_row == 71
    assert layout.mid_header_row == 74
    assert layout.bottom_data_end_row == 219
    assert tuple(layout.alignment_row_indices.tolist()) == (71, 72, 73, 74, 75, 145, 146, 147, 148, 149)


@pytest.mark.parametrize("payload_case", ("complete", "error", "short"))
def test_restore_standard_filesystem_backup_reuses_sequence_alignment_for_first_payload_chunk(
    monkeypatch, tmp_path, payload_case
):
    result = SimpleNamespace(
        first_data_frame=465,
        header=SimpleNamespace(
            bbox=(16, 15, 720, 559),
            to_analysis_bbox=lambda: (16, 15, 720, 559),
            row_offset=0,
            parsed=SimpleNamespace(name="VBS20"),
        ),
        analysis_bbox=(16, 15, 720, 559),
        to_analysis_bbox=lambda: (16, 15, 720, 559),
        data_decode=SimpleNamespace(bbox=(16, 15, 720, 559), to_analysis_bbox=lambda: (16, 15, 720, 559), row_offset=0),
    )

    tree = parse_tree_chunks((_dir_record("/", dir_count=0, file_count=1) + _file_record("data.bin", size=4),))
    calls: list[tuple[str, object]] = []

    class FakeSource:
        def frame_numbers(self):
            return [465, 466, 467, 468, 469, 825, 826]

    monkeypatch.setattr(
        "vbsdecode.file_restore._build_sync_cache",
        lambda source: (
            source.frame_numbers(),
            {frame: index for index, frame in enumerate(source.frame_numbers())},
            {464: "track", 468: "track", 469: None, 827: "track"},
        ),
    )

    split_results = iter(((465, 467, 825), (825, 826, None)))
    monkeypatch.setattr(
        "vbsdecode.file_restore._split_fast_content_segment", lambda *args, **kwargs: next(split_results)
    )

    def fake_find_memory_chunk_alignment(source, start_frame, end_frame, base_bbox, **kwargs):
        calls.append(("find_alignment", (start_frame, end_frame, base_bbox, kwargs.get("preferred_row_offset"))))
        return MemoryChunkAlignment(
            bbox=base_bbox, row_offset=0, prefix_blocks=32, present_blocks=32, checksum_blocks=32
        )

    def fake_decode_chunk_with_alignment(source, start_frame, end_frame, alignment, progress_callback=None):
        calls.append(("decode_chunk", (start_frame, end_frame, alignment.bbox, alignment.row_offset)))
        if start_frame == 465:
            return _fake_memory_chunk(
                prefix_blocks=32,
                checksum_blocks=32,
                data=_dir_record("/", dir_count=0, file_count=1) + _file_record("data.bin", size=4),
            )
        assert alignment.bbox == (16, 15, 720, 559)
        assert alignment.row_offset == 0
        if payload_case == "error":
            raise ValueError("could not decode file payload chunk")
        return _fake_memory_chunk(
            prefix_blocks=32,
            checksum_blocks=32,
            bbox=alignment.bbox,
            row_offset=alignment.row_offset,
            data=b"test" if payload_case == "complete" else b"te",
        )

    monkeypatch.setattr("vbsdecode.file_restore.find_memory_chunk_alignment", fake_find_memory_chunk_alignment)
    monkeypatch.setattr("vbsdecode.file_restore._decode_chunk_with_alignment", fake_decode_chunk_with_alignment)
    monkeypatch.setattr("vbsdecode.file_restore.parse_tree_chunks", lambda chunks: tree)
    monkeypatch.setattr(
        "vbsdecode.file_restore._finalize_file_backup_restore",
        _summary_from_finalize_options,
    )

    summary = restore_standard_filesystem_backup(
        FakeSource(),
        result,
        tmp_path / "out",
        verbose=False,
        start_time=0.0,
        show_timestamps=False,
    )

    assert summary.total_bytes == {"complete": 4, "error": 0, "short": 2}[payload_case]
    assert summary.interrupted is (payload_case != "complete")
    assert summary.resume_frame == (825 if payload_case == "error" else None)
    assert summary.tracksync_frames == (468,)
    find_calls = [entry for entry in calls if entry[0] == "find_alignment"]
    decode_calls = [entry for entry in calls if entry[0] == "decode_chunk"]
    assert find_calls == []
    assert decode_calls[0] == ("decode_chunk", (465, 467, (16, 15, 720, 559), 0))
    assert decode_calls[1] == ("decode_chunk", (825, 826, (16, 15, 720, 559), 0))


def test_restore_standard_filesystem_backup_falls_back_to_tree_alignment_search_when_direct_tree_decode_is_short(
    monkeypatch, tmp_path
):
    result = SimpleNamespace(
        first_data_frame=465,
        header=SimpleNamespace(
            bbox=(16, 15, 720, 559),
            to_analysis_bbox=lambda: (16, 15, 720, 559),
            row_offset=0,
            parsed=SimpleNamespace(name="VBS20"),
        ),
        analysis_bbox=(16, 15, 720, 559),
        to_analysis_bbox=lambda: (16, 15, 720, 559),
        data_decode=SimpleNamespace(bbox=(16, 15, 720, 559), to_analysis_bbox=lambda: (16, 15, 720, 559), row_offset=0),
    )

    tree = parse_tree_chunks((_dir_record("/", dir_count=0, file_count=1) + _file_record("data.bin", size=4),))
    calls: list[tuple[str, object]] = []

    class FakeSource:
        def frame_numbers(self):
            return [465, 466, 467, 825, 826]

    monkeypatch.setattr(
        "vbsdecode.file_restore._build_sync_cache",
        lambda source: ([465, 466, 467, 825, 826], {465: 0, 466: 1, 467: 2, 825: 3, 826: 4}, {}),
    )

    split_results = iter(((465, 467, 825), (825, 826, None)))
    monkeypatch.setattr(
        "vbsdecode.file_restore._split_fast_content_segment", lambda *args, **kwargs: next(split_results)
    )

    def fake_find_memory_chunk_alignment(source, start_frame, end_frame, base_bbox, **kwargs):
        calls.append(("find_alignment", (start_frame, end_frame, base_bbox, kwargs.get("preferred_row_offset"))))
        return MemoryChunkAlignment(
            bbox=base_bbox, row_offset=0, prefix_blocks=32, present_blocks=32, checksum_blocks=32
        )

    def fake_decode_chunk_with_alignment(source, start_frame, end_frame, alignment, progress_callback=None):
        calls.append(("decode_chunk", (start_frame, end_frame, alignment.bbox, alignment.row_offset)))
        if (
            start_frame == 465
            and len([entry for entry in calls if entry[0] == "decode_chunk" and entry[1][0] == 465]) == 1
        ):
            return _fake_memory_chunk(prefix_blocks=4, checksum_blocks=4, data=b"short")
        if start_frame == 465:
            return _fake_memory_chunk(
                prefix_blocks=32,
                checksum_blocks=32,
                data=_dir_record("/", dir_count=0, file_count=1) + _file_record("data.bin", size=4),
            )
        return _fake_memory_chunk(
            prefix_blocks=32, checksum_blocks=32, bbox=alignment.bbox, row_offset=alignment.row_offset, data=b"test"
        )

    monkeypatch.setattr("vbsdecode.file_restore.find_memory_chunk_alignment", fake_find_memory_chunk_alignment)
    monkeypatch.setattr("vbsdecode.file_restore._decode_chunk_with_alignment", fake_decode_chunk_with_alignment)
    monkeypatch.setattr("vbsdecode.file_restore.parse_tree_chunks", lambda chunks: tree)
    monkeypatch.setattr(
        "vbsdecode.file_restore._finalize_file_backup_restore",
        _summary_from_finalize_options,
    )

    summary = restore_standard_filesystem_backup(
        FakeSource(),
        result,
        tmp_path / "out",
        verbose=False,
        start_time=0.0,
        show_timestamps=False,
    )

    assert summary.total_bytes == 4
    find_calls = [entry for entry in calls if entry[0] == "find_alignment"]
    decode_calls = [entry for entry in calls if entry[0] == "decode_chunk"]
    assert find_calls == [("find_alignment", (465, 467, (16, 15, 720, 559), 0))]
    assert decode_calls[0] == ("decode_chunk", (465, 467, (16, 15, 720, 559), 0))
    assert decode_calls[1] == ("decode_chunk", (465, 467, (16, 15, 720, 559), 0))


def test_restore_standard_filesystem_backup_logs_chunk_details_when_log_errors_enabled(monkeypatch, tmp_path, capsys):
    result = SimpleNamespace(
        first_data_frame=465,
        header=SimpleNamespace(
            bbox=(16, 15, 720, 559),
            to_analysis_bbox=lambda: (16, 15, 720, 559),
            row_offset=0,
            parsed=SimpleNamespace(name="VBS20"),
        ),
        analysis_bbox=(16, 15, 720, 559),
        to_analysis_bbox=lambda: (16, 15, 720, 559),
        data_decode=SimpleNamespace(bbox=(16, 15, 720, 559), to_analysis_bbox=lambda: (16, 15, 720, 559), row_offset=0),
    )

    tree = parse_tree_chunks((_dir_record("/", dir_count=0, file_count=1) + _file_record("data.bin", size=4),))

    class FakeSource:
        def frame_numbers(self):
            return [465, 466, 467, 825, 826]

    monkeypatch.setattr(
        "vbsdecode.file_restore._build_sync_cache",
        lambda source: ([465, 466, 467, 825, 826], {465: 0, 466: 1, 467: 2, 825: 3, 826: 4}, {}),
    )
    split_results = iter(((465, 467, 825), (825, 826, None)))
    monkeypatch.setattr(
        "vbsdecode.file_restore._split_fast_content_segment", lambda *args, **kwargs: next(split_results)
    )
    monkeypatch.setattr(
        "vbsdecode.file_restore.find_memory_chunk_alignment",
        lambda source, start_frame, end_frame, base_bbox, **kwargs: MemoryChunkAlignment(
            bbox=base_bbox, row_offset=0, prefix_blocks=32, present_blocks=32, checksum_blocks=32
        ),
    )

    def fake_decode_chunk_with_alignment(source, start_frame, end_frame, alignment, progress_callback=None):
        if start_frame == 465:
            return _fake_memory_chunk(
                prefix_blocks=32,
                checksum_blocks=32,
                data=_dir_record("/", dir_count=0, file_count=1) + _file_record("data.bin", size=4),
            )
        return _fake_memory_chunk(
            prefix_blocks=32, checksum_blocks=30, bbox=alignment.bbox, row_offset=alignment.row_offset, data=b"test"
        )

    monkeypatch.setattr("vbsdecode.file_restore._decode_chunk_with_alignment", fake_decode_chunk_with_alignment)
    monkeypatch.setattr("vbsdecode.file_restore.parse_tree_chunks", lambda chunks: tree)
    monkeypatch.setattr(
        "vbsdecode.file_restore._finalize_file_backup_restore",
        _summary_from_finalize_options,
    )

    restore_standard_filesystem_backup(
        FakeSource(),
        result,
        tmp_path / "out",
        verbose=False,
        log_errors=True,
        start_time=0.0,
        show_timestamps=False,
    )

    output = capsys.readouterr().out
    assert "Chunk #1: Blocks 32 | CRC 30/32 | Bad 2" in output
    assert "          VBS Slots:" in output
    assert "Alignment:" not in output


@pytest.mark.parametrize("bad_blocks", (0, 1))
def test_standard_chunk_details_use_floppy_colors_and_alignment(monkeypatch, capsys, bad_blocks):
    monkeypatch.setattr("vbsdecode.file_restore._paint", lambda text, role: f"<{role}>{text}</{role}>")
    statuses = ("ok", "ok", "ok", "bad" if bad_blocks else "ok")
    chunk = _fake_memory_chunk(
        prefix_blocks=2,
        checksum_blocks=2 - bad_blocks,
        present_blocks=3,
        frame_reports=(SimpleNamespace(slot_statuses=statuses, header_repairs=(), jitter_samples=()),),
    )

    _report_standard_chunk_details(chunk, label="Chunk #1")

    lines = capsys.readouterr().out.splitlines()
    good_role = "track" if bad_blocks else "ok"
    total_role = "bad" if bad_blocks else "ok"
    assert len(lines) == 2
    assert lines[0].startswith("<track>Chunk #1</track>: Blocks <ok>2</ok> | CRC ")
    assert f"<{good_role}>{2 - bad_blocks}</{good_role}>/<{total_role}>2</{total_role}>" in lines[0]
    assert "Detected <track>3</track>" in lines[0]
    assert lines[1].startswith("          VBS Slots: <ok>4</ok> decoded | CRC ")
    assert f"<{good_role}>{4 - bad_blocks}</{good_role}>/<{total_role}>4</{total_role}>" in lines[1]
    assert all(f"Bad <{total_role}>{bad_blocks}</{total_role}>" in line for line in lines)


def test_chunk_decode_progress_display_renders_timestamped_inline_progress(monkeypatch):
    class InteractiveStream(StringIO):
        def isatty(self) -> bool:
            return True

    source = SimpleNamespace(
        display_frame_id=lambda frame_number: f"{frame_number}A",
        video_time_seconds=lambda frame_number: 37.72,
    )
    stream = InteractiveStream()
    monkeypatch.setattr("vbsdecode.file_restore.time.perf_counter", lambda: 12.5)
    progress = _ChunkDecodeProgressDisplay(
        source,
        label="Decoding chunk #1",
        show_timestamps=True,
        show_wall_time=False,
        start_time=10.0,
        stream=stream,
    )

    progress.update(frame_number=741, current_index=3, total_frames=10)

    assert stream.getvalue() == "\r[741A, 00:37.720s] Decoding chunk #1: ██████░░░░░░░░░░░░░░ 30%"


def test_fmt_source_frame_prefix_uses_video_timestamp_when_available():
    source = SimpleNamespace(
        display_frame_id=lambda frame_number: f"{frame_number}A", video_time_seconds=lambda frame_number: 37.72
    )

    assert _fmt_source_frame_prefix(source, 741, show_timestamps=True) == "[741A, 00:37.720s]"


def test_restore_standard_filesystem_backup_keeps_chunk_decoded_line_after_inline_progress(
    monkeypatch, tmp_path, capsys
):
    result = SimpleNamespace(
        first_data_frame=465,
        header=SimpleNamespace(
            to_analysis_bbox=lambda: (0, 0, 10, 10), row_offset=0, parsed=SimpleNamespace(name="FS")
        ),
        data_decode=SimpleNamespace(to_analysis_bbox=lambda: (0, 0, 10, 10), row_offset=0),
    )

    class FakeSource:
        def frame_numbers(self):
            return [465, 466, 467, 825, 826]

        def display_frame_id(self, frame_number: int) -> str:
            return str(frame_number)

        def video_time_seconds(self, frame_number: int) -> float:
            return frame_number / 25.0

    monkeypatch.setattr(
        "vbsdecode.file_restore._build_sync_cache",
        lambda source: ([465, 466, 467, 825, 826], {465: 0, 466: 1, 467: 2, 825: 3, 826: 4}, {}),
    )
    split_results = iter(((465, 467, 825), (825, 826, None)))
    monkeypatch.setattr(
        "vbsdecode.file_restore._split_fast_content_segment", lambda *args, **kwargs: next(split_results)
    )
    monkeypatch.setattr(
        "vbsdecode.file_restore.find_memory_chunk_alignment",
        lambda source, start_frame, end_frame, base_bbox, **kwargs: MemoryChunkAlignment(
            bbox=base_bbox, row_offset=0, prefix_blocks=32, present_blocks=32, checksum_blocks=32
        ),
    )

    def fake_decode_chunk_with_alignment(source, start_frame, end_frame, alignment, progress_callback=None):
        if progress_callback is not None:
            for current_index, frame_number in enumerate(range(start_frame, end_frame + 1), start=1):
                progress_callback(frame_number, current_index, end_frame - start_frame + 1)
        if start_frame == 465:
            return _fake_memory_chunk(
                prefix_blocks=32,
                checksum_blocks=32,
                data=_dir_record("/", dir_count=0, file_count=1) + _file_record("data.bin", size=4),
            )
        return _fake_memory_chunk(
            prefix_blocks=32, checksum_blocks=30, bbox=alignment.bbox, row_offset=alignment.row_offset, data=b"test"
        )

    tree = parse_tree_chunks((_dir_record("/", dir_count=0, file_count=1) + _file_record("data.bin", size=4),))
    monkeypatch.setattr("vbsdecode.file_restore._decode_chunk_with_alignment", fake_decode_chunk_with_alignment)
    monkeypatch.setattr("vbsdecode.file_restore.parse_tree_chunks", lambda chunks: tree)
    monkeypatch.setattr(
        "vbsdecode.file_restore._finalize_file_backup_restore",
        _summary_from_finalize_options,
    )

    restore_standard_filesystem_backup(
        FakeSource(),
        result,
        tmp_path / "out",
        verbose=False,
        log_errors=False,
        start_time=0.0,
        show_timestamps=True,
    )

    output = capsys.readouterr().out
    assert "Decoding chunk #1 (frames" in output
    assert "Chunk #1 decoded [2 errors], backup 100% complete." in output


def test_split_content_segment_treats_unreadable_source_frame_as_interruption(monkeypatch):
    class FakeSource:
        def load_gray(self, frame_number: int):
            if frame_number == 5:
                raise ValueError("could not read frame 5 from capture.avi")
            return np.zeros((8, 8), dtype=np.uint8)

    monkeypatch.setattr("vbsdecode.sync_scan.detect_fast_sync_from_array", lambda gray: None)

    frame_numbers = [0, 1, 2, 3, 4, 5]
    frame_index = {frame_number: index for index, frame_number in enumerate(frame_numbers)}

    segment_start, segment_end, next_start, interrupted_frame = _split_content_segment(
        FakeSource(),
        frame_numbers,
        frame_index,
        {},
        2,
    )

    assert (segment_start, segment_end, next_start, interrupted_frame) == (2, 4, None, 5)


@pytest.mark.parametrize(
    ("missed_sync_frames", "header_frames", "expected_next_start"),
    (
        ((), (), 30),
        ((15,), (), 30),  # lone missed sync detection inside the sync run
        ((18,), (), 30),  # same, on a sparse probe position
        ((13, 14), (), 13),  # two frames without sync are content
        ((15,), (15,), 15),  # a lone backup header frame between TRACKSYNC frames ends the sync run
    ),
)
@pytest.mark.parametrize("split", (_split_content_segment, _split_fast_content_segment))
def test_split_treats_lone_missed_sync_frame_as_part_of_sync_run(
    monkeypatch, split, missed_sync_frames, header_frames, expected_next_start
):
    monkeypatch.setattr(
        "vbsdecode.file_restore._looks_like_header_frame",
        lambda source, frame_number, sync_frame_number: frame_number in header_frames,
    )
    # Content 0-9, sync run 10-29, content 30-39; the prefilled sync cache stands in for frame detection.
    sync_cache = {
        frame: ("backup" if 10 <= frame <= 29 and frame not in missed_sync_frames else None) for frame in range(40)
    }
    frame_numbers = list(range(40))
    frame_index = {frame: frame for frame in frame_numbers}

    segment_start, segment_end, next_start, interrupted_frame = _unpack_segment_split(
        split(None, frame_numbers, frame_index, sync_cache, 0)
    )

    assert (segment_start, segment_end, next_start, interrupted_frame) == (0, 9, expected_next_start, None)


@pytest.mark.parametrize("valid_header", (False, True))
def test_sync_run_header_requires_verified_detection(monkeypatch, valid_header):
    source = SimpleNamespace(load_gray=lambda frame: np.zeros((8, 8), dtype=np.uint8))
    monkeypatch.setattr(
        "vbsdecode.sync_scan.detect_fast_sync_from_array",
        lambda gray: SimpleNamespace(bbox=(0, 0, 8, 8)),
    )
    monkeypatch.setattr("vbsdecode.sync_scan.derive_analysis_bbox_from_array", lambda *args, **kwargs: (0, 0, 8, 8))
    monkeypatch.setattr("vbsdecode.header_decode.header_marker_gate_from_source", lambda *args: True)

    def find_header(frame, sync_frame, source, bbox, **kwargs):
        assert (frame, sync_frame) == (112071, 112070)
        detection = SimpleNamespace(
            variant="full", parsed=SimpleNamespace(type_code=1), verified_block_count=int(valid_header)
        )
        return detection if kwargs["accept"](detection) else None

    monkeypatch.setattr("vbsdecode.header_decode.find_best_header_frame_detection_from_source", find_header)

    assert _looks_like_header_frame(source, 112071, 112070) is valid_header


def test_restore_table_header_does_not_add_extra_trailing_slash(capsys):
    tree = parse_tree_chunks(
        (_dir_record("Workbench:Classes/", dir_count=0, file_count=1) + _file_record("data.bin", size=4),)
    )

    _print_restore_table(tree, {"Workbench:Classes/data.bin": (4, 4)})

    output = capsys.readouterr().out
    assert "Workbench:Classes//" not in output
    assert output.startswith(" Workbench:Classes/")


def test_fast_rs_repeat_anchor_xs_from_data_anchor_xs_maps_wide_anchors_to_repeat_starts():
    assert _fast_rs_repeat_anchor_xs_from_data_anchor_xs((177, 353, 529, 705)) == (49, 225, 401, 577)


def test_resolve_fast_rs_anchor_xs_prefers_latched_sync_anchors(monkeypatch):
    source = SimpleNamespace(sync_anchor_xs=(49, 225, 401, 577))

    def _unexpected_detector(*args, **kwargs):
        raise AssertionError("fallback detector should not be used when sync anchors are already latched")

    monkeypatch.setattr("vbsdecode.file_restore.detect_fast_data_anchor_xs_from_array", _unexpected_detector)

    resolved = _resolve_fast_rs_anchor_xs(source, (49, 13, 753, 557), gray=None)

    assert resolved == (49, 225, 401, 577)


def test_resolve_fast_rs_anchor_xs_falls_back_to_data_anchor_detection(monkeypatch):
    source = SimpleNamespace(sync_anchor_xs=None)
    gray = object()

    monkeypatch.setattr(
        "vbsdecode.file_restore.detect_fast_data_anchor_xs_from_array",
        lambda _detected_gray, bbox: (177, 353, 529, 705),
    )

    resolved = _resolve_fast_rs_anchor_xs(source, (49, 13, 753, 557), gray=gray)

    assert resolved == (49, 225, 401, 577)


def test_resolve_absolute_block_index_keeps_repeated_fast_frames_on_same_triplet():
    assert _resolve_absolute_block_index(1, 1) == 1
    assert _resolve_absolute_block_index(1, 1) == 1
    assert _resolve_absolute_block_index(4, 1) == 4
    assert _resolve_absolute_block_index(4, 4) == 4
    assert _resolve_absolute_block_index(7, 4) == 7


def test_restore_fast_filesystem_backup_latches_sequence_anchor_xs(monkeypatch, tmp_path):
    result = SimpleNamespace(
        first_data_frame=300,
        anchor_xs=(10, 20, 30, 40),
        header=SimpleNamespace(
            to_analysis_bbox=lambda: (49, 13, 753, 557),
            parsed=SimpleNamespace(name="FAST"),
        ),
        data_decode=SimpleNamespace(
            anchor_xs=(49, 225, 401, 577),
            to_analysis_bbox=lambda: (50, 14, 754, 558),
        ),
    )

    class FakeSource:
        def __init__(self):
            self.sync_anchor_xs = None

        def set_sync_anchor_xs(self, anchor_xs):
            self.sync_anchor_xs = anchor_xs

        def load_gray(self, frame_number: int):
            return np.zeros((10, 10), dtype=np.uint8)

    source = FakeSource()

    monkeypatch.setattr("vbsdecode.file_restore._build_sync_cache", lambda src: ([300], {300: 0}, {}))
    monkeypatch.setattr("vbsdecode.file_restore._split_fast_content_segment", lambda *args, **kwargs: (300, 300, None))
    tree_chunk = _dir_record("/", dir_count=0, file_count=0)

    def fake_decode_fast_chunk(src, segment_start, segment_end, bbox, **kwargs):
        assert src.sync_anchor_xs == (49, 225, 401, 577)
        assert bbox == (50, 14, 754, 558)
        return SimpleNamespace(
            header=SimpleNamespace(frame_number=300, offset=0, length=len(tree_chunk), row_offset=0),
            data_start_frame=300,
            end_frame=300,
            corrected_errors=0,
            bbox=None,
            frame_reports=(),
            payload=tree_chunk,
        )

    monkeypatch.setattr("vbsdecode.file_restore._decode_fast_chunk", fake_decode_fast_chunk)
    monkeypatch.setattr(
        "vbsdecode.file_restore._finalize_file_backup_restore",
        _summary_from_finalize_options,
    )

    summary = restore_fast_filesystem_backup(
        source,
        result,
        tmp_path / "out",
        verbose=False,
        start_time=0.0,
        show_timestamps=False,
    )

    assert source.sync_anchor_xs == (49, 225, 401, 577)
    assert summary.first_data_frame == 300
    assert summary.resume_frame is None


def test_restore_fast_filesystem_backup_skips_initial_sync_frames(monkeypatch, tmp_path):
    result = SimpleNamespace(
        first_data_frame=300,
        anchor_xs=(10, 20, 30, 40),
        header=SimpleNamespace(
            to_analysis_bbox=lambda: (49, 13, 753, 557),
            parsed=SimpleNamespace(name="FAST"),
        ),
        data_decode=SimpleNamespace(
            anchor_xs=(49, 225, 401, 577),
            to_analysis_bbox=lambda: (50, 14, 754, 558),
        ),
    )

    class FakeSource:
        def __init__(self):
            self.sync_anchor_xs = None

        def set_sync_anchor_xs(self, anchor_xs):
            self.sync_anchor_xs = anchor_xs

        def load_gray(self, frame_number: int):
            return np.zeros((10, 10), dtype=np.uint8)

    source = FakeSource()
    sync_cache = {300: "sync", 301: "sync", 302: None}
    monkeypatch.setattr(
        "vbsdecode.file_restore._build_sync_cache",
        lambda src: ([300, 301, 302], {300: 0, 301: 1, 302: 2}, sync_cache),
    )
    split_starts: list[int] = []

    def fake_split_fast_content_segment(_source, _frame_numbers, _frame_index, _sync_cache, start_frame, **kwargs):
        split_starts.append(start_frame)
        return 302, 302, None

    monkeypatch.setattr("vbsdecode.file_restore._split_fast_content_segment", fake_split_fast_content_segment)
    tree_chunk = _dir_record("/", dir_count=0, file_count=0)
    monkeypatch.setattr(
        "vbsdecode.file_restore._decode_fast_chunk",
        lambda src, segment_start, segment_end, bbox, **kwargs: SimpleNamespace(
            header=SimpleNamespace(frame_number=302, offset=0, length=len(tree_chunk), row_offset=0),
            data_start_frame=302,
            end_frame=302,
            corrected_errors=0,
            bbox=None,
            frame_reports=(),
            payload=tree_chunk,
        ),
    )
    monkeypatch.setattr(
        "vbsdecode.file_restore._finalize_file_backup_restore",
        _summary_from_finalize_options,
    )

    summary = restore_fast_filesystem_backup(
        source,
        result,
        tmp_path / "out",
        verbose=False,
        start_time=0.0,
        show_timestamps=False,
    )

    assert split_starts == [302]
    assert summary.resume_frame is None


def test_decode_fast_chunk_retries_downward_bbox_shift_when_initial_top_shift_is_invalid(monkeypatch):
    base_bbox = (49, 13, 753, 557)
    shifted_bbox = (49, 15, 753, 559)

    class FakeSource:
        def load_gray(self, frame_number):
            return np.zeros((576, 720), dtype=np.uint8)

    attempted_bboxes: list[tuple[int, int, int, int]] = []

    monkeypatch.setattr(
        "vbsdecode.file_restore._iter_candidate_bboxes",
        lambda bbox, max_top_shift: (base_bbox, shifted_bbox),
    )

    def fake_find_fast_chunk_header(source, segment_start, segment_end, bbox):
        attempted_bboxes.append(bbox)
        if bbox == base_bbox:
            return FastChunkHeader(frame_number=265, offset=0, length=787, row_offset=0)
        return FastChunkHeader(frame_number=265, offset=0, length=787, row_offset=RS_CHUNK_HEADER_ROW)

    def fake_find_fast_data_start(source, segment_start, segment_end, bbox, gray_cache=None, top_shift=0):
        if bbox == base_bbox:
            raise ValueError("FAST RS top_shift=-14 moves bbox outside image bounds")
        assert top_shift == 0
        return 271

    def fake_decode_fast_rs_chunk(source, start_frame, end_frame, bbox, gray_cache=None, top_shift=0, **kwargs):
        assert bbox == shifted_bbox
        assert start_frame == 271
        assert top_shift == 0
        return b"\x00" * RS_RAW_CHUNK_SIZE

    monkeypatch.setattr("vbsdecode.file_restore._find_fast_chunk_header", fake_find_fast_chunk_header)
    monkeypatch.setattr("vbsdecode.file_restore._find_fast_data_start", fake_find_fast_data_start)
    monkeypatch.setattr("vbsdecode.file_restore._decode_fast_rs_chunk", fake_decode_fast_rs_chunk)
    monkeypatch.setattr(
        "vbsdecode.file_restore.rs_correct_chunk",
        lambda raw_chunk, **kwargs: (b"\x11" * RS_CORRECTED_CHUNK_SIZE, 0),
    )

    result = _decode_fast_chunk(FakeSource(), 263, 608, base_bbox)

    assert attempted_bboxes == [base_bbox, shifted_bbox]
    assert result.header.row_offset == RS_CHUNK_HEADER_ROW
    assert result.data_start_frame == 271
    assert result.corrected_errors == 0
    assert result.payload == b"\x11" * RS_CORRECTED_CHUNK_SIZE


def test_decode_fast_chunk_uses_parity_adjusted_bbox_candidates(monkeypatch):
    base_bbox = (29, 18, 700, 562)
    parity_bbox = (29, 18, 701, 562)

    class FakeSource:
        def load_gray(self, frame_number: int):
            return np.zeros((576, 720), dtype=np.uint8)

    attempted_bboxes: list[tuple[int, int, int, int]] = []

    def fake_find_fast_chunk_header(source, segment_start, segment_end, bbox):
        attempted_bboxes.append(bbox)
        if bbox != parity_bbox:
            raise ValueError(f"FAST RS bbox must have even width/height, got {bbox}")
        return FastChunkHeader(frame_number=265, offset=0, length=787, row_offset=RS_CHUNK_HEADER_ROW)

    monkeypatch.setattr("vbsdecode.file_restore._find_fast_chunk_header", fake_find_fast_chunk_header)
    monkeypatch.setattr(
        "vbsdecode.file_restore._find_fast_data_start",
        lambda source, segment_start, segment_end, bbox, gray_cache=None, top_shift=0: 271,
    )

    def fake_decode_fast_rs_chunk(source, start_frame, end_frame, bbox, gray_cache=None, top_shift=0, **kwargs):
        assert bbox == parity_bbox
        return b"\x00" * RS_RAW_CHUNK_SIZE

    monkeypatch.setattr("vbsdecode.file_restore._decode_fast_rs_chunk", fake_decode_fast_rs_chunk)
    monkeypatch.setattr(
        "vbsdecode.file_restore.rs_correct_chunk",
        lambda raw_chunk, **kwargs: (b"\x22" * RS_CORRECTED_CHUNK_SIZE, 0),
    )

    result = _decode_fast_chunk(FakeSource(), 263, 608, base_bbox)

    assert attempted_bboxes[0] == parity_bbox
    assert base_bbox not in attempted_bboxes
    assert result.payload == b"\x22" * RS_CORRECTED_CHUNK_SIZE


def test_decode_fast_rs_chunk_zero_fills_sparse_missing_blocks(monkeypatch):
    class FakeSource:
        def load_gray(self, frame_number: int):
            return np.zeros((8, 8), dtype=np.uint8)

    layout = SimpleNamespace(block_count=6, block_data_bytes=3)
    frame_tags = {
        100: (0, 1, 2),
        101: (4, 5, 6),
    }

    monkeypatch.setattr("vbsdecode.file_restore._fast_rs_layout", lambda: layout)
    monkeypatch.setattr(
        "vbsdecode.file_restore._prepare_fast_rs_sample_indices",
        lambda source, bbox, gray, top_shift=0: (np.array([0], dtype=np.int32), np.array([0], dtype=np.int32)),
    )
    monkeypatch.setattr(
        "vbsdecode.file_restore._sample_fast_rs_frame_bitplane_from_gray",
        lambda source, frame_number, gray, x_indices, y_indices: np.array([[frame_number]], dtype=np.int32),
    )
    monkeypatch.setattr("vbsdecode.file_restore._decode_rs_rows", lambda bitplane: bitplane)
    monkeypatch.setattr(
        "vbsdecode.file_restore._fast_frame_block_numbers_from_rows",
        lambda rows: frame_tags.get(int(rows[0, 0])),
    )

    def fake_extract_fast_frame_blocks(rows):
        frame_number = rows[0][0]
        top_block, mid_block, bottom_block = frame_tags[frame_number]
        return (
            (top_block, bytes([top_block]) * layout.block_data_bytes),
            (mid_block, bytes([mid_block]) * layout.block_data_bytes),
            (bottom_block, bytes([bottom_block]) * layout.block_data_bytes),
        )

    monkeypatch.setattr("vbsdecode.file_restore._extract_fast_frame_blocks", fake_extract_fast_frame_blocks)

    raw_chunk = _decode_fast_rs_chunk(FakeSource(), 100, 101, (10, 10, 12, 12))

    assert raw_chunk == (b"\x00\x00\x00\x01\x01\x01\x02\x02\x02\x00\x00\x00\x04\x04\x04\x05\x05\x05")


def test_retry_fast_field_alignment_requires_sequential_headers(monkeypatch):
    sampled = []

    def sample(source, frame_number, gray, x_indices, y_indices):
        sampled.append(int(y_indices[0]))
        return np.array([[y_indices[0]]])

    monkeypatch.setattr(file_restore_module, "_sample_fast_rs_frame_bitplane_from_gray", sample)
    monkeypatch.setattr(
        file_restore_module, "_fast_alignment_score_from_bitplane", lambda plane: 1 if plane[0, 0] == 2 else None
    )
    monkeypatch.setattr(file_restore_module, "_decode_rs_rows", lambda plane: plane)
    monkeypatch.setattr(file_restore_module, "_fast_frame_block_numbers_from_rows", lambda rows: (3, 4, 5))

    result = file_restore_module._retry_fast_field_alignment(
        object(),
        100,
        (0, 0, 8, 8),
        np.zeros((8, 8)),
        top_shift=0,
        prepared_indices=(np.array([0]), np.array([0])),
    )

    assert result is not None
    assert result[1:] == ((3, 4, 5), 2)
    assert sampled == [2]


def test_restore_fast_filesystem_backup_logs_corrected_chunk_details_when_log_errors_enabled(
    monkeypatch, tmp_path, capsys
):
    result = SimpleNamespace(
        first_data_frame=300,
        anchor_xs=(10, 20, 30, 40),
        header=SimpleNamespace(
            to_analysis_bbox=lambda: (49, 13, 753, 557),
            parsed=SimpleNamespace(name="FAST"),
        ),
        data_decode=SimpleNamespace(
            anchor_xs=(49, 225, 401, 577),
            to_analysis_bbox=lambda: (50, 14, 754, 558),
        ),
    )

    class FakeSource:
        def __init__(self):
            self.sync_anchor_xs = None

        def set_sync_anchor_xs(self, anchor_xs):
            self.sync_anchor_xs = anchor_xs

        def load_gray(self, frame_number: int):
            return np.zeros((10, 10), dtype=np.uint8)

    source = FakeSource()

    monkeypatch.setattr("vbsdecode.file_restore._build_sync_cache", lambda src: ([300], {300: 0}, {}))
    monkeypatch.setattr("vbsdecode.file_restore._split_fast_content_segment", lambda *args, **kwargs: (300, 300, None))
    tree_chunk = _dir_record("/", dir_count=0, file_count=0)

    monkeypatch.setattr(
        "vbsdecode.file_restore._decode_fast_chunk",
        lambda src, segment_start, segment_end, bbox, **kwargs: SimpleNamespace(
            header=SimpleNamespace(frame_number=300, offset=0, length=len(tree_chunk), row_offset=0),
            data_start_frame=300,
            end_frame=300,
            corrected_errors=3,
            bbox=None,
            frame_reports=(),
            payload=tree_chunk,
        ),
    )
    monkeypatch.setattr(
        "vbsdecode.file_restore._finalize_file_backup_restore",
        _summary_from_finalize_options,
    )

    restore_fast_filesystem_backup(
        source,
        result,
        tmp_path / "out",
        verbose=False,
        log_errors=True,
        start_time=0.0,
        show_timestamps=False,
    )

    output = capsys.readouterr().out
    assert "FAST chunk header:" in output
    assert "corrected=3" in output


def test_restore_fast_filesystem_backup_returns_interrupted_partial_summary_when_chunk_decode_fails(
    monkeypatch, tmp_path
):
    result = SimpleNamespace(
        first_data_frame=300,
        anchor_xs=(10, 20, 30, 40),
        header=SimpleNamespace(
            to_analysis_bbox=lambda: (49, 13, 753, 557),
            parsed=SimpleNamespace(name="FAST"),
        ),
        data_decode=SimpleNamespace(
            anchor_xs=(49, 225, 401, 577),
            to_analysis_bbox=lambda: (50, 14, 754, 558),
        ),
    )

    class FakeSource:
        def __init__(self):
            self.sync_anchor_xs = None

        def set_sync_anchor_xs(self, anchor_xs):
            self.sync_anchor_xs = anchor_xs

        def load_gray(self, frame_number: int):
            return np.zeros((10, 10), dtype=np.uint8)

    tree_chunk = _dir_record("/", dir_count=0, file_count=1) + _file_record("data.bin", size=4)
    source = FakeSource()

    monkeypatch.setattr(
        "vbsdecode.file_restore._build_sync_cache",
        lambda src: ([300, 301, 900, 901, 1600], {300: 0, 301: 1, 900: 2, 901: 3, 1600: 4}, {}),
    )
    split_results = iter(((300, 301, 900), (900, 901, 1600)))
    monkeypatch.setattr(
        "vbsdecode.file_restore._split_fast_content_segment", lambda *args, **kwargs: next(split_results)
    )
    decode_results = iter(
        (
            SimpleNamespace(
                header=SimpleNamespace(frame_number=300, offset=0, length=len(tree_chunk), row_offset=0),
                data_start_frame=300,
                end_frame=301,
                corrected_errors=0,
                bbox=None,
                frame_reports=(),
                payload=tree_chunk,
            ),
            ValueError("could not recover FAST RS blocks: missing 471"),
        )
    )

    def fake_decode_fast_chunk(*args, **kwargs):
        result_value = next(decode_results)
        if isinstance(result_value, Exception):
            raise result_value
        return result_value

    monkeypatch.setattr("vbsdecode.file_restore._decode_fast_chunk", fake_decode_fast_chunk)
    monkeypatch.setattr(
        "vbsdecode.file_restore._finalize_file_backup_restore",
        _summary_from_finalize_options,
    )

    summary = restore_fast_filesystem_backup(
        source,
        result,
        tmp_path / "out",
        verbose=False,
        start_time=0.0,
        show_timestamps=False,
    )

    assert summary.interrupted is True
    # No ERRORSYNC: the undecodable segment is rescanned, it may end right before the next backup's header.
    assert summary.resume_frame == 900
    assert summary.last_frame == 301
    assert summary.total_bytes == 0
    assert summary.expected_total_bytes == 4


def test_restore_fast_compressed_filesystem_backup_includes_timestamps_for_tree_and_chunk_messages(
    monkeypatch, tmp_path, capsys
):
    result = SimpleNamespace(
        first_data_frame=285,
        anchor_xs=(10, 20, 30, 40),
        header=SimpleNamespace(
            to_analysis_bbox=lambda: (49, 13, 753, 557), parsed=SimpleNamespace(name="Workbench:Classes/")
        ),
        data_decode=SimpleNamespace(anchor_xs=(49, 225, 401, 577), to_analysis_bbox=lambda: (50, 14, 754, 558)),
    )

    class FakeSource:
        def __init__(self):
            self.sync_anchor_xs = None

        def set_sync_anchor_xs(self, anchor_xs):
            self.sync_anchor_xs = anchor_xs

        def load_gray(self, frame_number: int):
            return np.zeros((10, 10), dtype=np.uint8)

        def display_frame_id(self, frame_number: int) -> str:
            return str(frame_number)

        def video_time_seconds(self, frame_number: int) -> float:
            return frame_number / 25.0

    source = FakeSource()
    tree_chunk = _dir_record("Workbench:Classes/", dir_count=0, file_count=1) + _file_record("data.bin", size=8)
    decode_results = iter(
        (
            SimpleNamespace(
                header=SimpleNamespace(frame_number=285, offset=0, length=len(tree_chunk), row_offset=0),
                data_start_frame=285,
                end_frame=630,
                corrected_errors=0,
                bbox=None,
                frame_reports=(),
                payload=tree_chunk,
            ),
            SimpleNamespace(
                header=SimpleNamespace(frame_number=901, offset=4_000_000, length=4, row_offset=0),
                data_start_frame=901,
                end_frame=1246,
                corrected_errors=0,
                bbox=None,
                frame_reports=(),
                payload=(4).to_bytes(4, "big", signed=True) + b"test",
            ),
            SimpleNamespace(
                header=SimpleNamespace(frame_number=1300, offset=4_000_004, length=4, row_offset=0),
                data_start_frame=1300,
                end_frame=1645,
                corrected_errors=2,
                bbox=None,
                frame_reports=(),
                payload=(4).to_bytes(4, "big", signed=True) + b"data",
            ),
        )
    )

    frames = [285, 630, 901, 1246, 1300, 1645]
    monkeypatch.setattr(
        "vbsdecode.file_restore._build_sync_cache",
        lambda src: (frames, {frame: index for index, frame in enumerate(frames)}, {}),
    )
    split_results = iter(((285, 630, 901), (901, 1246, 1300), (1300, 1645, None)))
    monkeypatch.setattr(
        "vbsdecode.file_restore._split_fast_content_segment", lambda *args, **kwargs: next(split_results)
    )
    monkeypatch.setattr("vbsdecode.file_restore._decode_fast_chunk", lambda *args, **kwargs: next(decode_results))
    monkeypatch.setattr(
        "vbsdecode.file_restore._finalize_file_backup_restore",
        _summary_from_finalize_options,
    )

    restore_fast_compressed_filesystem_backup(
        source,
        result,
        tmp_path / "out",
        verbose=False,
        start_time=0.0,
        show_timestamps=True,
    )

    output = capsys.readouterr().out
    assert "[285, 00:11.400s] Decoding FASTCOMPR chunk" in output
    assert "[630, 00:25.200s] File backup tree decoded!" in output
    assert "[901, 00:36.040s] Decoding data chunks..." in output
    assert "[901, 00:36.040s] Decoding chunk #1 (frames 901-1246)..." in output
    assert "[1246, 00:49.840s] Chunk #1 decoded [0 RS corrections], backup 50% complete." in output
    assert "Decoding chunk #2 (frames 1300-1645)..." in output
    assert "Chunk #2 decoded [2 RS corrections], backup 100% complete." in output
    assert output.count("Decoding data chunks...") == 1


def test_split_fast_content_segment_falls_back_to_exact_scan_for_long_segment(monkeypatch):
    frame_numbers = list(range(650, 1210))
    frame_index = {frame: index for index, frame in enumerate(frame_numbers)}
    sync_frames = set(range(996, 1002)) | set(range(1201, 1209))

    monkeypatch.setattr(
        "vbsdecode.file_restore._is_sync_frame",
        lambda source, frame_number, cache: frame_number in sync_frames,
    )

    segment_start, segment_end, segment_next = _split_fast_content_segment(
        source=SimpleNamespace(),
        frame_numbers=frame_numbers,
        frame_index=frame_index,
        sync_cache={},
        start_frame=650,
    )

    assert (segment_start, segment_end, segment_next) == (650, 995, 1002)


def test_fast_chunk_header_top_shift_moves_nearest_marker_onto_header_row():
    assert _fast_chunk_header_top_shift(RS_CHUNK_HEADER_ROW) == 0
    # The preamble repeats the marker every 8 rows: a first marker at row 0 is the row-8 copy seen
    # through a bbox one row (2 source pixels) too high, not a bbox seven rows too low.
    assert _fast_chunk_header_top_shift(0) == 2
    assert _fast_chunk_header_top_shift(2) == 6
    assert _fast_chunk_header_top_shift(3) == -8
    assert _fast_chunk_header_top_shift(5) == -4


def _two_directory_tree():
    return parse_tree_chunks(
        (
            _dir_record("Disk:", dir_count=2, file_count=0)
            + _dir_record("A", dir_count=0, file_count=1)
            + _file_record("one.bin", size=4)
            + _dir_record("B", dir_count=0, file_count=1)
            + _file_record("two.bin", size=4),
        )
    )


def _finalize_options(tree, output_path, payload: bytes, **overrides) -> _FileBackupRestoreFinalizeOptions:
    fields = {
        "source": None,
        "tree": tree,
        "output_path": output_path,
        "payload": payload,
        "total_bytes": len(payload),
        "restore_message": "Restoring files from decoded payload...",
        "summary_metric_label": "Errors:",
        "summary_metric_value": 0,
        "first_data_frame": 100,
        "last_frame": 120,
        "label": "Demo",
        "start_time": 0.0,
        "restore_started": 0.0,
        "show_timestamps": False,
    }
    fields.update(overrides)
    return _FileBackupRestoreFinalizeOptions(**fields)


def test_finalize_standard_backup_quality_includes_checksum_errors(tmp_path, capsys):
    summary = _finalize_file_backup_restore(
        _finalize_options(
            _two_directory_tree(),
            tmp_path / "out",
            b"onextwox",
            summary_metric_value=1,
            dump_chunks=(
                SimpleNamespace(
                    prefix_blocks=100,
                    checksum_blocks=99,
                    section="payload",
                    payload_bytes=6400,
                    bad_block_numbers=(0,),
                    repairs=(),
                ),
            ),
        )
    )

    assert summary.quality_score_bp == 9900
    assert summary.recovery_score_bp == 10000
    assert summary.uncorrected_errors == 1
    assert summary.damaged_files == ("Disk:/A/one.bin", "Disk:/B/two.bin")
    output = capsys.readouterr().out
    assert "100% OK" not in output
    assert "checksum error(s)" in output
    assert "Backup Quality:       99%" in output


def test_finalize_standard_quality_separates_slot_reads_from_recovery(tmp_path, capsys):
    frame = file_restore_module.VbsFileFrameReport(
        frame_number=100,
        chunk_index=0,
        section="payload",
        bbox=(0, 0, 8, 8),
        row_offset=0,
        slot_statuses=("ok",) * 199 + ("bad",) + ("none",) * 20,
    )
    summary = _finalize_file_backup_restore(
        _finalize_options(
            _two_directory_tree(),
            tmp_path / "out",
            b"onextwox",
            dump_frames=(frame,),
        )
    )

    assert summary.quality_score_bp == summary.recovery_score_bp == 10000
    assert summary.uncorrected_errors == 0
    assert "Backup Quality:       99%" in capsys.readouterr().out


def test_payload_errors_follow_file_and_chunk_boundaries():
    file_stats = {"good.bin": (64, 64), "bad.bin": (64, 64), "empty": (0, 0), "partial.bin": (32, 64)}
    chunks = (
        SimpleNamespace(section="tree", payload_bytes=64, bad_block_numbers=(0,)),
        SimpleNamespace(section="payload", payload_bytes=128, bad_block_numbers=(1,)),
        SimpleNamespace(section="payload", payload_bytes=128, bad_block_numbers=(0, 1)),
    )

    assert _file_payload_error_counts(file_stats, chunks) == {"bad.bin": 1, "partial.bin": 1}


def test_fast_rs_corrections_are_not_uncorrected_file_errors(tmp_path, capsys):
    summary = _finalize_file_backup_restore(
        _finalize_options(
            _two_directory_tree(),
            tmp_path / "out",
            b"onextwox",
            summary_metric_label="RS corrections:",
            summary_metric_value=1,
            rs_chunk_count=1,
        )
    )

    assert summary.uncorrected_errors == 0
    assert summary.damaged_files == ()
    assert "checksum error(s)" not in capsys.readouterr().out


def test_finalize_file_backup_restore_counts_recovered_directories_and_files(tmp_path, capsys):
    summary = _finalize_file_backup_restore(_finalize_options(_two_directory_tree(), tmp_path / "out", b"onextwox"))

    output = capsys.readouterr().out
    # The root ("Disk:") is the output directory itself, not a restored directory.
    assert "Directories restored: 2/2" in output
    assert "Files restored:       2/2" in output
    assert "  Errors:               0" in output
    assert (summary.recovered_directory_count, summary.directory_count) == (2, 2)
    assert (summary.recovered_file_count, summary.file_count) == (2, 2)
    assert summary.output_path == tmp_path / "out"


def test_finalize_interrupted_file_backup_restore_tags_output_dir_and_counts_partial_tree(tmp_path, capsys):
    summary = _finalize_file_backup_restore(
        _finalize_options(
            _two_directory_tree(),
            tmp_path / "005 - Demo",
            b"onex",
            expected_total_bytes=8,
            allow_partial=True,
            interrupted=True,
        )
    )

    output = capsys.readouterr().out
    tagged_dir = tmp_path / "005 - Demo [interrupted]"
    assert summary.output_path == tagged_dir
    assert (tagged_dir / "A" / "one.bin").read_bytes() == b"onex"
    assert not (tmp_path / "005 - Demo").exists()
    assert "File backup interrupted; Demo" in output
    assert "File backup end marker" not in output
    assert "Directories restored: 1/2" in output
    assert "Files restored:       1/2" in output
    assert f"Restored to {tagged_dir}" in output
    assert (summary.recovered_directory_count, summary.recovered_file_count) == (1, 1)


def test_restore_table_keeps_full_relative_paths_under_slash_root(capsys):
    tree = parse_tree_chunks(
        (
            _dir_record("/", dir_count=1, file_count=0)
            + _dir_record("PICTURES", dir_count=0, file_count=1)
            + _file_record("Boris1", size=4),
        )
    )

    _print_restore_table(tree, {"PICTURES/Boris1": (4, 4)})

    output = capsys.readouterr().out
    assert " PICTURES/Boris1 " in output
    assert "ICTURES/Boris1" not in output.replace("PICTURES/Boris1", "")


def test_standard_payload_decode_stops_splitting_segments_once_payload_is_complete(monkeypatch, capsys):
    pulled: list[int] = []

    def segments():
        for start in (100, 200, 300):
            pulled.append(start)
            yield (start, start + 50, start + 100, None)

    alignment = MemoryChunkAlignment(
        bbox=(0, 0, 10, 10), row_offset=0, prefix_blocks=0, present_blocks=0, checksum_blocks=0
    )
    monkeypatch.setattr(
        "vbsdecode.file_restore._decode_standard_payload_chunk",
        lambda request, **kwargs: (_fake_memory_chunk(data=b"x" * 4, prefix_blocks=1, checksum_blocks=1), alignment),
    )

    result = _decode_standard_payload_segments(
        _StandardPayloadDecodeRequest(
            source=None,
            payload_segments=segments(),
            payload_alignment=alignment,
            initial_bbox=(0, 0, 10, 10),
            header_row_offset=0,
            total_bytes=8,
            start_time=0.0,
            show_timestamps=False,
            show_wall_time=False,
            verbose=False,
            log_errors=False,
        ),
        initial_error_count=0,
        initial_payload_last_frame=90,
        initial_next_start=100,
        initial_resume_frame=100,
        initial_interrupted=False,
        initial_interrupted_frame=None,
    )

    assert pulled == [100, 200]
    assert bytes(result.payload_bytes) == b"x" * 8
    assert result.resume_frame == 300
    assert "Chunk #2 decoded" in capsys.readouterr().out


def test_standard_payload_decode_preserves_partial_data_after_chunk_error(monkeypatch, capsys):
    alignment = MemoryChunkAlignment(
        bbox=(0, 0, 10, 10), row_offset=0, prefix_blocks=0, present_blocks=0, checksum_blocks=0
    )

    def decode_chunk(request, **kwargs):
        if kwargs["segment_start"] == 200:
            raise ValueError("could not decode file payload chunk at frames 200-250")
        return _fake_memory_chunk(data=b"abcd", prefix_blocks=16, checksum_blocks=16), alignment

    monkeypatch.setattr("vbsdecode.file_restore._decode_standard_payload_chunk", decode_chunk)
    result = _decode_standard_payload_segments(
        _StandardPayloadDecodeRequest(
            source=None,
            payload_segments=iter(((100, 150, 200, None), (200, 250, 300, None))),
            payload_alignment=alignment,
            initial_bbox=(0, 0, 10, 10),
            header_row_offset=0,
            total_bytes=8,
            start_time=0.0,
            show_timestamps=False,
            show_wall_time=False,
            verbose=False,
            log_errors=False,
        ),
        initial_error_count=0,
        initial_payload_last_frame=90,
        initial_next_start=100,
        initial_resume_frame=100,
        initial_interrupted=False,
        initial_interrupted_frame=None,
    )

    assert bytes(result.payload_bytes) == b"abcd"
    assert len(result.chunks) == 1
    assert result.interrupted is True
    assert result.interrupted_frame == 200
    assert result.resume_frame == 200
    assert result.cancel_notice is None
    assert "could not decode file payload chunk" in capsys.readouterr().out
