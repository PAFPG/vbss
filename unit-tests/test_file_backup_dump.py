from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from vbsdecode import cli
from vbsdecode._cli_merge_dir import _index_merge_dir_vbss_paths
from vbsdecode._file_backup_dump import build_file_backup_dump, fast_rs_section_rows, file_backup_dump_path
from vbsdecode._file_sampling import FileSamplingJitter, _jitter_geometries, sample_file_frame_jitter
from vbsdecode._vbs_file_dump import (
    FILE_SECTION_PAYLOAD,
    FILE_SECTION_TREE,
    VbsFileBlockRepair,
    VbsFileChunkReport,
    VbsFileDump,
    VbsFileFrameReport,
    VbsFileSlotSample,
    file_dump_to_dict,
    file_frame_effective_blocks,
    is_vbs_file_dump,
    load_any_vbs_dump,
    load_vbs_file_dump,
    vbs_dump_format,
    write_vbs_file_dump,
)
from vbsdecode.block_decode import DecodedBlock, MatchResult, decode_frame_blocks
from vbsdecode.constants import HEADERSYNC0, TRACKSYNC
from vbsdecode.file_restore import (
    DecodedMemoryChunk,
    FastChunkDecodeResult,
    FastChunkHeader,
    FileBackupDecodeSummary,
    MemoryChunkAlignment,
    _collect_memory_chunk_blocks,
    _decode_chunk_with_alignment,
    _fast_chunk_dump_reports,
    _memory_chunk_dump_reports,
    _store_fast_frame_payloads,
    find_memory_chunk_alignment,
)
from vbsdecode.gui import VbsInspector
from vbsdecode.gui_types import RS_SYNC_MID
from vbsdecode.png_input import FrameSource
from vbsdecode.vbs_dump import VbsDiskDump, load_vbs_dump, write_vbs_dump


def _block(block_nr: int, *, checksum_ok: bool = True) -> DecodedBlock:
    checksum = block_nr & 0xFF if checksum_ok else ((block_nr + 1) & 0xFF)
    return DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 0),
        checksum=MatchResult(checksum, 0),
        block_high=MatchResult((block_nr >> 8) & 0xFF, 0),
        block_low=MatchResult(block_nr & 0xFF, 0),
        data=b"\x00" * 64,
        data_distances=(0,) * 64,
    )


def _standard_frame(frame_number: int, statuses: tuple[str, ...]) -> VbsFileFrameReport:
    blocks = tuple(_block(index, checksum_ok=status == "ok") for index, status in enumerate(statuses))
    return VbsFileFrameReport(
        frame_number=frame_number,
        chunk_index=0,
        section=FILE_SECTION_PAYLOAD,
        bbox=(10, 20, 710, 564),
        row_offset=0,
        slot_blocks=blocks,
        slot_statuses=statuses,
    )


def _file_dump(frames: tuple[VbsFileFrameReport, ...], *, type_code: int = 1) -> VbsFileDump:
    return VbsFileDump(
        label="Work",
        source_path="tape.avi",
        backup_type_code=type_code,
        backup_type_name="FileSystem Standard" if type_code == 1 else "FileSystem FAST",
        first_data_frame=frames[0].frame_number,
        last_frame=frames[-1].frame_number,
        invocation={"scan": "i"},
        video_geometry={"data_decode_bbox": [10, 20, 710, 564], "anchor_xs": [10, 185, 360, 535]},
        chunks=(
            VbsFileChunkReport(
                index=0,
                section=FILE_SECTION_PAYLOAD,
                start_frame=frames[0].frame_number,
                end_frame=frames[-1].frame_number,
                bbox=(10, 20, 710, 564),
                row_offset=0,
                present_blocks=2,
                prefix_blocks=2,
                checksum_blocks=1,
                payload_bytes=128,
                bad_block_numbers=(1,),
            ),
        ),
        frames=frames,
        file_count=1,
        total_bytes=128,
        quality_score_bp=5000,
        recovery_score_bp=10000,
        uncorrected_errors=1,
        damaged_files=("data.bin",),
        tracksync_frames=(99,),
    )


def test_file_dump_round_trip_and_format_detection(tmp_path: Path) -> None:
    dump = _file_dump((_standard_frame(100, ("ok", "bad", "none")),))
    path = tmp_path / "005 - Work.vbss"
    write_vbs_file_dump(path, dump)

    loaded = load_vbs_file_dump(path)

    # Block data_distances are not serialized (same as floppy dumps), so compare the serialized form.
    assert file_dump_to_dict(loaded) == file_dump_to_dict(dump)
    assert loaded.frames[0].slot_statuses == ("ok", "bad", "none")
    assert loaded.chunks[0].bad_block_numbers == (1,)
    assert (loaded.quality_score_bp, loaded.recovery_score_bp, loaded.uncorrected_errors) == (5000, 10000, 1)
    assert loaded.damaged_files == ("data.bin",)
    assert loaded.tracksync_frames == (99,)
    assert vbs_dump_format(path) == "vbsdecode-file-dump"
    assert is_vbs_file_dump(path)
    assert isinstance(load_any_vbs_dump(path), VbsFileDump)
    with pytest.raises(ValueError, match="FileSystem backup dump"):
        load_vbs_dump(path)


def test_file_dump_preserves_raw_and_repaired_headers(tmp_path):
    frame = _standard_frame(100, ("ok", "ok"))
    corrected = frame.slot_blocks[1]
    damaged = replace(corrected, header_sync=MatchResult(0x3FF, 9))
    frame = replace(
        frame,
        slot_blocks=(frame.slot_blocks[0], damaged),
        header_repairs=(VbsFileBlockRepair(corrected, ("sync",), ((100, 1),)),),
    )
    path = tmp_path / "header-repair.vbss"
    write_vbs_file_dump(path, _file_dump((frame,)))

    restored = load_vbs_file_dump(path).frames[0]

    assert restored.slot_blocks[1].header_sync.value == 0x3FF
    assert file_frame_effective_blocks(restored)[1].normalized_header_is_expected
    assert restored.header_repairs[0].source_slots == ((100, 1),)
    assert restored.header_repairs[0].methods == ("sync",)
    infos = VbsInspector._slot_infos_from_file_frame(restored, is_fast=False)
    assert infos[1].decoded_block.normalized_header_is_expected
    assert infos[1].block_nr == corrected.normalized_block_number


def test_file_dump_keeps_jitter_sample_geometry_and_original_read(tmp_path):
    frame = _standard_frame(100, ("ok", "bad"))
    sample = VbsFileSlotSample(1, _block(1), (11, 21, 711, 565), 2, (11, 186, 361, 536))
    frame = replace(frame, jitter_samples=(sample,), slot_statuses=("ok", "ok"))
    path = tmp_path / "jitter.vbss"
    write_vbs_file_dump(path, _file_dump((frame,)))

    restored = load_vbs_file_dump(path).frames[0]

    assert not restored.slot_blocks[1].normalized_checksum_matches
    assert file_frame_effective_blocks(restored)[1].normalized_checksum_matches
    assert restored.jitter_samples[0].bbox == sample.bbox
    assert restored.jitter_samples[0].row_offset == 2
    assert restored.jitter_samples[0].anchor_xs == sample.anchor_xs
    assert VbsInspector._slot_infos_from_file_frame(restored, is_fast=False)[1].status == "ok"


@pytest.mark.parametrize("axis", ("row", "vertical", "horizontal"))
def test_standard_jitter_samples_only_bad_slots_with_correct_geometry(monkeypatch, axis):
    frame = VbsFileFrameReport(
        100,
        0,
        "payload",
        (5, 5, 49, 277),
        0,
        slot_blocks=(_block(0, checksum_ok=False), *(_block(number) for number in range(1, 16))),
    )
    options = FileSamplingJitter(int(axis == "row"), int(axis == "vertical"), int(axis == "horizontal"))
    calls = []

    def build(frame_number, gray, bbox, **kwargs):
        calls.append((bbox, kwargs))
        return SimpleNamespace(bbox=bbox)

    def decode(loaded, *, row_offset, slot_indices):
        assert slot_indices == (0,)
        good = {"row": row_offset == 1, "vertical": loaded.bbox[1] == 6, "horizontal": loaded.bbox[0] == 6}[axis]
        return (_block(0, checksum_ok=good),)

    monkeypatch.setattr("vbsdecode._file_sampling.decode_frame_blocks", decode)
    source = SimpleNamespace(
        build_loaded_frame=build,
        sync_anchor_xs=(5, 16, 27, 38),
        supports_time_range=True,
        tbc_enabled=True,
    )
    samples = sample_file_frame_jitter(
        source,
        frame,
        np.zeros((300, 60), dtype=np.uint8),
        options,
        max_block_number=4095,
    )

    assert len(samples) == 1
    assert samples[0].slot_index == 0
    assert samples[0].block.normalized_checksum_matches
    assert all(kwargs["tbc"] and kwargs["already_binary"] for _bbox, kwargs in calls)
    assert samples[0].anchor_xs == ((6, 17, 28, 39) if axis == "horizontal" else (5, 16, 27, 38))
    assert frame.slot_blocks[0].normalized_checksum_matches is False


def test_comparison_uses_stored_jitter_geometry(tmp_path, monkeypatch):
    frame = _standard_frame(100, ("ok", "bad"))
    sample = VbsFileSlotSample(1, _block(1), (11, 21, 711, 565), 2, (11, 186, 361, 536))
    frame = replace(frame, jitter_samples=(sample,), slot_statuses=("ok", "ok"))
    path = tmp_path / "jitter.vbss"
    write_vbs_file_dump(path, _file_dump((frame,)))
    source = _Source([100])
    calls = []
    source.load_gray = lambda frame: np.zeros((576, 720), dtype=np.uint8)
    source.build_loaded_frame = lambda frame, gray, bbox, **kwargs: calls.append((bbox, kwargs))
    gray = np.repeat(np.arange(576, dtype=np.uint16)[:, None], 720, axis=1).astype(np.uint8)
    monkeypatch.setattr("vbsdecode.gui_inspector.raw_display_gray", lambda *args: gray)
    monkeypatch.setattr(
        "vbsdecode.gui_inspector.extract_raw_blocks",
        lambda loaded, count, phase: tuple(np.full((17, 44), phase, dtype=np.uint8) for _slot in range(count)),
    )
    inspector = VbsInspector(source, (10, 20, 710, 564), initial_frame=100, vbss_path=path)

    entries = inspector._comparison_entries_for_frame(100, None, 100, inspector._cached_frame_payload(100), {1})

    assert len(entries) == 1
    assert entries[0]["geometry"].bbox == sample.bbox
    assert entries[0]["geometry"].row_offset == 2
    assert entries[0]["image"].getpixel((0, 0)) == 59
    assert entries[0]["raw_block"][0, 0] == 2
    assert "[jitter]" in entries[0]["label"]
    assert calls[0][1]["anchor_xs"] == sample.anchor_xs


@pytest.mark.parametrize("phase,expected", ((0, (1, 2)), (16, (14, 15))))
@pytest.mark.parametrize("radius", (2, 1_000_000_000))
def test_jitter_geometry_respects_frame_bounds_and_phase_limits(phase, expected, radius):
    frame = VbsFileFrameReport(100, 0, "payload", (0, 0, 44, 272), phase)
    variants = list(_jitter_geometries(frame, (272, 44), FileSamplingJitter(2, radius, radius)))
    assert variants == [((0, 0, 44, 272), 0, expected)]
    with pytest.raises(ValueError, match="non-negative"):
        FileSamplingJitter(y0_jitter=-1)


@pytest.mark.parametrize("kind", ("disabled", "good", "sync"))
def test_standard_jitter_skips_disabled_good_and_sync_frames(kind):
    blocks = tuple(_block(number, checksum_ok=kind != "disabled") for number in range(16))
    if kind == "sync":
        blocks = tuple(replace(block, header_sync=MatchResult(TRACKSYNC, 0)) for block in blocks)
    frame = VbsFileFrameReport(100, 0, "payload", (0, 0, 44, 272), 0, slot_blocks=blocks)
    source = SimpleNamespace(build_loaded_frame=lambda *args, **kwargs: pytest.fail("unexpected resampling"))
    options = FileSamplingJitter() if kind == "disabled" else FileSamplingJitter(1, 1, 1)
    assert sample_file_frame_jitter(source, frame, np.zeros((272, 44)), options, max_block_number=4095) == ()


def test_standard_jitter_rejects_conflicting_valid_payloads(monkeypatch):
    frame = VbsFileFrameReport(
        100,
        0,
        "payload",
        (5, 5, 49, 277),
        0,
        slot_blocks=(_block(0, checksum_ok=False), *(_block(number) for number in range(1, 16))),
    )
    alternate = replace(_block(0), data=b"\x01" * 64, checksum=MatchResult(64, 0))
    source = SimpleNamespace(build_loaded_frame=lambda frame, gray, bbox, **kwargs: SimpleNamespace(bbox=bbox))
    monkeypatch.setattr(
        "vbsdecode._file_sampling.decode_frame_blocks",
        lambda loaded, **kwargs: (_block(0) if loaded.bbox[0] == 6 else alternate,),
    )

    assert (
        sample_file_frame_jitter(
            source,
            frame,
            np.zeros((300, 60)),
            FileSamplingJitter(col_jitter=1),
            max_block_number=4095,
        )
        == ()
    )


def test_standard_jitter_can_read_a_missing_last_slot(monkeypatch):
    frame = VbsFileFrameReport(
        100,
        0,
        "payload",
        (0, 0, 44, 272),
        1,
        slot_blocks=tuple(_block(number) for number in range(15)),
    )
    source = SimpleNamespace(build_loaded_frame=lambda *args, **kwargs: None)
    monkeypatch.setattr(
        "vbsdecode._file_sampling.decode_frame_blocks",
        lambda loaded, row_offset, slot_indices: (_block(15),) if row_offset == 0 else (),
    )
    samples = sample_file_frame_jitter(
        source,
        frame,
        np.zeros((272, 44)),
        FileSamplingJitter(row_jitter=1),
        max_block_number=4095,
    )
    assert len(samples) == 1
    assert samples[0].slot_index == 15
    assert len(file_frame_effective_blocks(replace(frame, jitter_samples=samples))) == 16
    assert len(frame.slot_blocks) == 15


def test_standard_jitter_recovers_recorded_slot(monkeypatch):
    directory = Path(__file__).parent / "fixtures/block-repair"
    observations_path = directory / "observations.json"
    if not observations_path.is_file():
        pytest.skip("recorded block-repair observations are not available")
    cases = json.loads(observations_path.read_text(encoding="utf-8"))
    case = next(case for case in cases if case["kind"] == "standard-jitter")
    if not (directory / case["image"]).is_file():
        pytest.skip("recorded standard-jitter frame is not available")
    monkeypatch.setattr("vbsdecode.block_decode._ACTIVE_CHECKSUM_MODE", case["checksum_mode"])
    with Image.open(directory / case["image"]) as image:
        gray = np.array(image)

    class Source(FrameSource):
        supports_time_range = True

    source = Source()
    source.set_sync_anchor_xs(tuple(case["anchor_xs"]))
    loaded = source.build_loaded_frame(
        case["frame"],
        gray,
        tuple(case["bbox"]),
        anchor_xs=source.sync_anchor_xs,
        already_binary=True,
    )
    blocks = decode_frame_blocks(loaded, row_offset=case["row_offset"])
    original = blocks[case["slot"]]
    assert not (
        original.normalized_header_is_expected
        and original.normalized_checksum_matches
        and 0 <= original.normalized_block_number <= 4095
    )
    frame = VbsFileFrameReport(
        case["frame"],
        0,
        "payload",
        tuple(case["bbox"]),
        case["row_offset"],
        slot_blocks=blocks,
    )

    samples = sample_file_frame_jitter(source, frame, gray, FileSamplingJitter(1, 1, 1), max_block_number=4095)

    recovered = next(sample for sample in samples if sample.slot_index == case["slot"])
    assert recovered.block.normalized_block_number == case["block_number"]
    assert recovered.block.normalized_data == bytes.fromhex(case["expected_payload"])
    assert recovered.block.normalized_checksum_matches


def test_floppy_dump_is_not_a_file_dump(tmp_path: Path) -> None:
    path = tmp_path / "001 - Disk.vbss"
    write_vbs_dump(
        path,
        VbsDiskDump(
            label="Disk",
            source_path="tape.avi",
            first_data_frame=None,
            detected_vbs_version="unknown",
            invocation=None,
            tracks=(),
        ),
    )

    assert vbs_dump_format(path) == "vbsdecode-disk-dump"
    assert not is_vbs_file_dump(path)
    assert isinstance(load_any_vbs_dump(path), VbsDiskDump)


def test_collect_memory_chunk_blocks_reports_restore_verdict_per_slot() -> None:
    best_blocks: dict[int, tuple[tuple[int, int, int, float, float], bytes]] = {}
    unexpected = DecodedBlock(
        header_sync=MatchResult(0x3FF, 0),
        checksum=MatchResult(0, 0),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(7, 0),
        data=b"\x00" * 64,
        data_distances=(0,) * 64,
    )

    statuses = _collect_memory_chunk_blocks((_block(3), _block(4, checksum_ok=False), unexpected), best_blocks)

    assert statuses == ("ok", "bad", "none")
    assert sorted(best_blocks) == [3, 4]


@pytest.mark.parametrize("repaired", (False, True))
def test_chunk_checksums_only_count_selected_contiguous_payload(monkeypatch, repaired):
    blocks = (_block(0, checksum_ok=False), _block(2))
    if repaired:
        blocks += (_block(0),)
    monkeypatch.setattr("vbsdecode.file_restore.decode_frame_blocks", lambda *args, **kwargs: blocks)
    source = SimpleNamespace(load_frame=lambda *args, **kwargs: None)
    alignment = MemoryChunkAlignment((0, 0, 8, 8), 0, 0, 0, 0)

    chunk = _decode_chunk_with_alignment(source, 10, 10, alignment)

    assert chunk.prefix_blocks == 1
    assert chunk.present_blocks == 2
    assert chunk.checksum_blocks == int(repaired)
    assert chunk.bad_block_numbers == (() if repaired else (0,))


@pytest.mark.parametrize("alignment_search", (False, True))
def test_standard_sampling_uses_source_builder_and_tbc(monkeypatch, alignment_search):
    calls = []
    gray = np.zeros((32, 44), dtype=np.uint8)

    def build_loaded_frame(frame, image, bbox, **kwargs):
        calls.append((frame, image, kwargs))
        return None

    source = SimpleNamespace(
        load_gray=lambda frame: gray,
        label=lambda frame: str(frame),
        build_loaded_frame=build_loaded_frame,
        sync_anchor_xs=(0, 11, 22, 33),
        tbc_enabled=True,
        supports_time_range=True,
    )
    monkeypatch.setattr("vbsdecode.file_restore.decode_frame_blocks", lambda *args, **kwargs: (_block(0),))
    if alignment_search:
        find_memory_chunk_alignment(source, 10, 10, (0, 0, 44, 32), max_top_shift=0)
    else:
        _decode_chunk_with_alignment(source, 10, 10, MemoryChunkAlignment((0, 0, 44, 32), 0, 0, 0, 0))

    assert calls
    assert all(frame == 10 and image is gray for frame, image, _kwargs in calls)
    assert all(
        kwargs
        == {
            "anchor_xs": (0, 11, 22, 33),
            "already_binary": True,
            "tbc": True,
        }
        for _frame, _image, kwargs in calls
    )


def test_store_fast_frame_payloads_keeps_first_read_and_counts_new_blocks() -> None:
    payload_blocks: dict[int, bytes] = {5: b"old"}
    frame_blocks = ((4, b"top"), (5, b"mid"), (6, b"bottom"))

    assert _store_fast_frame_payloads(payload_blocks, frame_blocks, 5) == 2
    assert payload_blocks == {4: b"top", 5: b"old", 6: b"bottom"}


def test_dump_reports_assign_chunk_index_and_section() -> None:
    frame = VbsFileFrameReport(
        frame_number=10,
        chunk_index=-1,
        section="",
        bbox=(0, 0, 8, 8),
        row_offset=1,
        slot_statuses=("ok", "bad", "none", "bad"),
    )
    tree = DecodedMemoryChunk(
        start_frame=10,
        end_frame=11,
        bbox=(0, 0, 8, 8),
        row_offset=1,
        prefix_blocks=16,
        present_blocks=16,
        checksum_blocks=15,
        data=b"x" * 32,
        frame_reports=(frame,),
    )

    chunks, frames = _memory_chunk_dump_reports(((FILE_SECTION_TREE, tree),))

    assert chunks[0].section == FILE_SECTION_TREE
    assert (chunks[0].present_blocks, chunks[0].checksum_blocks, chunks[0].payload_bytes) == (16, 15, 32)
    assert (chunks[0].bad_slot_reads, chunks[0].missing_slot_reads) == (2, 1)
    assert (frames[0].chunk_index, frames[0].section) == (0, FILE_SECTION_TREE)

    fast_frame = VbsFileFrameReport(
        frame_number=20,
        chunk_index=-1,
        section="",
        bbox=(0, 2, 8, 10),
        row_offset=0,
        slot_statuses=("ok", "ok", "ok"),
        rs_block_numbers=(1, 2, 3),
        rs_new_blocks=3,
    )
    fast_chunk = FastChunkDecodeResult(
        header=FastChunkHeader(frame_number=19, offset=4_000_000, length=4, row_offset=7),
        data_start_frame=20,
        end_frame=30,
        corrected_errors=5,
        payload=b"data",
        bbox=(0, 2, 8, 10),
        frame_reports=(fast_frame,),
    )

    fast_chunks, fast_frames = _fast_chunk_dump_reports((fast_chunk,))

    assert fast_chunks[0].section == FILE_SECTION_PAYLOAD
    assert (fast_chunks[0].present_blocks, fast_chunks[0].corrected_errors) == (3, 5)
    assert fast_frames[0].section == FILE_SECTION_PAYLOAD


def test_build_file_backup_dump_keeps_restore_results_and_fast_rs_sections(tmp_path: Path) -> None:
    result = SimpleNamespace(
        header=SimpleNamespace(
            parsed=SimpleNamespace(type_code=5, type_name="FileSystem FAST", name="A1200 FAST"),
            to_analysis_bbox=lambda: (10, 20, 710, 564),
            row_offset=0,
        ),
        data_decode=SimpleNamespace(to_analysis_bbox=lambda: (12, 20, 712, 564), row_offset=2),
        anchor_xs=None,
    )
    summary = FileBackupDecodeSummary(
        output_path=tmp_path / "005 - A1200 FAST",
        label="A1200 FAST",
        first_data_frame=100,
        last_frame=200,
        resume_frame=None,
        directory_count=1,
        file_count=2,
        total_bytes=64,
        error_count=3,
        total_time=0.0,
        write_output_time=0.0,
        expected_total_bytes=128,
        interrupted=True,
    )

    dump = build_file_backup_dump(
        result=result, summary=summary, input_path=tmp_path / "tape.avi", invocation_options=None
    )

    assert (dump.backup_type_code, dump.first_data_frame, dump.last_frame) == (5, 100, 200)
    assert (dump.total_bytes, dump.expected_total_bytes, dump.interrupted) == (64, 128, True)
    assert dump.video_geometry["data_decode_bbox"] == [12, 20, 712, 564]
    assert dump.video_geometry["fast_rs_sections"] == fast_rs_section_rows()


def test_file_backup_dump_path_goes_to_vbss_dir_without_overwriting(tmp_path: Path) -> None:
    output_path = tmp_path / "005 - Work"
    first = file_backup_dump_path(output_path)
    first.parent.mkdir(parents=True)
    first.write_bytes(b"x")

    assert first == tmp_path / "vbss" / "005 - Work.vbss"
    assert file_backup_dump_path(output_path) == tmp_path / "vbss" / "005 - Work (1).vbss"


def test_vbss_inputs_skip_file_backup_dumps(tmp_path: Path, capsys) -> None:
    file_dump_path = tmp_path / "005 - Work.vbss"
    write_vbs_file_dump(file_dump_path, _file_dump((_standard_frame(100, ("ok",)),)))
    parser = cli._build_arg_parser()
    args = parser.parse_args([str(file_dump_path)])

    resolved = cli._resolve_vbss_merge_inputs(args, parser, [file_dump_path], None)

    assert resolved == ()
    assert "Skipping FileSystem backup dump" in capsys.readouterr().err
    indexed, ignored = _index_merge_dir_vbss_paths(tmp_path)
    assert indexed == {}
    assert ignored == (file_dump_path.resolve(),)


class _Source:
    def __init__(self, frames: list[int]) -> None:
        self._frames = frames
        self.sync_anchor_xs = None

    def frame_numbers(self) -> list[int]:
        return list(self._frames)

    def load_gray(self, n: int) -> np.ndarray:
        return np.zeros((4, 4), dtype=np.uint8)

    def display_frame_id(self, n: int) -> str:
        return str(n)

    def video_time_seconds(self, n: int):
        return None


@pytest.mark.parametrize("file_backup", (False, True))
@pytest.mark.parametrize("preloaded", (False, True))
def test_inspector_reads_each_dump_once(tmp_path, monkeypatch, file_backup, preloaded):
    path = tmp_path / "cached.vbss"
    if file_backup:
        dump = _file_dump((_standard_frame(100, ("ok",)),))
        write_vbs_file_dump(path, dump)
    else:
        dump = VbsDiskDump("Disk", "tape.avi", 100, "1.0", {"scan": "i"}, (), video_geometry={"header_frame": 100})
        write_vbs_dump(path, dump)
    reads = []
    original_read = Path.read_bytes

    def read_bytes(candidate):
        if candidate.resolve() == path.resolve():
            reads.append(candidate)
        return original_read(candidate)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    source = _Source([100])
    source.set_scan_mode = lambda mode: None
    inspector = VbsInspector(source, (0, 0, 10, 10), vbss_path=path, loaded_dump=dump if preloaded else None)
    for _iteration in range(2):
        inspector._apply_cached_scan_mode()
        inspector._header_frames_from_vbss_payloads()
        inspector._load_sequence_cache_entries()
        inspector._load_current_vbss_dump()
    assert len(reads) == (0 if preloaded else 1)
    if preloaded:
        assert inspector._load_cached_vbss_dump(path) is dump


def test_inspector_shows_file_dump_frames_without_inventing_tracks(tmp_path: Path) -> None:
    frames = (_standard_frame(100, ("ok", "bad", "none")), _standard_frame(101, ("ok", "ok", "ok")))
    path = tmp_path / "005 - Work.vbss"
    write_vbs_file_dump(path, _file_dump(frames))
    inspector = VbsInspector(_Source([100, 101]), (0, 0, 10, 10), initial_frame=100, vbss_path=path)

    payload = inspector._cached_frame_payload(100)
    geometry = inspector._cached_geometry_for_frame(100)

    assert [info.status for info in payload["slot_infos"]] == ["ok", "bad", "none"]
    assert [info.block_nr for info in payload["slot_infos"]] == [0, 1, None]
    assert inspector._frame_track_context(100) == (100, None)
    assert geometry.bbox == (10, 20, 710, 564)
    assert geometry.source == "cached file data"
    assert "chunk 1" in inspector._file_frame_context_text(100)
    chunk = VbsFileChunkReport(**{**_file_dump(frames).chunks[0].__dict__, "present_blocks": 3})
    assert "2 blocks" in inspector._file_chunk_label(chunk)
    assert "Assembled: OK 1/2, bad 1" in inspector._file_chunk_label(chunk)
    assert "Slot reads:" not in inspector._file_chunk_label(chunk)
    assert inspector._cached_frame_kind(99) == "data_sync"
    assert all(info.sync_value == TRACKSYNC for info in inspector._synthetic_slot_infos_for_frame(99))


def test_inspector_distinguishes_assembled_blocks_from_slot_reads(tmp_path: Path) -> None:
    dump = _file_dump((_standard_frame(100, ("ok", "bad", "none")),))
    chunk = replace(dump.chunks[0], checksum_blocks=2, bad_block_numbers=(), bad_slot_reads=1, missing_slot_reads=1)
    path = tmp_path / "005 - Work.vbss"
    write_vbs_file_dump(path, replace(dump, chunks=(chunk,)))
    loaded_chunk = load_vbs_file_dump(path).chunks[0]
    inspector = VbsInspector(_Source([100]), (0, 0, 10, 10), initial_frame=100, vbss_path=path)

    assert "Assembled: OK 2/2, bad 0 · Slot reads: 1 bad, 1 unrecognized" in inspector._file_chunk_label(loaded_chunk)


def test_standard_block_comparison_uses_chunk_without_track(tmp_path, monkeypatch):
    frames = (
        _standard_frame(100, ("ok", "bad")),
        _standard_frame(101, ("ok", "ok")),
        VbsFileFrameReport(**{**_standard_frame(102, ("ok", "ok")).__dict__, "chunk_index": 1}),
    )
    path = tmp_path / "Work.vbss"
    write_vbs_file_dump(path, _file_dump(frames))
    inspector = VbsInspector(_Source([100, 101, 102]), (0, 0, 10, 10), initial_frame=100, vbss_path=path)
    inspector._slot_infos = inspector._cached_frame_payload(100)["slot_infos"]
    calls = []
    monkeypatch.setattr(inspector, "_show_bad_sector_comparison", lambda *args, **kwargs: calls.append((args, kwargs)))

    inspector._open_slot_comparison(1)

    assert calls == [
        (
            (100, None, [1]),
            {
                "initial_frame_nr": 100,
                "initial_slot_idx": 1,
                "file_chunk_index": 0,
            },
        )
    ]
    matching = inspector._comparison_matching_frames(100, None, file_chunk_index=0)
    assert [frame for frame, _payload in matching] == [100, 101]


def test_inspector_reads_fast_rs_sections_from_dump(tmp_path: Path) -> None:
    frame = VbsFileFrameReport(
        frame_number=50,
        chunk_index=0,
        section=FILE_SECTION_TREE,
        bbox=(10, 20, 710, 564),
        row_offset=0,
        slot_statuses=("ok", "ok", "ok"),
        rs_block_numbers=(7, 8, 9),
        rs_new_blocks=3,
    )
    dump = _file_dump((frame,), type_code=5)
    dump = VbsFileDump(**{**dump.__dict__, "video_geometry": {**dump.video_geometry, "fast_rs_sections": [[2, 89]]}})
    path = tmp_path / "005 - Fast.vbss"
    write_vbs_file_dump(path, dump)
    inspector = VbsInspector(_Source([50]), (0, 0, 10, 10), initial_frame=50, vbss_path=path)

    slot_infos = inspector._cached_frame_payload(50)["slot_infos"]

    assert [(info.status, info.block_nr) for info in slot_infos] == [("ok", 7), ("ok", 8), ("ok", 9)]
    assert slot_infos[1].sync_value == RS_SYNC_MID
    assert inspector._cached_geometry_for_frame(50).source == "cached filesystem"
    assert inspector._rs_sections() == ((2, 89),)
