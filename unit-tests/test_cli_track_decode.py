from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from vbsdecode import _cli_decode_pipeline as decode_pipeline
from vbsdecode import _track_decode as track_decode
from vbsdecode.block_decode import DecodedBlock, MatchResult
from vbsdecode.constants import BYTES_PER_LINE, HEADERSYNC0
from vbsdecode.encoder.carrier_encode import compute_block_checksum
from vbsdecode.png_input import FrameSource


@pytest.mark.parametrize(
    ("left", "right", "expected_shifts"),
    [(0, 704, (0, 1, 2)), (16, 720, (0, -1, -2)), (8, 712, (0, -1, 1, -2, 2))],
)
def test_build_loaded_variants_skips_horizontal_jitter_outside_image(left, right, expected_shifts):
    class FakeSource(FrameSource):
        def build_loaded_frame(self, frame_number, gray, bbox, anchor_xs=None, already_binary=False):
            assert 0 <= bbox[0] < bbox[2] <= gray.shape[1]
            assert 0 <= bbox[1] < bbox[3] <= gray.shape[0]
            return SimpleNamespace(bbox=bbox)

    loaded, resolved_top = track_decode._build_loaded_variants(
        track_decode._LoadedVariantRequest(
            source=FakeSource(),
            frame_number=0,
            gray=np.zeros((576, 720), dtype=np.uint8),
            base_top=16,
            geometry=track_decode._TrackBlockDecodeGeometry(left, 16, right, 560),
            col_shifts=(0, -1, 1, -2, 2),
            y0_shifts=(0, -1, 1),
            anchor_xs=None,
            is_binary_source=False,
            refine_top_bbox=False,
            refine_bbox_top=track_decode.refine_bbox_top_to_first_white_row,
        )
    )

    assert resolved_top == 16
    assert [variant.bbox for variant in loaded] == [
        (left + shift, 16 + vertical_shift, right + shift, 560 + vertical_shift)
        for vertical_shift in (0, -1, 1)
        for shift in expected_shifts
    ]


def test_maybe_repair_unexpected_header_block_respects_repair_block_policy() -> None:
    data = b"\x00" * 64
    block = DecodedBlock(
        header_sync=MatchResult(0, 0),
        checksum=MatchResult(7, 0),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(7, 0),
        data=data,
    )
    report = decode_pipeline._FrameDecodeBlocks(frame_number=0, start_index=0, blocks=())

    assert decode_pipeline._maybe_repair_unexpected_header_block(report, 0, 0, block, repair_blocks=()) is None

    repaired = decode_pipeline._maybe_repair_unexpected_header_block(
        report,
        0,
        0,
        block,
        repair_blocks=("sync",),
    )

    assert repaired is not None
    assert repaired.normalized_header_is_expected is True
    assert repaired.normalized_block_number == 7
    assert repaired.normalized_checksum_matches is True


@pytest.mark.parametrize("checksum_mode", ("sum", "crc8"))
@pytest.mark.parametrize("damaged_payload", (False, True))
def test_repair_in_range_number_replaces_wrong_pool_and_preserves_checksum(monkeypatch, checksum_mode, damaged_payload):
    monkeypatch.setattr("vbsdecode.block_decode._ACTIVE_CHECKSUM_MODE", checksum_mode)
    blocks = tuple(
        DecodedBlock(
            header_sync=MatchResult(HEADERSYNC0, 0),
            checksum=MatchResult(compute_block_checksum(number, bytes(64), mode=checksum_mode), 0),
            block_high=MatchResult(0, 0),
            block_low=MatchResult(number, 0),
            data=bytes(64),
        )
        for number in range(48, 64)
    )
    broken = replace(blocks[9], block_low=MatchResult(2, 0))
    if damaged_payload:
        broken = replace(broken, data=b"\x01" + bytes(63))
    blocks = blocks[:9] + (broken,) + blocks[10:]
    report = decode_pipeline._FrameDecodeBlocks(frame_number=56393, start_index=0, blocks=blocks)

    repaired, reports, _summaries = decode_pipeline._repair_track_frame_blocks(
        blocks, (report,), repair_blocks=("number",)
    )

    assert repaired[9].normalized_block_number == 57
    assert repaired[9].normalized_checksum_matches is not damaged_payload
    assert repaired[9].checksum == broken.checksum
    assert repaired[9].data == broken.data
    assert repaired[9].repair_actions == ("block number",)
    assert reports[0].blocks == repaired
    assert not any(block.normalized_block_number == 2 for block in repaired)
    assert all(error.block_number != 2 for error in reports[0].slot_errors)
    assert decode_pipeline._repair_track_frame_blocks(blocks, (report,), repair_blocks=())[0] == blocks


def test_number_repair_keeps_valid_checksum_and_unknown_frame_layout(monkeypatch):
    monkeypatch.setattr("vbsdecode.block_decode._ACTIVE_CHECKSUM_MODE", "sum")
    block = DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 0),
        checksum=MatchResult(2, 0),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(2, 0),
        data=bytes(64),
    )
    report = decode_pipeline._FrameDecodeBlocks(frame_number=56393, start_index=0, blocks=(block,))
    assert decode_pipeline._maybe_repair_unexpected_header_block(report, 0, 0, block, repair_blocks=("number",)) is None
    broken = replace(block, checksum=MatchResult(3, 0))
    report = replace(report, blocks=(broken,))
    repaired = decode_pipeline._maybe_repair_unexpected_header_block(report, 0, 0, broken, repair_blocks=("number",))
    assert repaired is None


def test_decode_track_blocks_from_frames_nudges_locked_y0_down_by_one_when_it_improves_decode(monkeypatch):
    class FakeSource(FrameSource):
        sync_anchor_xs = None

        def load_gray(self, n: int) -> np.ndarray:
            return np.zeros((80, 80), dtype=np.uint8)

        def build_loaded_frame(self, n: int, gray: np.ndarray, bbox, anchor_xs=None, already_binary=False):
            return SimpleNamespace(bbox=bbox)

        def label(self, n: int) -> str:
            return f"frame{n:04d}"

    def make_block(block_number: int) -> DecodedBlock:
        block_high = (block_number >> 8) & 0xFF
        block_low = block_number & 0xFF
        data = b"\x00" * 64
        return DecodedBlock(
            header_sync=MatchResult(HEADERSYNC0, 0),
            checksum=MatchResult((block_high + block_low + sum(data)) & 0xFF, 0),
            block_high=MatchResult(block_high, 0),
            block_low=MatchResult(block_low, 0),
            data=data,
        )

    def fake_decode_frame_blocks(loaded, block_count=None, row_offset=0):
        top = loaded.bbox[1]
        if top == 10:
            return (make_block(0),)
        if top == 11:
            return (make_block(0), make_block(1))
        return ()

    monkeypatch.setattr(track_decode, "decode_frame_blocks", fake_decode_frame_blocks)
    monkeypatch.setattr(track_decode, "_empty_slot_indices_from_loaded", lambda loaded, blocks_count, row_phase=0: ())

    decoded_blocks, frame_reports, frame_errors, _, _, override_top = track_decode._decode_track_blocks_from_frames(
        source=FakeSource(),
        start_frame=100,
        frames=1,
        bbox=(5, 10, 45, 50),
        row_offset=0,
        options=track_decode._TrackBlockDecodeOptions(capture_frame_blocks=True, initial_override_top=10),
    )

    assert len(decoded_blocks) == 2
    assert len(frame_reports) == 1
    assert frame_reports[0].frame_top == 11
    assert not frame_errors
    assert override_top == 11


def test_decode_track_blocks_from_frames_logs_y0_nudge_only_when_very_verbose(monkeypatch, capsys):
    class FakeSource(FrameSource):
        sync_anchor_xs = None

        def load_gray(self, n: int) -> np.ndarray:
            return np.zeros((80, 80), dtype=np.uint8)

        def build_loaded_frame(self, n: int, gray: np.ndarray, bbox, anchor_xs=None, already_binary=False):
            return SimpleNamespace(bbox=bbox)

        def label(self, n: int) -> str:
            return f"frame{n:04d}"

    def make_block(block_number: int) -> DecodedBlock:
        block_high = (block_number >> 8) & 0xFF
        block_low = block_number & 0xFF
        data = b"\x00" * 64
        return DecodedBlock(
            header_sync=MatchResult(HEADERSYNC0, 0),
            checksum=MatchResult((block_high + block_low + sum(data)) & 0xFF, 0),
            block_high=MatchResult(block_high, 0),
            block_low=MatchResult(block_low, 0),
            data=data,
        )

    def fake_decode_frame_blocks(loaded, block_count=None, row_offset=0):
        top = loaded.bbox[1]
        if top == 10:
            return (make_block(0),)
        if top == 11:
            return (make_block(0), make_block(1))
        return ()

    monkeypatch.setattr(track_decode, "decode_frame_blocks", fake_decode_frame_blocks)
    monkeypatch.setattr(track_decode, "_empty_slot_indices_from_loaded", lambda loaded, blocks_count, row_phase=0: ())

    track_decode._decode_track_blocks_from_frames(
        source=FakeSource(),
        start_frame=100,
        frames=1,
        bbox=(5, 10, 45, 50),
        row_offset=0,
        options=track_decode._TrackBlockDecodeOptions(
            capture_frame_blocks=True,
            verbose=True,
            initial_override_top=10,
        ),
    )
    assert "y0 nudge" not in capsys.readouterr().out

    track_decode._decode_track_blocks_from_frames(
        source=FakeSource(),
        start_frame=100,
        frames=1,
        bbox=(5, 10, 45, 50),
        row_offset=0,
        options=track_decode._TrackBlockDecodeOptions(
            capture_frame_blocks=True,
            verbose=True,
            very_verbose=True,
            initial_override_top=10,
        ),
    )
    assert "y0 nudge" in capsys.readouterr().out


def test_try_tbc_resample_primary_allows_single_missing_valid_block() -> None:
    def make_block(block_number: int, *, valid: bool = True, checksum_ok: bool = True) -> DecodedBlock:
        block_high = (block_number >> 8) & 0xFF
        block_low = block_number & 0xFF
        data = b"\x00" * 64
        header_sync = HEADERSYNC0 if valid else 0
        checksum = (block_high + block_low + sum(data)) & 0xFF
        if not checksum_ok:
            checksum = (checksum + 1) & 0xFF
        return DecodedBlock(
            header_sync=MatchResult(header_sync, 0),
            checksum=MatchResult(checksum, 0),
            block_high=MatchResult(block_high, 0),
            block_low=MatchResult(block_low, 0),
            data=data,
        )

    class FakeSource(FrameSource):
        tbc_enabled = True

        def __init__(self) -> None:
            self.tbc_calls = 0
            self.tbc_slot_indices = None

        def build_loaded_frame(
            self,
            n: int,
            gray: np.ndarray,
            bbox,
            anchor_xs=None,
            already_binary=False,
            tbc=False,
            tbc_slot_indices=None,
        ):
            _ = (n, gray, anchor_xs, already_binary)
            if tbc:
                self.tbc_calls += 1
                self.tbc_slot_indices = tbc_slot_indices
            return SimpleNamespace(bbox=bbox, tbc=tbc)

        def label(self, n: int) -> str:
            return f"frame{n:04d}"

    source = FakeSource()

    def fake_decode_frame_blocks(loaded, block_count=None, row_offset=0):
        _ = (block_count, row_offset)
        if loaded.tbc:
            return tuple(make_block(index) for index in range(16))
        return ()

    context = track_decode._Phase1FrameDecodeContext(
        source=source,
        geometry=track_decode._TrackBlockDecodeGeometry(0, 0, 10, 10),
        row_offset=0,
        decode_options=track_decode._TrackBlockDecodeOptions(),
        decode_deps=track_decode._TrackBlockDecodeDeps(
            decode_frame_blocks=fake_decode_frame_blocks,
            refine_bbox_top=lambda gray, bbox, already_binary=False: bbox,
            empty_slot_indices_from_loaded=lambda loaded, blocks_count, row_phase=0: (),
            frame_error_summary_from_blocks=lambda blocks, empty_slot_indices=(): None,
        ),
        col_shifts=(0,),
        y0_shifts=(0,),
        anchor_xs=(0, 10, 20, 30),
        is_binary_source=False,
        gray_frame_cache={},
    )
    loaded = SimpleNamespace(bbox=(0, 0, 10, 10))
    gray = np.zeros((10, 10), dtype=np.uint8)
    checksum_only_blocks = tuple(make_block(index, checksum_ok=index != 15) for index in range(16))
    one_invalid_slot_blocks = tuple(make_block(index, valid=index != 15) for index in range(16))

    unchanged_loaded, unchanged_primary, _unchanged_frame_blocks, _load_time, _decode_time = (
        track_decode._try_tbc_resample_primary(
            context,
            frame_number=0,
            gray=gray,
            loaded_variants=[loaded],
            primary_blocks=checksum_only_blocks,
            frame_blocks=checksum_only_blocks,
        )
    )
    assert source.tbc_calls == 0
    assert unchanged_loaded == [loaded]
    assert unchanged_primary == checksum_only_blocks

    tbc_loaded, tbc_primary, _tbc_frame_blocks, _load_time, _decode_time = track_decode._try_tbc_resample_primary(
        context,
        frame_number=0,
        gray=gray,
        loaded_variants=[loaded],
        primary_blocks=one_invalid_slot_blocks,
        frame_blocks=one_invalid_slot_blocks,
    )
    assert source.tbc_calls == 1
    assert source.tbc_slot_indices == (15,)
    assert tbc_loaded[0].tbc is True
    assert len(tbc_primary) == 16


def _decode_y0_jitter_frame(monkeypatch, *, primary_checksum_ok: bool):
    class FakeSource(FrameSource):
        sync_anchor_xs = None

        def load_gray(self, n: int) -> np.ndarray:
            return np.zeros((80, 80), dtype=np.uint8)

        def build_loaded_frame(self, n: int, gray: np.ndarray, bbox, anchor_xs=None, already_binary=False):
            return SimpleNamespace(bbox=bbox)

        def label(self, n: int) -> str:
            return f"frame{n:04d}"

    def make_block(block_number: int, *, checksum_ok: bool = True) -> DecodedBlock:
        block_high = (block_number >> 8) & 0xFF
        block_low = block_number & 0xFF
        data = b"\x00" * 64
        checksum = (block_high + block_low + sum(data) + (0 if checksum_ok else 1)) & 0xFF
        return DecodedBlock(
            header_sync=MatchResult(HEADERSYNC0, 0),
            checksum=MatchResult(checksum, 0),
            block_high=MatchResult(block_high, 0),
            block_low=MatchResult(block_low, 0),
            data=data,
        )

    monkeypatch.setattr(
        track_decode,
        "refine_bbox_top_to_first_white_row",
        lambda gray, bbox, already_binary=False: (bbox[0], 10, bbox[2], 10 + bbox[3] - bbox[1]),
    )
    decoded_tops: list[int] = []

    def fake_decode_frame_blocks(loaded, block_count=None, row_offset=0, slot_indices=None):
        top = loaded.bbox[1]
        decoded_tops.append(top)
        if top == 10:
            blocks = (make_block(0, checksum_ok=primary_checksum_ok), make_block(1))
        elif top == 11:
            blocks = (make_block(0), make_block(7))
        else:
            blocks = ()
        if slot_indices is None:
            return blocks
        return tuple(blocks[slot] for slot in sorted(slot_indices) if slot < len(blocks))

    monkeypatch.setattr(track_decode, "decode_frame_blocks", fake_decode_frame_blocks)
    monkeypatch.setattr(track_decode, "_empty_slot_indices_from_loaded", lambda loaded, blocks_count, row_phase=0: ())

    decoded_blocks, frame_reports, frame_errors, _, _, override_top = track_decode._decode_track_blocks_from_frames(
        source=FakeSource(),
        start_frame=100,
        frames=1,
        bbox=(5, 10, 45, 50),
        row_offset=0,
        options=track_decode._TrackBlockDecodeOptions(capture_frame_blocks=True, y0_jitter=1),
    )

    assert len(frame_reports) == 1
    assert frame_reports[0].frame_top == 10
    assert frame_reports[0].blocks[0].normalized_block_number == 0
    assert override_top in (None, 10)
    return decoded_blocks, frame_errors, decoded_tops


def test_decode_track_blocks_from_frames_uses_y0_jitter_variants_for_damaged_slots(monkeypatch):
    decoded_blocks, frame_errors, decoded_tops = _decode_y0_jitter_frame(monkeypatch, primary_checksum_ok=False)

    assert decoded_tops[0] == 10
    assert sorted(decoded_tops[1:]) == [9, 11]
    assert [(block.normalized_block_number, block.normalized_checksum_matches) for block in decoded_blocks] == [
        (0, False),
        (1, True),
        (0, True),
    ]
    assert len(frame_errors) == 1


def test_decode_track_blocks_from_frames_skips_y0_jitter_variants_for_clean_frames(monkeypatch):
    decoded_blocks, frame_errors, decoded_tops = _decode_y0_jitter_frame(monkeypatch, primary_checksum_ok=True)

    assert decoded_tops == [10]
    assert [block.normalized_block_number for block in decoded_blocks] == [0, 1]
    assert not frame_errors


def test_build_loaded_variants_skips_col_shifts_outside_image() -> None:
    class FakeSource:
        def build_loaded_frame(self, n, gray, bbox, *, anchor_xs=None, already_binary=False):
            _ = (n, gray, anchor_xs, already_binary)
            return SimpleNamespace(bbox=bbox)

    request = track_decode._LoadedVariantRequest(
        source=FakeSource(),
        frame_number=0,
        gray=np.zeros((576, 720), dtype=np.uint8),
        base_top=16,
        geometry=track_decode._TrackBlockDecodeGeometry(1, 16, 719, 560),
        col_shifts=(0, -2, 2),
        y0_shifts=(0,),
        anchor_xs=None,
        is_binary_source=False,
        refine_top_bbox=False,
        refine_bbox_top=lambda gray, bbox, already_binary=False: bbox,
    )

    loaded_variants, resolved_top = track_decode._build_loaded_variants(request)

    assert resolved_top == 16
    assert [loaded.bbox for loaded in loaded_variants] == [(1, 16, 719, 560)]


def test_sweep_primary_top_stops_after_full_frame_decode() -> None:
    class FakeSource(FrameSource):
        def __init__(self) -> None:
            self.loaded_bboxes = []

        def build_loaded_frame(self, n: int, gray: np.ndarray, bbox, anchor_xs=None, already_binary=False):
            self.loaded_bboxes.append(bbox)
            return SimpleNamespace(bbox=bbox)

    valid_block = DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 0),
        checksum=MatchResult(0, 0),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(0, 0),
        data=b"\x00" * 64,
    )
    decode_calls = 0

    def decode_full_frame(loaded, block_count=None, row_offset=0):
        nonlocal decode_calls
        decode_calls += 1
        return (valid_block,) * 16

    source = FakeSource()
    result = track_decode._sweep_primary_top(
        track_decode._TopSweepRequest(
            source=source,
            frame_number=100,
            gray=np.zeros((80, 80), dtype=np.uint8),
            geometry=track_decode._TrackBlockDecodeGeometry(5, 10, 45, 50),
            row_offset=0,
            col_shifts=(0,),
            y0_shifts=(0,),
            anchor_xs=None,
            is_binary_source=False,
            decode_frame_blocks=decode_full_frame,
            refine_bbox_top=lambda gray, bbox, already_binary=False: bbox,
        )
    )

    assert result.found is True
    assert decode_calls == 1
    assert source.loaded_bboxes == [(5, 10, 45, 50), (5, 10, 45, 50)]


def test_empty_slot_detection_accepts_nearly_empty_slot_noise() -> None:
    bitplane = np.zeros((17, BYTES_PER_LINE), dtype=np.uint8)
    bitplane[0, :7] = 0xFF

    assert track_decode._empty_slot_indices_from_bitplane(bitplane, 1, row_phase=0) == (0,)


def test_empty_slot_detection_ignores_forced_white_columns() -> None:
    bitplane = np.zeros((17, BYTES_PER_LINE), dtype=np.uint8)
    bitplane[:, (0, 10, 22, 32)] = 0xFF

    assert track_decode._empty_slot_indices_from_bitplane(bitplane, 1, row_phase=0) == (0,)


def test_empty_slot_detection_rejects_strong_white_row() -> None:
    bitplane = np.zeros((17, BYTES_PER_LINE), dtype=np.uint8)
    bitplane[:, (0, 10, 22, 32)] = 0xFF
    bitplane[8, 1:10] = 0xFF

    assert track_decode._empty_slot_indices_from_bitplane(bitplane, 1, row_phase=0) == ()


def test_decode_phase1_track_realigns_hybrid_video_window(monkeypatch) -> None:
    class FakeSource(FrameSource):
        supports_time_range = True
        sync_anchor_xs = None

        def has_frame(self, n: int) -> bool:
            return 0 <= n < 64

        def load_gray(self, n: int) -> np.ndarray:
            return np.zeros((80, 80), dtype=np.uint8)

        def build_loaded_frame(self, n: int, gray: np.ndarray, bbox, anchor_xs=None, already_binary=False):
            return SimpleNamespace(path=f"frame{n:04d}", bbox=bbox)

        def label(self, n: int) -> str:
            return f"frame{n:04d}"

    def make_block(block_number: int) -> DecodedBlock:
        block_high = (block_number >> 8) & 0xFF
        block_low = block_number & 0xFF
        data = b"\x00" * 64
        return DecodedBlock(
            header_sync=MatchResult(HEADERSYNC0, 0),
            checksum=MatchResult((block_high + block_low + sum(data)) & 0xFF, 0),
            block_high=MatchResult(block_high, 0),
            block_low=MatchResult(block_low, 0),
            data=data,
        )

    window_track_counts = {
        10: {0: 6, 3: 3},
        16: {3: 6, 2: 2},
        22: {3: 11},
    }

    def fake_assemble_track_from_blocks(blocks, repair=False, block_selection="vbss"):
        start_frame = blocks[0].normalized_block_number
        return SimpleNamespace(raw_track=bytes([start_frame]), selected_blocks={0: blocks[0]})

    def fake_decode_track_sectors(raw_track, **_kwargs):
        counts = window_track_counts.get(raw_track[0], {})
        sectors = []
        sector_nr = 0
        for track_nr, count in counts.items():
            for _ in range(count):
                sectors.append(SimpleNamespace(track_nr=track_nr, checksum_ok=True, sector_nr=sector_nr, payload=b""))
                sector_nr += 1
        return tuple(sectors)

    def fake_decode_frame_blocks(loaded, block_count=None, row_offset=0):
        return (make_block(int(loaded.path[-4:])),)

    monkeypatch.setattr(track_decode, "decode_frame_blocks", fake_decode_frame_blocks)
    monkeypatch.setattr(track_decode, "empty_slot_indices_from_bitplane", lambda bitplane, block_count, row_phase=0: ())

    result, _carry_top, _carry_frame, next_track_start = track_decode._decode_phase1_track(
        source=FakeSource(),
        track_index=1,
        track_start=16,
        carry_override_top=None,
        carry_decoded_frame=None,
        config=track_decode._TrackDecodePhase1Config(
            bbox=(0, 0, 10, 10),
            row_offset=0,
            row_jitter=0,
            y0_jitter=0,
            col_jitter=0,
            verbose=False,
            very_verbose=False,
            skip_redundant_repeats=False,
            block_selection="vbss",
        ),
        deps=track_decode._TrackDecodePhase1Deps(
            raise_if_cancelled=lambda **kwargs: None,
            decode_track_blocks_from_frames=track_decode._decode_track_blocks_from_frames,
            trim_trailing_non_data_frame_reports=lambda reports: reports,
            repair_track_frame_blocks=lambda blocks, reports: (blocks, reports, ()),
            augment_blocks_with_out_of_range_repair_candidates=lambda blocks, reports: blocks,
            assemble_track_from_blocks=fake_assemble_track_from_blocks,
            select_best_track_blocks=lambda blocks, block_selection=None: blocks,
            count_raw_bad_selected_blocks=lambda blocks, selected: 0,
            checksum_match_kind=lambda block: "sum",
            decode_track_sectors=fake_decode_track_sectors,
            detect_track_nr_from_raw=lambda raw: {10: 0, 16: 3, 22: 3}.get(raw[0]),
        ),
    )

    # Sharp contract: a full base window (not short) is returned verbatim — no
    # neighbourhood realign, no positional shift, no cross-track candidate mixing.
    # Each field is decoded exactly once and the base window drives position/handoff.
    assert result.start_frame == 16
    assert result.hybrid_windows == ()
    assert result.extra_candidate_blocks_by_track_nr == {}
    # next_track_start advances by the rigid nominal stride from the base start when
    # no sharp boundary fired inside the window.
    assert next_track_start == 16 + track_decode._phase1_track_stride(FakeSource())


def test_phase1_track_good_counts_ignore_block_number_repairs() -> None:
    def make_block(block_number: int, repair_actions: tuple[str, ...] = ()) -> DecodedBlock:
        block_high = (block_number >> 8) & 0xFF
        block_low = block_number & 0xFF
        data = b"\x00" * 64
        return DecodedBlock(
            header_sync=MatchResult(HEADERSYNC0, 0),
            checksum=MatchResult((block_high + block_low + sum(data)) & 0xFF, 0),
            block_high=MatchResult(block_high, 0),
            block_low=MatchResult(block_low, 0),
            data=data,
            repair_actions=repair_actions,
        )

    raw_block = make_block(0)
    repaired_block = make_block(1, ("block number", "checksum"))
    assembled_blocks: list[tuple[DecodedBlock, ...]] = []
    deps = SimpleNamespace(
        assemble_track_from_blocks=lambda blocks, repair=False, block_selection="vbss": (
            assembled_blocks.append(tuple(blocks)) or SimpleNamespace(raw_track=b"track")
        ),
        decode_track_sectors=lambda raw_track, **_kwargs: (SimpleNamespace(track_nr=7, checksum_ok=True),),
    )

    counts = track_decode._track_good_track_counts(
        (raw_block, repaired_block),
        block_selection="vbss",
        deps=deps,
    )

    assert assembled_blocks == [(raw_block,)]
    assert counts == Counter({7: 1})


def test_decode_phase1_track_caps_forward_realign_next_stride(monkeypatch) -> None:
    class FakeSource(FrameSource):
        supports_time_range = True

        def has_frame(self, n: int) -> bool:
            return 0 <= n < 200

    def make_block(block_number: int) -> DecodedBlock:
        block_high = (block_number >> 8) & 0xFF
        block_low = block_number & 0xFF
        data = b"\x00" * 64
        return DecodedBlock(
            header_sync=MatchResult(HEADERSYNC0, 0),
            checksum=MatchResult((block_high + block_low + sum(data)) & 0xFF, 0),
            block_high=MatchResult(block_high, 0),
            block_low=MatchResult(block_low, 0),
            data=data,
        )

    def make_result(start_frame: int) -> track_decode._TrackDecodeResult:
        return track_decode._TrackDecodeResult(
            track_index=1,
            start_frame=start_frame,
            sectors=(),
            raw_track=b"",
            blocks=(make_block(start_frame),),
            present_block_count=94,
            missing_block_count=0,
            selected_bad_checksum=0,
            raw_bad_checksum=0,
            selected_sum_checksum=94,
            selected_crc8_checksum=0,
            repair_report=None,
            detected_track_nr=5 if start_frame == 100 else 7,
        )

    def fake_window(source, track_index, track_start, **kwargs):
        _ = (source, track_index, kwargs)
        if track_start == 100:
            return make_result(100), None, None, None
        return make_result(106), None, None, 124

    monkeypatch.setattr(track_decode, "_decode_phase1_track_by_chunks", fake_window)
    monkeypatch.setattr(track_decode, "_decode_phase1_track_window", fake_window)
    monkeypatch.setattr(
        track_decode,
        "_track_good_track_counts",
        lambda blocks, *, block_selection, deps: Counter({7: 11}),
    )

    result, _carry_top, _carry_frame, next_track_start = track_decode._decode_phase1_track(
        source=FakeSource(),
        track_index=1,
        track_start=100,
        carry_override_top=None,
        carry_decoded_frame=None,
        config=track_decode._TrackDecodePhase1Config(
            bbox=(0, 0, 10, 10),
            row_offset=0,
            row_jitter=0,
            y0_jitter=0,
            col_jitter=0,
            verbose=False,
            very_verbose=False,
            skip_redundant_repeats=False,
            block_selection="vbss",
        ),
        deps=track_decode._TrackDecodePhase1Deps(
            raise_if_cancelled=lambda **kwargs: None,
            decode_track_blocks_from_frames=track_decode._decode_track_blocks_from_frames,
            trim_trailing_non_data_frame_reports=lambda reports: reports,
            repair_track_frame_blocks=lambda blocks, reports: (blocks, reports, ()),
            augment_blocks_with_out_of_range_repair_candidates=lambda blocks, reports: blocks,
            assemble_track_from_blocks=lambda blocks, repair=False, block_selection="vbss": SimpleNamespace(
                raw_track=b""
            ),
            select_best_track_blocks=lambda blocks, block_selection=None: blocks,
            count_raw_bad_selected_blocks=lambda blocks, selected: 0,
            checksum_match_kind=lambda block: "sum",
            decode_track_sectors=lambda raw: (),
            detect_track_nr_from_raw=lambda raw: 7,
        ),
    )

    # Fast contract: the base chunks are undamaged (missing=0, bad=0), so no
    # neighbour realign runs; the handoff advances by the nominal stride.
    assert result.start_frame == 100
    assert next_track_start == 118


def test_decode_phase1_track_by_chunks_prepends_first_interlaced_boundary_frame(monkeypatch) -> None:
    class FakeSource(FrameSource):
        scan_mode = "i"

    def make_block(block_number: int) -> DecodedBlock:
        block_high = (block_number >> 8) & 0xFF
        block_low = block_number & 0xFF
        data = b"\x00" * 64
        return DecodedBlock(
            header_sync=MatchResult(HEADERSYNC0, 0),
            checksum=MatchResult((block_high + block_low + sum(data)) & 0xFF, 0),
            block_high=MatchResult(block_high, 0),
            block_low=MatchResult(block_low, 0),
            data=data,
        )

    leading_frame = track_decode._Phase1DecodedFrame(
        report=track_decode._FrameDecodeBlocks(frame_number=100, start_index=0, blocks=(make_block(0),), frame_top=10),
        frame_blocks=(make_block(0),),
        frame_error_summary=None,
    )

    monkeypatch.setattr(
        track_decode,
        "_decode_single_track_frame",
        lambda context, frame_number, *, active_top, override_top: (leading_frame, active_top, override_top, 0.0, 0.0),
    )

    def fake_decode_track_blocks_from_frames(**kwargs):
        start_frame = kwargs["start_frame"]
        report = track_decode._FrameDecodeBlocks(
            frame_number=start_frame,
            start_index=0,
            blocks=(make_block(16),),
            frame_top=10,
        )
        return (make_block(16),), (report,), (), 0.0, 0.0, None

    result, _carry_top, _carry_frame, _next_track_start = track_decode._decode_phase1_track_by_chunks(
        FakeSource(),
        0,
        101,
        carry_override_top=None,
        config=track_decode._TrackDecodePhase1Config(
            bbox=(0, 0, 10, 10),
            row_offset=0,
            row_jitter=0,
            y0_jitter=0,
            col_jitter=0,
            verbose=False,
            very_verbose=False,
            skip_redundant_repeats=False,
            block_selection="vbss",
        ),
        deps=track_decode._TrackDecodePhase1Deps(
            raise_if_cancelled=lambda **kwargs: None,
            decode_track_blocks_from_frames=fake_decode_track_blocks_from_frames,
            trim_trailing_non_data_frame_reports=lambda reports: reports,
            repair_track_frame_blocks=lambda blocks, reports: (blocks, reports, ()),
            augment_blocks_with_out_of_range_repair_candidates=lambda blocks, reports: blocks,
            assemble_track_from_blocks=lambda blocks, repair=False, block_selection="vbss": SimpleNamespace(
                raw_track=b"",
                selected_blocks={0: blocks[0]},
            ),
            select_best_track_blocks=lambda blocks, block_selection=None: blocks,
            count_raw_bad_selected_blocks=lambda blocks, selected: 0,
            checksum_match_kind=lambda block: "sum",
            decode_track_sectors=lambda raw: (),
            detect_track_nr_from_raw=lambda raw: None,
        ),
    )

    assert [report.frame_number for report in result.frame_reports[:2]] == [100, 101]


def test_distinct_candidate_blocks_preserves_block_variants() -> None:
    block_a = DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 0),
        checksum=MatchResult(7, 0),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(7, 0),
        data=b"a" * 64,
    )
    block_b = DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 0),
        checksum=MatchResult(8, 0),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(7, 0),
        data=b"b" * 64,
    )

    assert track_decode._distinct_candidate_blocks((block_a, block_a, block_b)) == (block_a, block_b)


def test_decode_phase1_track_realigns_truncated_single_track_video_window(monkeypatch) -> None:
    class FakeSource(FrameSource):
        supports_time_range = True

        def has_frame(self, n: int) -> bool:
            return 0 <= n < 200

    def make_block(block_number: int) -> DecodedBlock:
        block_high = (block_number >> 8) & 0xFF
        block_low = block_number & 0xFF
        data = b"\x00" * 64
        return DecodedBlock(
            header_sync=MatchResult(HEADERSYNC0, 0),
            checksum=MatchResult((block_high + block_low + sum(data)) & 0xFF, 0),
            block_high=MatchResult(block_high, 0),
            block_low=MatchResult(block_low, 0),
            data=data,
        )

    def make_result(start_frame: int) -> track_decode._TrackDecodeResult:
        return track_decode._TrackDecodeResult(
            track_index=1,
            start_frame=start_frame,
            sectors=(),
            raw_track=b"",
            blocks=(make_block(start_frame),),
            present_block_count=94,
            missing_block_count=0,
            selected_bad_checksum=0,
            raw_bad_checksum=0,
            selected_sum_checksum=94,
            selected_crc8_checksum=0,
            repair_report=None,
            detected_track_nr=68,
            frame_reports=tuple(
                track_decode._FrameDecodeBlocks(frame_number=start_frame + offset, start_index=0, blocks=())
                for offset in range(18)
            ),
        )

    counts_by_start = {
        94: Counter({68: 10}),
        100: Counter({68: 7}),
        106: Counter({71: 7, 68: 3}),
    }

    monkeypatch.setattr(
        track_decode,
        "_track_good_track_counts",
        lambda blocks, *, block_selection, deps: counts_by_start.get(blocks[0].normalized_block_number, Counter()),
    )

    def fake_window(source, track_index, track_start, **kwargs):
        result = make_result(track_start)
        next_track_start = 109 if track_start == 100 else None
        return result, None, None, next_track_start

    monkeypatch.setattr(track_decode, "_decode_phase1_track_by_chunks", fake_window)
    monkeypatch.setattr(track_decode, "_decode_phase1_track_window", fake_window)

    result, _carry_top, _carry_frame, next_track_start = track_decode._decode_phase1_track(
        source=FakeSource(),
        track_index=1,
        track_start=100,
        carry_override_top=None,
        carry_decoded_frame=None,
        config=track_decode._TrackDecodePhase1Config(
            bbox=(0, 0, 10, 10),
            row_offset=0,
            row_jitter=0,
            y0_jitter=0,
            col_jitter=0,
            verbose=False,
            very_verbose=False,
            skip_redundant_repeats=False,
            block_selection="vbss",
        ),
        deps=track_decode._TrackDecodePhase1Deps(
            raise_if_cancelled=lambda **kwargs: None,
            decode_track_blocks_from_frames=track_decode._decode_track_blocks_from_frames,
            trim_trailing_non_data_frame_reports=lambda reports: reports,
            repair_track_frame_blocks=lambda blocks, reports: (blocks, reports, ()),
            augment_blocks_with_out_of_range_repair_candidates=lambda blocks, reports: blocks,
            assemble_track_from_blocks=lambda blocks, repair=False, block_selection="vbss": SimpleNamespace(
                raw_track=b""
            ),
            select_best_track_blocks=lambda blocks, block_selection=None: blocks,
            count_raw_bad_selected_blocks=lambda blocks, selected: 0,
            checksum_match_kind=lambda block: "sum",
            decode_track_sectors=lambda raw: (),
            detect_track_nr_from_raw=lambda raw: None,
        ),
    )

    # Fast contract: the base chunks are a full 18-frame, undamaged track, so the
    # neighbour realign never runs and the existing handoff is preserved.
    assert result.start_frame == 100
    assert next_track_start == 109
    assert result.hybrid_windows == ()
    assert result.extra_candidate_blocks_by_track_nr == {}


@pytest.mark.parametrize("carry_top", [None, 17])
def test_decode_phase1_track_neighbour_scan_recovers_short_damaged_track(monkeypatch, carry_top) -> None:
    """Short + damaged base window triggers a per-track neighbour scan.

    The base window is physically short (fewer than track_stride frames) and still
    has a bad-checksum block. The decoder re-scans neighbouring window offsets and
    feeds extra candidate blocks for THIS track_nr only, without shifting the base
    position or changing the next-track handoff.
    """

    class FakeSource(FrameSource):
        supports_time_range = True

        def has_frame(self, n: int) -> bool:
            return 0 <= n < 200

    def make_block(block_number: int) -> DecodedBlock:
        block_high = (block_number >> 8) & 0xFF
        block_low = block_number & 0xFF
        data = b"\x00" * 64
        return DecodedBlock(
            header_sync=MatchResult(HEADERSYNC0, 0),
            checksum=MatchResult((block_high + block_low + sum(data)) & 0xFF, 0),
            block_high=MatchResult(block_high, 0),
            block_low=MatchResult(block_low, 0),
            data=data,
        )

    def make_result(start_frame: int, *, short: bool, damaged: bool) -> track_decode._TrackDecodeResult:
        frame_count = 15 if short else 18
        return track_decode._TrackDecodeResult(
            track_index=1,
            start_frame=start_frame,
            sectors=(),
            raw_track=b"",
            blocks=(make_block(start_frame),),
            present_block_count=94,
            missing_block_count=0,
            selected_bad_checksum=1 if damaged else 0,
            raw_bad_checksum=0,
            selected_sum_checksum=94,
            selected_crc8_checksum=0,
            repair_report=None,
            detected_track_nr=42,
            frame_reports=tuple(
                track_decode._FrameDecodeBlocks(frame_number=start_frame + offset, start_index=0, blocks=())
                for offset in range(frame_count)
            ),
        )

    window_calls = []

    def fake_window(source, track_index, track_start, **kwargs):
        window_calls.append((track_start, kwargs["carry_override_top"]))
        if track_start == 100:
            return make_result(100, short=True, damaged=True), None, None, 118
        return make_result(track_start, short=False, damaged=False), None, None, None

    monkeypatch.setattr(track_decode, "_decode_phase1_track_by_chunks", fake_window)
    monkeypatch.setattr(track_decode, "_decode_phase1_track_window", fake_window)
    monkeypatch.setattr(
        track_decode,
        "_track_good_track_counts",
        lambda blocks, *, block_selection, deps: Counter({42: 11}),
    )

    result, _carry_top, _carry_frame, next_track_start = track_decode._decode_phase1_track(
        source=FakeSource(),
        track_index=1,
        track_start=100,
        carry_override_top=carry_top,
        carry_decoded_frame=None,
        gray_frame_cache={number: np.zeros((1, 1), dtype=np.uint8) for number in range(88, 100)},
        config=track_decode._TrackDecodePhase1Config(
            bbox=(0, 0, 10, 10),
            row_offset=0,
            row_jitter=0,
            y0_jitter=0,
            col_jitter=0,
            verbose=False,
            very_verbose=False,
            skip_redundant_repeats=False,
            block_selection="vbss",
            force_phase1_window_scan=True,
        ),
        deps=track_decode._TrackDecodePhase1Deps(
            raise_if_cancelled=lambda **kwargs: None,
            decode_track_blocks_from_frames=track_decode._decode_track_blocks_from_frames,
            trim_trailing_non_data_frame_reports=lambda reports: reports,
            repair_track_frame_blocks=lambda blocks, reports: (blocks, reports, ()),
            augment_blocks_with_out_of_range_repair_candidates=lambda blocks, reports: blocks,
            assemble_track_from_blocks=lambda blocks, repair=False, block_selection="vbss": SimpleNamespace(
                raw_track=b""
            ),
            select_best_track_blocks=lambda blocks, block_selection=None: blocks,
            count_raw_bad_selected_blocks=lambda blocks, selected: 0,
            checksum_match_kind=lambda block: "sum",
            decode_track_sectors=lambda raw: (),
            detect_track_nr_from_raw=lambda raw: 42,
        ),
    )

    # Best same-track forward window owns the result and advances the handoff.
    assert result.start_frame == 106
    assert next_track_start == 124
    assert window_calls[0] == (100, carry_top)
    assert {start for start, _top in window_calls[1:]} >= {88, 94, 106, 112}
    assert all(top is None for _start, top in window_calls[1:])
    # Extra candidates were harvested, keyed ONLY by this track's detected track_nr.
    assert set(result.extra_candidate_blocks_by_track_nr) == {42}


def test_decode_phase1_track_neighbour_scan_recovers_full_mfm_damaged_track(monkeypatch) -> None:
    class FakeSource(FrameSource):
        supports_time_range = True

        def has_frame(self, n: int) -> bool:
            return 0 <= n < 200

    def make_block(block_number: int) -> DecodedBlock:
        block_high = (block_number >> 8) & 0xFF
        block_low = block_number & 0xFF
        data = b"\x00" * 64
        return DecodedBlock(
            header_sync=MatchResult(HEADERSYNC0, 0),
            checksum=MatchResult((block_high + block_low + sum(data)) & 0xFF, 0),
            block_high=MatchResult(block_high, 0),
            block_low=MatchResult(block_low, 0),
            data=data,
        )

    decoded_starts: list[int] = []

    def make_result(start_frame: int) -> track_decode._TrackDecodeResult:
        return track_decode._TrackDecodeResult(
            track_index=1,
            start_frame=start_frame,
            sectors=(),
            raw_track=b"",
            blocks=(make_block(start_frame),),
            present_block_count=94,
            missing_block_count=0,
            selected_bad_checksum=0,
            raw_bad_checksum=1,
            selected_sum_checksum=94,
            selected_crc8_checksum=0,
            repair_report=None,
            detected_track_nr=42,
            frame_reports=tuple(
                track_decode._FrameDecodeBlocks(frame_number=start_frame + offset, start_index=0, blocks=())
                for offset in range(18)
            ),
        )

    def fake_window(source, track_index, track_start, **kwargs):
        _ = (source, track_index, kwargs)
        decoded_starts.append(track_start)
        return make_result(track_start), None, None, 118

    monkeypatch.setattr(track_decode, "_decode_phase1_track_by_chunks", fake_window)
    monkeypatch.setattr(track_decode, "_decode_phase1_track_window", fake_window)
    monkeypatch.setattr(
        track_decode,
        "_track_good_track_counts",
        lambda blocks, *, block_selection, deps: Counter({42: 10 if blocks[0].normalized_block_number == 100 else 11}),
    )

    result, _carry_top, _carry_frame, next_track_start = track_decode._decode_phase1_track(
        source=FakeSource(),
        track_index=1,
        track_start=100,
        carry_override_top=None,
        carry_decoded_frame=None,
        config=track_decode._TrackDecodePhase1Config(
            bbox=(0, 0, 10, 10),
            row_offset=0,
            row_jitter=0,
            y0_jitter=0,
            col_jitter=0,
            verbose=False,
            very_verbose=False,
            skip_redundant_repeats=False,
            block_selection="vbss",
            force_phase1_window_scan=True,
        ),
        deps=track_decode._TrackDecodePhase1Deps(
            raise_if_cancelled=lambda **kwargs: None,
            decode_track_blocks_from_frames=track_decode._decode_track_blocks_from_frames,
            trim_trailing_non_data_frame_reports=lambda reports: reports,
            repair_track_frame_blocks=lambda blocks, reports: (blocks, reports, ()),
            augment_blocks_with_out_of_range_repair_candidates=lambda blocks, reports: blocks,
            assemble_track_from_blocks=lambda blocks, repair=False, block_selection="vbss": SimpleNamespace(
                raw_track=b""
            ),
            select_best_track_blocks=lambda blocks, block_selection=None: blocks,
            count_raw_bad_selected_blocks=lambda blocks, selected: 0,
            checksum_match_kind=lambda block: "sum",
            decode_track_sectors=lambda raw: (),
            detect_track_nr_from_raw=lambda raw: 42,
        ),
    )

    assert result.start_frame == 106
    assert next_track_start == 124
    assert decoded_starts == [100, 106, 112]
    assert set(result.extra_candidate_blocks_by_track_nr) == {42}


def test_phase1_backward_candidate_requires_cached_frames() -> None:
    class FakeSource(FrameSource):
        scan_mode = "i"

    cached_frames = {frame_number: object() for frame_number in range(87, 118)}

    assert track_decode._phase1_candidate_can_decode_without_backward_load(
        FakeSource(),
        candidate_start=88,
        track_start=100,
        track_stride=18,
        gray_frame_cache=cached_frames,
    )
    assert not track_decode._phase1_candidate_can_decode_without_backward_load(
        FakeSource(),
        candidate_start=88,
        track_start=100,
        track_stride=18,
        gray_frame_cache={},
    )
    assert track_decode._phase1_candidate_can_decode_without_backward_load(
        FakeSource(),
        candidate_start=106,
        track_start=100,
        track_stride=18,
        gray_frame_cache={},
    )


def test_decode_phase1_track_keeps_forward_candidate_for_other_track(monkeypatch) -> None:
    class FakeSource(FrameSource):
        def has_frame(self, n: int) -> bool:
            return 0 <= n < 200

    def make_block(block_number: int) -> DecodedBlock:
        block_high = (block_number >> 8) & 0xFF
        block_low = block_number & 0xFF
        data = b"\x00" * 64
        return DecodedBlock(
            header_sync=MatchResult(HEADERSYNC0, 0),
            checksum=MatchResult((block_high + block_low + sum(data)) & 0xFF, 0),
            block_high=MatchResult(block_high, 0),
            block_low=MatchResult(block_low, 0),
            data=data,
        )

    def make_result(start_frame: int) -> track_decode._TrackDecodeResult:
        detected_track_nr = 43 if start_frame == 106 else 42
        return track_decode._TrackDecodeResult(
            track_index=1,
            start_frame=start_frame,
            sectors=(),
            raw_track=b"",
            blocks=(make_block(start_frame),),
            present_block_count=94,
            missing_block_count=0,
            selected_bad_checksum=0,
            raw_bad_checksum=1,
            selected_sum_checksum=94,
            selected_crc8_checksum=0,
            repair_report=None,
            detected_track_nr=detected_track_nr,
            frame_reports=(track_decode._FrameDecodeBlocks(frame_number=start_frame, start_index=0, blocks=()),),
        )

    monkeypatch.setattr(
        track_decode,
        "_decode_phase1_track_window",
        lambda source, track_index, track_start, **kwargs: (make_result(track_start), None, None, 118),
    )
    monkeypatch.setattr(
        track_decode,
        "_track_good_track_counts",
        lambda blocks, *, block_selection, deps: Counter(
            {43: 11} if blocks[0].normalized_block_number == 106 else {42: 10}
        ),
    )

    result, _carry_top, _carry_frame, _next_track_start = track_decode._decode_phase1_track(
        source=FakeSource(),
        track_index=1,
        track_start=100,
        carry_override_top=None,
        carry_decoded_frame=None,
        config=track_decode._TrackDecodePhase1Config(
            bbox=(0, 0, 10, 10),
            row_offset=0,
            row_jitter=0,
            y0_jitter=0,
            col_jitter=0,
            verbose=False,
            very_verbose=False,
            skip_redundant_repeats=False,
            block_selection="vbss",
            force_phase1_window_scan=True,
        ),
        deps=track_decode._TrackDecodePhase1Deps(
            raise_if_cancelled=lambda **kwargs: None,
            decode_track_blocks_from_frames=track_decode._decode_track_blocks_from_frames,
            trim_trailing_non_data_frame_reports=lambda reports: reports,
            repair_track_frame_blocks=lambda blocks, reports: (blocks, reports, ()),
            augment_blocks_with_out_of_range_repair_candidates=lambda blocks, reports: blocks,
            assemble_track_from_blocks=lambda blocks, repair=False, block_selection="vbss": SimpleNamespace(
                raw_track=b""
            ),
            select_best_track_blocks=lambda blocks, block_selection=None: blocks,
            count_raw_bad_selected_blocks=lambda blocks, selected: 0,
            checksum_match_kind=lambda block: "sum",
            decode_track_sectors=lambda raw: (),
            detect_track_nr_from_raw=lambda raw: 42,
        ),
    )

    assert [candidate.detected_track_nr for candidate in result.extra_track_candidates] == [42, 43]


def test_phase1_candidate_starts_returns_neighbouring_window_offsets() -> None:
    class FakeSource(FrameSource):
        def has_frame(self, n: int) -> bool:
            return 0 <= n < 200

    track_start = 100
    track_stride = 18

    # The neighbour scan always probes ±1/±2 tracks around the base start.
    assert track_decode._phase1_candidate_starts(
        FakeSource(),
        track_start,
        track_stride,
    ) == (88, 94, 106, 112)


def test_phase1_candidate_starts_appends_far_tail_window_at_end_of_scan() -> None:
    class TailSource(FrameSource):
        def has_frame(self, n: int) -> bool:
            # The nominal next-track window (track_start + stride) is missing, so this
            # track sits at the tail of the scan and the far-after window is repeated.
            return n < 118

    track_start = 100
    track_stride = 18

    assert track_decode._phase1_candidate_starts(
        TailSource(),
        track_start,
        track_stride,
    ) == (88, 94, 106, 112, 112)


def test_should_prepend_interlaced_leading_frame_requires_missing_first_half_slot_range() -> None:
    class FakeSource(FrameSource):
        scan_mode = "i"

    def make_block(block_number: int) -> DecodedBlock:
        block_high = (block_number >> 8) & 0xFF
        block_low = block_number & 0xFF
        data = b"\x00" * 64
        return DecodedBlock(
            header_sync=MatchResult(HEADERSYNC0, 0),
            checksum=MatchResult((block_high + block_low + sum(data)) & 0xFF, 0),
            block_high=MatchResult(block_high, 0),
            block_low=MatchResult(block_low, 0),
            data=data,
        )

    assert (
        track_decode._should_prepend_interlaced_leading_frame(
            FakeSource(),
            3997,
            (make_block(8), make_block(9)),
            (make_block(0), make_block(1)),
        )
        is True
    )
    assert (
        track_decode._should_prepend_interlaced_leading_frame(
            FakeSource(),
            3997,
            (make_block(7), make_block(8)),
            (make_block(0), make_block(1)),
        )
        is False
    )
    assert (
        track_decode._should_prepend_interlaced_leading_frame(
            FakeSource(),
            3997,
            (make_block(8), make_block(9)),
            (make_block(4), make_block(5)),
        )
        is False
    )


def _phase_block(block_number: int, *, header_sync: int = HEADERSYNC0, checksum_ok: bool = True) -> DecodedBlock:
    block_high = (block_number >> 8) & 0xFF
    block_low = block_number & 0xFF
    data = b"\x00" * 64
    checksum = (block_high + block_low + sum(data)) & 0xFF
    return DecodedBlock(
        header_sync=MatchResult(header_sync, 0),
        checksum=MatchResult(checksum if checksum_ok else checksum ^ 0x5A, 0),
        block_high=MatchResult(block_high, 0),
        block_low=MatchResult(block_low, 0),
        data=data,
    )


def _garbage_block() -> DecodedBlock:
    return _phase_block(0x1234, header_sync=0x1C8, checksum_ok=False)


def test_rescue_slot_row_phases_replaces_only_verified_blocks():
    from vbsdecode.constants import TRACKSYNC

    bad_five = _phase_block(5, checksum_ok=False)
    good_six = _phase_block(6)
    tracksync = _phase_block(0, header_sync=TRACKSYNC, checksum_ok=False)
    primary = (_garbage_block(), _garbage_block(), _garbage_block(), _garbage_block(), bad_five, good_six, tracksync)
    shifted = {
        # slot 1: number 6 is already usable; slot 4: other number than the valid header; slot 6: sync marker.
        1: (
            _phase_block(1),
            _phase_block(6),
            _garbage_block(),
            _garbage_block(),
            _phase_block(7),
            _garbage_block(),
            _phase_block(9),
        ),
        # slot 2: bad checksum is not a rescue; slot 4: same number with a good checksum.
        -1: (_garbage_block(), _phase_block(2), _phase_block(3, checksum_ok=False), _garbage_block(), _phase_block(5)),
        # slot 0 is already rescued by +1.
        2: (_phase_block(11), _garbage_block(), _garbage_block(), _phase_block(4)),
        -2: (),
    }
    requested: list[int] = []

    def decode_shifted(delta: int):
        requested.append(delta)
        return shifted[delta]

    blocks, displaced = track_decode._rescue_slot_row_phases(primary, decode_shifted=decode_shifted)

    assert requested == [1, -1, 2, -2]
    assert [block.normalized_block_number if block.normalized_checksum_matches else None for block in blocks] == [
        1,
        2,
        None,
        4,
        5,
        6,
        None,
    ]
    assert blocks[2] is primary[2]
    assert blocks[5] is good_six
    assert blocks[6] is tracksync
    assert displaced == (bad_five,)


def test_rescue_slot_row_phases_skips_frames_with_only_filler_slots():
    primary = (_garbage_block(), _garbage_block(), *(_phase_block(number) for number in range(14)))

    def decode_shifted(_delta: int):
        raise AssertionError("two invalid headers are the normal track filler slots")

    blocks, displaced = track_decode._rescue_slot_row_phases(primary, decode_shifted=decode_shifted)

    assert blocks is primary
    assert displaced == ()


def test_apply_slot_row_phase_rescue_loads_shifted_rows_and_keeps_primary_first():
    loaded_tops: list[int] = []
    primary = (_garbage_block(), _garbage_block(), _garbage_block(), _phase_block(3))
    variant = _phase_block(40)

    def build_loaded_frame(frame_number, gray, bbox, *, anchor_xs, already_binary):
        loaded_tops.append(bbox[1])
        return SimpleNamespace(bbox=bbox)

    def decode_frame_blocks(loaded, block_count=None, row_offset=0):
        assert row_offset == 1
        if loaded.bbox[1] == 12:
            return (_phase_block(0), _phase_block(1), _garbage_block())
        return ()

    context = SimpleNamespace(
        decode_options=SimpleNamespace(row_jitter=0, very_verbose=False),
        decode_deps=SimpleNamespace(decode_frame_blocks=decode_frame_blocks),
        source=SimpleNamespace(build_loaded_frame=build_loaded_frame),
        anchor_xs=None,
        is_binary_source=True,
        row_offset=1,
    )
    gray = np.zeros((560, 720), dtype=np.uint8)

    blocks, frame_blocks, _t_decode = track_decode._apply_slot_row_phase_rescue(
        context,
        frame_number=7,
        gray=gray,
        primary_loaded=SimpleNamespace(bbox=(26, 10, 686, 554)),
        primary_blocks=primary,
        frame_blocks=(*primary, variant),
    )

    # One logical row is (554 - 10) / 272 = 2 px, tried as +1, -1, +2, -2 rows.
    assert loaded_tops == [12, 8, 14, 6]
    assert [block.normalized_block_number for block in blocks[:2]] == [0, 1]
    assert blocks[2:] == primary[2:]
    assert frame_blocks == (*blocks, variant)
