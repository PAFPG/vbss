import re
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from vbsdecode.block_decode import DecodedBlock, MatchResult
from vbsdecode.constants import BACKUPSYNC, BLOCKS_PER_FRAME, BYTES_PER_LINE, HEADERSYNC0, TRACKSYNC
from vbsdecode.floppy_restore import BlockSelectionInfo, _slot_overlapping_block_numbers
from vbsdecode.gui import VbsInspector
from vbsdecode.gui_rendering import _render_standard_slot_fill
from vbsdecode.gui_sector_viewer import _selected_blocks_by_number
from vbsdecode.gui_types import (
    EMPTY_SLOT,
    HEADER_DATA_SLOT,
    NON_DATA_SLOT,
    OUT_OF_ORDER_SLOT,
    OUT_OF_RANGE_SLOT,
    SLOT_OK_RGBA,
    SLOT_REPAIRED_RGBA,
    FrameGeometry,
    GotoGroup,
    SlotInfo,
)
from vbsdecode.vbs_dump import VbsDiskDump, VbsFrameReport, VbsFrameSlotError, VbsTrackDump, write_vbs_dump


class _FakeSource:
    def __init__(self, frames: list[int]) -> None:
        self._frames = frames
        self.sync_anchor_xs = None

    def frame_numbers(self) -> list[int]:
        return list(self._frames)

    def load_gray(self, n: int) -> np.ndarray:
        return np.full((4, 4), n, dtype=np.uint8)

    def load_frame(self, n: int, bbox=None):
        return object()

    def set_sync_anchor_xs(self, anchor_xs):
        self.sync_anchor_xs = anchor_xs

    def display_frame_id(self, n: int) -> str:
        return str(n)

    def video_time_seconds(self, n: int):
        return None


def _vbs_block(block_nr: int, *, checksum_ok: bool = True) -> DecodedBlock:
    checksum = block_nr & 0xFF if checksum_ok else ((block_nr + 1) & 0xFF)
    return DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 0),
        checksum=MatchResult(checksum, 0),
        block_high=MatchResult((block_nr >> 8) & 0xFF, 0),
        block_low=MatchResult(block_nr & 0xFF, 0),
        data=b"\x00" * 64,
        data_distances=(0,) * 64,
    )


def _expected_frame_blocks(frame_nr: int, first_data_frame: int, *, checksum_ok: bool = True) -> list[DecodedBlock]:
    frame_offset = (frame_nr - first_data_frame) % 6
    if frame_offset == 0:
        block_nrs = [86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 80, 81, 82, 83, 84, 85]
    else:
        base = (frame_offset - 1) * 16
        block_nrs = [base + 11, base + 12, base + 13, base + 14, base + 15]
        block_nrs.extend(base + slot_index - 5 for slot_index in range(5, BLOCKS_PER_FRAME))
    return [_vbs_block(block_nr, checksum_ok=checksum_ok) for block_nr in block_nrs]


class _Var:
    def __init__(self) -> None:
        self.value = ""

    def set(self, value: str) -> None:
        self.value = value

    def get(self) -> str:
        return self.value


class _FakeTree:
    def __init__(self, selected: str, children: dict[str, tuple[str, ...]]) -> None:
        self.selected = selected
        self.children = children

    def selection(self) -> tuple[str, ...]:
        return (self.selected,)

    def get_children(self, item_id: str | None = None) -> tuple[str, ...]:
        return self.children.get(item_id or "", ())


class _RecordingTree:
    def __init__(self) -> None:
        self.nodes: dict[str, dict[str, object]] = {}
        self.children: dict[str, list[str]] = {"": []}
        self.next_id = 0
        self.selected: str | None = None
        self.focused: str | None = None
        self.seen: list[str] = []
        self.focus_set_calls = 0

    def get_children(self, item_id: str | None = None):
        return tuple(self.children.get(item_id or "", ()))

    def delete(self, item_id: str) -> None:
        parent = self.nodes.get(item_id, {}).get("parent")
        for child_id in list(self.children.get(item_id, ())):
            self.delete(child_id)
        if isinstance(parent, str) and item_id in self.children.get(parent, []):
            self.children[parent].remove(item_id)
        self.children.pop(item_id, None)
        self.nodes.pop(item_id, None)
        if self.selected == item_id:
            self.selected = None
        if self.focused == item_id:
            self.focused = None

    def insert(self, parent: str, index: str, *, text: str, open: bool = False):
        self.next_id += 1
        item_id = f"item-{self.next_id}"
        self.nodes[item_id] = {"parent": parent, "text": text, "open": open}
        self.children.setdefault(parent, []).append(item_id)
        self.children.setdefault(item_id, [])
        return item_id

    def item(self, item_id: str, option: str | None = None, **kwargs):
        if kwargs:
            self.nodes[item_id].update(kwargs)
            return None
        if option is None:
            return self.nodes[item_id]
        return self.nodes[item_id][option]

    def selection(self) -> tuple[str, ...]:
        return (self.selected,) if self.selected is not None else ()

    def selection_set(self, item_id: str) -> None:
        self.selected = item_id

    def focus(self, item_id: str | None = None):
        if item_id is None:
            return self.focused
        self.focused = item_id
        return item_id

    def see(self, item_id: str) -> None:
        self.seen.append(item_id)

    def focus_set(self) -> None:
        self.focus_set_calls += 1


class _FakeTextWidget:
    def __init__(self) -> None:
        self.parts: list[str] = []

    def insert(self, _index, text: str, _tag=None) -> None:
        self.parts.append(text)

    def dump_text(self) -> str:
        return "".join(self.parts)


class _FakeRoot:
    def __init__(self, focused_widget=None) -> None:
        self.focused_widget = focused_widget

    def focus_get(self):
        return self.focused_widget


class _FakeCanvas:
    def __init__(self, bbox, height: int) -> None:
        self._bbox = bbox
        self._height = height
        self.scrollregion = None
        self.moveto_calls: list[float] = []
        self.scroll_calls: list[tuple[int, str]] = []

    def bbox(self, _tag):
        return self._bbox

    def winfo_height(self) -> int:
        return self._height

    def configure(self, **kwargs) -> None:
        self.scrollregion = kwargs.get("scrollregion")

    def yview_moveto(self, value: float) -> None:
        self.moveto_calls.append(value)

    def yview_scroll(self, units: int, what: str) -> None:
        self.scroll_calls.append((units, what))


def test_gui_goto_tree_group_click_does_not_navigate(monkeypatch):
    tuner = VbsInspector(_FakeSource([8, 9, 10]), (0, 0, 10, 10), initial_frame=8)
    tuner._goto_tree = _FakeTree("errors", {"errors": ("child",)})
    tuner._goto_tree_frames["errors"] = 9
    tuner._goto_highlight_slot_idx = 5
    tuner._var_goto_frame = _Var()
    calls = {"goto": 0, "redraw": 0}
    monkeypatch.setattr(tuner, "_do_goto_frame", lambda: calls.__setitem__("goto", calls["goto"] + 1))
    monkeypatch.setattr(tuner, "_redraw", lambda: calls.__setitem__("redraw", calls["redraw"] + 1))

    tuner._on_goto_tree_select()

    assert calls == {"goto": 0, "redraw": 1}
    assert tuner._goto_highlight_slot_idx is None
    assert tuner._var_goto_frame.get() == ""


def test_gui_goto_tree_error_leaf_highlights_slot(monkeypatch):
    tuner = VbsInspector(_FakeSource([8, 9, 10]), (0, 0, 10, 10), initial_frame=8)
    tuner._goto_tree = _FakeTree("leaf", {})
    tuner._goto_tree_frames["leaf"] = 9
    tuner._goto_tree_slots["leaf"] = 12
    tuner._var_goto_frame = _Var()
    calls = {"goto": 0, "detail": 0, "redraw": 0}
    monkeypatch.setattr(tuner, "_do_goto_frame", lambda: calls.__setitem__("goto", calls["goto"] + 1))
    monkeypatch.setattr(tuner, "_update_slot_detail", lambda: calls.__setitem__("detail", calls["detail"] + 1))
    monkeypatch.setattr(tuner, "_redraw", lambda: calls.__setitem__("redraw", calls["redraw"] + 1))

    tuner._on_goto_tree_select()

    assert calls == {"goto": 1, "detail": 1, "redraw": 1}
    assert tuner._var_goto_frame.get() == "9"
    assert tuner._selected_slot_idx == 12
    assert tuner._goto_highlight_slot_idx == 12


def test_render_frame_draws_selected_slot_as_full_width_background():
    from vbsdecode.gui_rendering import RenderFrameOptions, render_frame

    gray = np.zeros((272, 44), dtype=np.uint8)
    slot_infos = [SlotInfo("none", None, 0) for _ in range(BLOCKS_PER_FRAME)]

    image = render_frame(
        RenderFrameOptions(
            gray=gray,
            bbox=(0, 0, 44, 272),
            slot_infos=slot_infos,
            show_slots=True,
            canvas_w=292,
            canvas_h=272,
            selected_slot=1,
            tab_mode="raw",
        )
    )

    assert image.getpixel((2, 20)) != (12, 12, 12)
    assert image.getpixel((20, 20)) != (0, 0, 0)
    assert image.getpixel((290, 20)) != (18, 18, 18)
    assert image.getpixel((20, 50)) == (0, 0, 0)


def test_slot_preview_text_omits_leading_glyphs():
    from vbsdecode.gui_rendering import slot_preview_text

    text, _rgb = slot_preview_text(SlotInfo("ok", 90, HEADERSYNC0))

    assert text == "Block 090"


def test_render_frame_limits_right_panel_to_bbox_height():
    from vbsdecode.gui_rendering import RenderFrameOptions, render_frame

    gray = np.zeros((300, 44), dtype=np.uint8)
    slot_infos = [SlotInfo("none", None, 0) for _ in range(BLOCKS_PER_FRAME)]

    image = render_frame(
        RenderFrameOptions(
            gray=gray,
            bbox=(0, 0, 44, 272),
            slot_infos=slot_infos,
            show_slots=True,
            canvas_w=292,
            canvas_h=300,
            tab_mode="raw",
        )
    )

    assert image.getpixel((290, 271)) != (12, 12, 12)
    assert image.getpixel((290, 285)) == (12, 12, 12)


def test_gui_prefers_cached_header_frame_on_open(monkeypatch):
    monkeypatch.setattr(
        VbsInspector,
        "_load_sequence_cache_entries",
        lambda self: [{"header_frame": 5}],
    )

    tuner = VbsInspector(_FakeSource(list(range(10))), (0, 0, 10, 10), initial_frame=0)

    assert tuner._frame_nr() == 5


@pytest.mark.parametrize(
    "target",
    [{"kind": "frame", "frame": 8}, {"kind": "slot", "frame": 8, "slot": 2}],
)
def test_gui_opens_explicit_frame_target_without_snapping_to_header(monkeypatch, target):
    monkeypatch.setattr(
        VbsInspector,
        "_load_sequence_cache_entries",
        lambda self: [{"header_frame": 5}],
    )

    tuner = VbsInspector(_FakeSource(list(range(10))), (0, 0, 10, 10), initial_frame=0, initial_target=target)

    assert tuner._frame_nr() == 8


def test_gui_uses_fallback_geometry_without_cached_vbss_entries(monkeypatch):
    monkeypatch.setattr(VbsInspector, "_load_sequence_cache_entries", lambda self: [])

    source = _FakeSource([10, 11])
    tuner = VbsInspector(source, (0, 0, 10, 10), initial_frame=10)

    tuner._update_frame_geometry(source.load_gray(10))

    assert tuner._frame_geometry.source == "fallback"
    assert tuner._frame_geometry.bbox == (0, 0, 10, 10)
    assert tuner._frame_geometry.anchor_xs is None
    assert source.sync_anchor_xs is None


def test_gui_does_not_push_refined_header_anchors_into_source(monkeypatch):
    monkeypatch.setattr(
        VbsInspector,
        "_load_sequence_cache_entries",
        lambda self: [
            {
                "sync_frames": [10],
                "anchor_xs": [40, 215, 390, 565],
                "approx_y0": 50,
                "approx_y1": 594,
                "header": {"anchor_xs": [42, 217, 392, 567], "y0": 52, "y1": 596},
                "header_frame": 11,
            }
        ],
    )

    source = _FakeSource([10, 11])
    tuner = VbsInspector(source, (0, 0, 10, 10), initial_frame=10)

    tuner._frame_idx = 0
    tuner._update_frame_geometry(source.load_gray(10))
    assert source.sync_anchor_xs == (40, 215, 390, 565)

    tuner._frame_idx = 1
    tuner._update_frame_geometry(source.load_gray(11))

    assert tuner._frame_geometry.source == "cached header"
    assert tuner._frame_geometry.bbox == (42, 52, 742, 596)
    assert tuner._frame_geometry.anchor_xs == (42, 217, 392, 567)
    assert source.sync_anchor_xs == (42, 217, 392, 567)


def test_gui_update_info_uses_display_frame_id_for_window_title():
    class _Root:
        def __init__(self) -> None:
            self.title_text = ""

        def title(self, text: str) -> None:
            self.title_text = text

    class _InterlacedSource(_FakeSource):
        def display_frame_id(self, n: int) -> str:
            return f"{n // 2}{'A' if n % 2 == 0 else 'B'}"

    source = _InterlacedSource([10])
    tuner = VbsInspector(source, (0, 0, 10, 10), initial_frame=10, vbss_path=Path("001 - Demo.vbss"))
    tuner._root = _Root()
    tuner._var_frame = _Var()
    tuner._frame_geometry = FrameGeometry(bbox=(0, 0, 10, 10), anchor_xs=None, source="fallback")
    tuner._slot_infos = []

    tuner._update_info()

    assert tuner._var_frame.value.startswith("5A")
    assert tuner._root.title_text.startswith("VBS Decode Inspector - 001 - Demo.vbss - frame 5A")


def test_gui_update_info_includes_track_in_frame_fields(monkeypatch):
    tuner = VbsInspector(_FakeSource([10]), (0, 0, 10, 10), initial_frame=10)
    tuner._var_frame = _Var()
    tuner._info_vars = {"track": _Var(), "slots": _Var()}
    tuner._frame_geometry = FrameGeometry(bbox=(0, 0, 10, 10), anchor_xs=None, source="fallback")
    tuner._slot_infos = [SlotInfo("ok", 5, HEADERSYNC0, decoded_block=_vbs_block(5))]
    monkeypatch.setattr(tuner, "_frame_track_context", lambda frame_nr=None: (10, 3))

    tuner._update_info()

    assert "T01.1" in tuner._var_frame.value
    assert tuner._info_vars["track"].value.startswith("T01.1")
    assert "sectors 0033–0043" in tuner._info_vars["track"].value
    assert tuner._info_vars["slots"].value == "OK 1/1   decoded 1/1"


def test_gui_on_key_navigates_by_frame_track_and_repetitions(monkeypatch):
    tuner = VbsInspector(_FakeSource([8, 9, 10]), (0, 0, 10, 10), initial_frame=8)
    tuner._root = _FakeRoot(None)
    steps = []
    monkeypatch.setattr(tuner, "_navigate", steps.append)

    for key, state in (("Left", 0), ("Right", 0), ("Left", 1), ("Right", 1), ("Prior", 0), ("Next", 0)):
        tuner._on_key(SimpleNamespace(keysym=key, state=state, widget=tuner._root))

    assert steps == [-1, 1, -6, 6, -18, 18]


def test_gui_on_key_does_not_analyze_on_enter_outside_goto_tree(monkeypatch):
    tuner = VbsInspector(_FakeSource([8, 9, 10]), (0, 0, 10, 10), initial_frame=8)
    tuner._root = _FakeRoot(None)

    monkeypatch.setattr(
        tuner, "_navigate", lambda delta: (_ for _ in ()).throw(AssertionError("frame navigation should not run"))
    )

    tuner._on_key(SimpleNamespace(keysym="Return", state=0, widget=tuner._root))


def test_gui_header_frame_synthesizes_cached_overlay_slots(monkeypatch):
    monkeypatch.setattr(
        VbsInspector,
        "_load_sequence_cache_entries",
        lambda self: [
            {
                "sync_frames": [10],
                "anchor_xs": [40, 215, 390, 565],
                "approx_y0": 50,
                "approx_y1": 594,
                "header": {
                    "anchor_xs": [42, 217, 392, 567],
                    "y0": 52,
                    "y1": 596,
                    "block_indices": [3, 5, 7, 9],
                    "backupsync_slot": 1,
                    "tracksync_slot": 12,
                },
                "header_frame": 11,
            }
        ],
    )

    tuner = VbsInspector(_FakeSource([10, 11]), (0, 0, 10, 10), initial_frame=11)
    tuner._update_frame_geometry()
    tuner._refresh_stats()

    assert tuner._slot_infos[1].sync_value == BACKUPSYNC
    assert tuner._slot_infos[3].sync_value == HEADER_DATA_SLOT
    assert tuner._slot_infos[5].sync_value == HEADER_DATA_SLOT
    assert tuner._slot_infos[7].sync_value == HEADER_DATA_SLOT
    assert tuner._slot_infos[9].sync_value == HEADER_DATA_SLOT
    assert tuner._slot_infos[12].sync_value == TRACKSYNC


def test_gui_sync_frame_synthesizes_full_frame_tracksync_overlay(monkeypatch):
    monkeypatch.setattr(
        VbsInspector,
        "_load_sequence_cache_entries",
        lambda self: [
            {
                "sync_frames": [10],
                "anchor_xs": [40, 215, 390, 565],
                "approx_y0": 50,
                "approx_y1": 594,
            }
        ],
    )

    tuner = VbsInspector(_FakeSource([10]), (0, 0, 10, 10), initial_frame=10)
    tuner._update_frame_geometry()
    tuner._refresh_stats()

    assert len(tuner._slot_infos) == BLOCKS_PER_FRAME
    assert {info.sync_value for info in tuner._slot_infos} == {TRACKSYNC}


def test_gui_refresh_stats_does_not_borrow_interlaced_pair_payload(monkeypatch):
    class _InterlacedSource(_FakeSource):
        def display_frame_id(self, n: int) -> str:
            return f"{n // 2}{'A' if n % 2 == 0 else 'B'}"

    block = _vbs_block(21, checksum_ok=True)
    monkeypatch.setattr(
        VbsInspector,
        "_load_sequence_cache_entries",
        lambda self: [
            {
                "first_data_frame": 10,
                "data_decode": {"anchor_xs": [0, 14, 28, 42], "y0": 0, "y1": 272, "frames": 2},
                "decode": {"last_frame": 11},
                "_cached_frames": {
                    11: {
                        "track_nr": 1,
                        "slot_infos": [SlotInfo("ok", 21, HEADERSYNC0, decoded_block=block)]
                        + [SlotInfo("none", None, 0)] * 15,
                        "slot_errors": [],
                    },
                },
            }
        ],
    )

    tuner = VbsInspector(_InterlacedSource([10, 11]), (0, 0, 44, 272), initial_frame=10)
    tuner._update_frame_geometry()
    tuner._refresh_stats()

    assert all(info.status == "none" for info in tuner._slot_infos)


def test_gui_goto_frame_accepts_display_frame_id(monkeypatch):
    class _InterlacedSource(_FakeSource):
        def display_frame_id(self, n: int) -> str:
            return f"{n // 2}{'A' if n % 2 == 0 else 'B'}"

    tuner = VbsInspector(_InterlacedSource([10, 11, 12]), (0, 0, 10, 10), initial_frame=10)
    tuner._var_goto_frame = _Var()
    tuner._var_goto_frame.set("5B")
    calls = {"trackbar": 0, "refresh": 0}
    monkeypatch.setattr(tuner, "_sync_trackbar", lambda: calls.__setitem__("trackbar", calls["trackbar"] + 1))
    monkeypatch.setattr(tuner, "_refresh", lambda: calls.__setitem__("refresh", calls["refresh"] + 1))

    tuner._do_goto_frame()

    assert tuner._frame_idx == 1
    assert calls == {"trackbar": 1, "refresh": 1}


def test_gui_builds_error_entries_in_goto_groups(monkeypatch):
    monkeypatch.setattr(
        VbsInspector,
        "_load_sequence_cache_entries",
        lambda self: [
            {
                "header": {"name": "Workbench"},
                "header_frame": 5,
                "first_data_frame": 8,
                "decode": {
                    "error_frames": [
                        {
                            "frame": 9,
                            "total_errors": 3,
                            "missing_slots": 2,
                            "bad_checksum_slots": 1,
                            "out_of_range_slots": 0,
                            "non_data_slots": 0,
                        },
                        {
                            "frame": 12,
                            "total_errors": 1,
                            "missing_slots": 0,
                            "bad_checksum_slots": 0,
                            "out_of_range_slots": 1,
                            "non_data_slots": 0,
                        },
                    ]
                },
            }
        ],
    )

    tuner = VbsInspector(_FakeSource(list(range(20))), (0, 0, 10, 10), initial_frame=0)

    groups = tuner._build_goto_groups()

    assert len(groups) == 1
    assert groups[0].disk_name == "Workbench"
    assert groups[0].error_items == (
        ("Frame 9: 2 missing slots, 1 bad checksum", 9),
        ("Frame 12: 1 out-of-range slot", 12),
    )


def test_gui_reconstructs_error_entries_from_vbss_frame_reports(tmp_path):
    video_path = tmp_path / "tape.avi"
    video_path.write_bytes(b"")
    dump_dir = tmp_path / "tape"
    dump_dir.mkdir()

    blocks = _expected_frame_blocks(105, 100)
    blocks[0] = _vbs_block(11, checksum_ok=False)
    blocks[BLOCKS_PER_FRAME - 1] = _vbs_block(26, checksum_ok=False)
    write_vbs_dump(
        dump_dir / "001 - Test.vbss",
        VbsDiskDump(
            label="Test",
            source_path=str(video_path),
            first_data_frame=100,
            detected_vbs_version="1.0",
            invocation=None,
            video_geometry={"data_decode_bbox": [0, 0, 44, 272], "row_offset": 0},
            tracks=(
                VbsTrackDump(
                    source_track_index=0,
                    start_frame=100,
                    track_nr=0,
                    present_block_count=16,
                    missing_block_count=0,
                    selected_bad_checksum=2,
                    selected_sum_checksum=14,
                    selected_crc8_checksum=0,
                    blocks=tuple(blocks),
                    frame_reports=(
                        VbsFrameReport(
                            frame_number=105,
                            start_index=0,
                            block_count=16,
                            bad_checksum_slots=2,
                            slot_errors=(
                                VbsFrameSlotError("Bad checksum", 0, 11),
                                VbsFrameSlotError("Bad checksum", BLOCKS_PER_FRAME - 1, 26),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )

    source = _FakeSource(list(range(100, 110)))
    source.source_path = video_path
    tuner = VbsInspector(source, (0, 0, 44, 272), initial_frame=100)

    groups = tuner._build_goto_groups()

    assert groups[0].error_items == (("Frame 105: 2 bad checksums", 105),)


def test_gui_uses_serialized_slot_blocks_from_vbss_frame_reports(tmp_path):
    video_path = tmp_path / "tape.avi"
    video_path.write_bytes(b"")
    dump_dir = tmp_path / "tape"
    dump_dir.mkdir()

    misleading_track_blocks = tuple(
        _vbs_block(70 + slot_index, checksum_ok=True) for slot_index in range(BLOCKS_PER_FRAME)
    )
    serialized_slot_blocks = tuple(
        _vbs_block(slot_index if slot_index < BLOCKS_PER_FRAME - 1 else 21, checksum_ok=True)
        for slot_index in range(BLOCKS_PER_FRAME)
    )
    write_vbs_dump(
        dump_dir / "001 - Test.vbss",
        VbsDiskDump(
            label="Test",
            source_path=str(video_path),
            first_data_frame=100,
            detected_vbs_version="1.0",
            invocation=None,
            video_geometry={"data_decode_bbox": [0, 0, 44, 272], "row_offset": 0},
            tracks=(
                VbsTrackDump(
                    source_track_index=0,
                    start_frame=100,
                    track_nr=0,
                    present_block_count=16,
                    missing_block_count=0,
                    selected_bad_checksum=0,
                    selected_sum_checksum=16,
                    selected_crc8_checksum=0,
                    blocks=misleading_track_blocks,
                    frame_reports=(
                        VbsFrameReport(
                            frame_number=100,
                            start_index=0,
                            block_count=16,
                            slot_blocks=serialized_slot_blocks,
                            slot_statuses=("ok",) * BLOCKS_PER_FRAME,
                            slot_block_numbers=tuple(block.normalized_block_number for block in serialized_slot_blocks),
                        ),
                    ),
                ),
            ),
        ),
    )

    source = _FakeSource([100])
    source.source_path = video_path
    tuner = VbsInspector(source, (0, 0, 44, 272), initial_frame=100)

    entries = tuner._load_sequence_cache_entries()
    frame_payload = entries[0]["_cached_frames"][100]
    slot_infos = frame_payload["slot_infos"]

    assert slot_infos[15].block_nr == 21
    assert slot_infos[0].block_nr == 0


def test_gui_uses_slot_error_categories_when_frame_report_has_no_blocks(tmp_path):
    video_path = tmp_path / "tape.avi"
    video_path.write_bytes(b"")
    dump_dir = tmp_path / "tape"
    dump_dir.mkdir()

    write_vbs_dump(
        dump_dir / "001 - Test.vbss",
        VbsDiskDump(
            label="Test",
            source_path=str(video_path),
            first_data_frame=100,
            detected_vbs_version="1.0",
            invocation=None,
            video_geometry={"data_decode_bbox": [0, 0, 44, 272], "row_offset": 0},
            tracks=(
                VbsTrackDump(
                    source_track_index=0,
                    start_frame=100,
                    track_nr=0,
                    present_block_count=0,
                    missing_block_count=94,
                    selected_bad_checksum=0,
                    selected_sum_checksum=0,
                    selected_crc8_checksum=0,
                    blocks=(),
                    frame_reports=(
                        VbsFrameReport(
                            frame_number=100,
                            start_index=0,
                            block_count=0,
                            slot_errors=(
                                VbsFrameSlotError("Empty", 0),
                                VbsFrameSlotError("Non-data", 1),
                                VbsFrameSlotError("Out of range", 2),
                                VbsFrameSlotError("Out of order", 3),
                                VbsFrameSlotError("Unknown", 4),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )

    source = _FakeSource([100])
    source.source_path = video_path
    tuner = VbsInspector(source, (0, 0, 44, 272), initial_frame=100)

    entries = tuner._load_sequence_cache_entries()
    slot_infos = entries[0]["_cached_frames"][100]["slot_infos"]

    assert slot_infos[0].sync_value == EMPTY_SLOT
    assert slot_infos[1].sync_value == NON_DATA_SLOT
    assert slot_infos[2].sync_value == OUT_OF_RANGE_SLOT
    assert slot_infos[3].sync_value == OUT_OF_ORDER_SLOT
    assert slot_infos[4].sync_value == 0


def test_gui_preserves_slot_selection_info_from_vbss(tmp_path):
    video_path = tmp_path / "tape.avi"
    video_path.write_bytes(b"")
    dump_dir = tmp_path / "tape"
    dump_dir.mkdir()

    selection_info = BlockSelectionInfo(
        mode="vbss",
        eligible=True,
        selected=True,
        candidate_count=2,
        candidate_rank=1,
        selection_reason="best score",
        checksum_ok=True,
        checksum_kind="sum",
        checksum_distance=0,
        header_distance=0,
        average_data_distance=0.0,
        plausibility_score=1.0,
    )

    write_vbs_dump(
        dump_dir / "001 - Test.vbss",
        VbsDiskDump(
            label="Test",
            source_path=str(video_path),
            first_data_frame=100,
            detected_vbs_version="2.x+",
            invocation=None,
            video_geometry={"data_decode_bbox": [0, 0, 44, 272], "row_offset": 0},
            tracks=(
                VbsTrackDump(
                    source_track_index=0,
                    start_frame=100,
                    track_nr=0,
                    present_block_count=1,
                    missing_block_count=93,
                    selected_bad_checksum=0,
                    selected_sum_checksum=1,
                    selected_crc8_checksum=0,
                    blocks=(_vbs_block(5, checksum_ok=True),),
                    block_selection="vbss",
                    block_selection_infos=(selection_info,),
                    frame_reports=(
                        VbsFrameReport(
                            frame_number=100,
                            start_index=0,
                            block_count=1,
                        ),
                    ),
                ),
            ),
        ),
    )

    source = _FakeSource([100])
    source.source_path = video_path
    tuner = VbsInspector(source, (0, 0, 44, 272), initial_frame=100)

    entries = tuner._load_sequence_cache_entries()
    slot_infos = entries[0]["_cached_frames"][100]["slot_infos"]

    assert slot_infos[0].selection_info == selection_info


def test_gui_sector_viewer_does_not_reselect_blocks_without_dump_metadata():
    block = _vbs_block(5, checksum_ok=True)
    track = VbsTrackDump(
        source_track_index=0,
        start_frame=100,
        track_nr=0,
        present_block_count=1,
        missing_block_count=93,
        selected_bad_checksum=0,
        selected_sum_checksum=1,
        selected_crc8_checksum=0,
        blocks=(block,),
    )

    assert _selected_blocks_by_number(track) == {}


@pytest.mark.parametrize(
    "mfm_bad,dos_bad,suffix",
    [
        ([], [], ""),
        ([[131, 0]], [], " [MFM]"),
        ([], [[131, 0]], " [DOS]"),
        ([[131, 0]], [[131, 0]], " [MFM, DOS]"),
    ],
)
def test_gui_vbss_goto_tree_loads_sector_verdicts_from_phase2_result(tmp_path, mfm_bad, dos_bad, suffix):
    video_path = tmp_path / "tape.avi"
    video_path.write_bytes(b"")
    dump_dir = tmp_path / "tape"
    dump_dir.mkdir()

    write_vbs_dump(
        dump_dir / "001 - Test.vbss",
        VbsDiskDump(
            label="Test",
            source_path=str(video_path),
            first_data_frame=100,
            detected_vbs_version="1.0",
            invocation=None,
            video_geometry={"data_decode_bbox": [0, 0, 44, 272], "row_offset": 0},
            phase2_result={
                "bad_sectors": [[131, 0]],
                "unconfirmed_sectors": [[131, 4]],
                "mfm_bad_sectors": mfm_bad,
                "dos_bad_sectors": dos_bad,
            },
            tracks=(
                VbsTrackDump(
                    source_track_index=0,
                    start_frame=100,
                    track_nr=131,
                    present_block_count=0,
                    missing_block_count=94,
                    selected_bad_checksum=0,
                    selected_sum_checksum=0,
                    selected_crc8_checksum=0,
                    blocks=(),
                    frame_reports=(
                        VbsFrameReport(frame_number=100, start_index=0, block_count=0, decoded_track_nr=131),
                    ),
                ),
            ),
        ),
    )

    source = _FakeSource([100])
    source.source_path = video_path
    tuner = VbsInspector(source, (0, 0, 44, 272), initial_frame=100)
    tree = _RecordingTree()
    tuner._goto_tree = tree

    tuner._populate_goto_tree()

    root_id = tree.children[""][0]
    root_children = {tree.nodes[item_id]["text"]: item_id for item_id in tree.children[root_id]}
    bad_sectors_id = root_children["Bad sectors (1)"]

    tree.focus(bad_sectors_id)
    tuner._on_goto_tree_open()

    assert [tree.nodes[item_id]["text"] for item_id in tree.children[bad_sectors_id]] == [
        f"Sector 1441  T65.1 s00{suffix}"
    ]
    group = tuner._build_goto_groups()[0]
    assert group.bad_sector_items[0][0] == f"T65.1 sectors 1441{suffix}"
    assert "Unconfirmed sectors by track (1 tracks)" in root_children


def test_gui_vbss_goto_tree_loads_repaired_blocks(tmp_path, monkeypatch):
    video_path = tmp_path / "tape.avi"
    video_path.write_bytes(b"")
    dump_dir = tmp_path / "tape"
    dump_dir.mkdir()
    repaired = replace(_vbs_block(21, checksum_ok=True), repair_actions=("sync", "checksum"))
    slot_blocks = (*(_vbs_block(number) for number in range(3)), repaired)

    write_vbs_dump(
        dump_dir / "001 - Test.vbss",
        VbsDiskDump(
            label="Test",
            source_path=str(video_path),
            first_data_frame=100,
            detected_vbs_version="1.0",
            invocation=None,
            video_geometry={"data_decode_bbox": [0, 0, 44, 272], "row_offset": 0},
            tracks=(
                VbsTrackDump(
                    source_track_index=0,
                    start_frame=100,
                    track_nr=0,
                    present_block_count=1,
                    missing_block_count=93,
                    selected_bad_checksum=0,
                    selected_sum_checksum=0,
                    selected_crc8_checksum=0,
                    blocks=slot_blocks,
                    frame_reports=(
                        VbsFrameReport(
                            frame_number=100,
                            start_index=0,
                            block_count=len(slot_blocks),
                            slot_blocks=slot_blocks,
                            slot_statuses=("ok",) * len(slot_blocks),
                            slot_block_numbers=(0, 1, 2, 21),
                        ),
                    ),
                ),
            ),
        ),
    )

    source = _FakeSource([100])
    source.source_path = video_path
    tuner = VbsInspector(source, (0, 0, 44, 272), initial_frame=100)
    tree = _RecordingTree()
    tuner._goto_tree = tree

    tuner._populate_goto_tree()

    root_id = tree.children[""][0]
    root_children = {tree.nodes[item_id]["text"]: item_id for item_id in tree.children[root_id]}
    repaired_id = root_children["Repaired blocks (1)"]
    track_id = tree.children[repaired_id][0]
    leaf_id = tree.children[track_id][0]

    assert tree.nodes[track_id]["text"] == "T00.0 (1)"
    assert tree.nodes[leaf_id]["text"] == "Frame 100 slot 03 Block 021  candidate; repair=sync, checksum"
    assert tuner._goto_tree_frames[leaf_id] == 100
    assert tuner._goto_tree_slots[leaf_id] == 3
    assert tuner._goto_tree_bad_sectors[leaf_id] == (100, 0, [21])


def test_gui_render_decoded_slot_detail_shows_selection_metrics():
    tuner = VbsInspector(_FakeSource([100]), (0, 0, 44, 272), initial_frame=100)
    block = _vbs_block(21, checksum_ok=True)
    selection_info = BlockSelectionInfo(
        mode="vbss",
        eligible=True,
        selected=True,
        candidate_count=3,
        candidate_rank=1,
        selection_reason="best score",
        checksum_ok=True,
        checksum_kind="sum",
        checksum_distance=0,
        header_distance=0,
        average_data_distance=0.0,
        plausibility_score=1.0,
    )
    widget = _FakeTextWidget()

    tuner._render_decoded_slot_detail(
        widget, SlotInfo("ok", 21, HEADERSYNC0, decoded_block=block, selection_info=selection_info)
    )

    rendered = widget.dump_text()

    assert "Selection" in rendered
    assert "best score" in rendered
    assert "rank" in rendered
    assert re.search(r"^plausibility\s+1\.000$", rendered, flags=re.M)


def test_gui_expands_error_items_from_vbss_slot_errors():
    source = _FakeSource(list(range(30)))
    source.load_frame = lambda frame_nr, bbox=None: (_ for _ in ()).throw(
        AssertionError("GUI must not decode while indexing errors")
    )
    tuner = VbsInspector(source, (90, 90, 100, 100), initial_frame=0)
    label = "Frame 9: 1 bad checksum"
    tuner._goto_error_entries[(8, label, 9)] = {
        "bad_checksum_slots": 1,
        "slot_errors": [{"category": "Bad checksum", "slot_index": 15, "block_number": 21}],
    }

    expanded = tuner._expand_error_items_per_block([(label, 9)], first_data_frame=8)

    assert expanded == [("Bad checksum: Frame 9 slot 15 b021", 9, None, [21], 15)]


def test_gui_expanded_error_items_keep_cached_frame_level_when_slot_details_absent():
    source = _FakeSource(list(range(30)))
    tuner = VbsInspector(source, (90, 90, 100, 100), initial_frame=0)
    label = "Frame 9: cached error"

    expanded = tuner._expand_error_items_per_block([(label, 9)], first_data_frame=8)

    assert expanded == [("Other: Frame 9: cached error", 9, None, None, None)]


def test_gui_expanded_error_items_include_non_tail_slots():
    source = _FakeSource(list(range(30)))
    tuner = VbsInspector(source, (90, 90, 100, 100), initial_frame=0)
    label = "Frame 9: cached non-tail error"
    tuner._goto_error_entries[(8, label, 9)] = {
        "bad_checksum_slots": 1,
        "slot_errors": [{"category": "Bad checksum", "slot_index": 2, "block_number": 13}],
    }

    expanded = tuner._expand_error_items_per_block([(label, 9)], first_data_frame=8)

    assert expanded == [("Bad checksum: Frame 9 slot 02 b013", 9, None, [13], 2)]


def test_gui_expanded_error_items_keep_out_of_order_frame_level():
    source = _FakeSource(list(range(30)))
    tuner = VbsInspector(source, (90, 90, 100, 100), initial_frame=0)
    label = "Frame 9: 16 out-of-order slots"
    tuner._goto_error_entries[(8, label, 9)] = {"out_of_order_slots": 16, "slot_errors": []}

    expanded = tuner._expand_error_items_per_block([(label, 9)], first_data_frame=8)

    assert expanded == [("Out of order: Frame 9: 16 out-of-order slots", 9, None, None, None)]


def test_gui_expanded_error_items_suppress_bad_checksum_for_out_of_range_slot():
    source = _FakeSource(list(range(30)))
    tuner = VbsInspector(source, (90, 90, 100, 100), initial_frame=0)
    label = "Frame 9: duplicate out-of-range classification"
    tuner._goto_error_entries[(8, label, 9)] = {
        "out_of_range_slots": 1,
        "bad_checksum_slots": 1,
        "slot_errors": [
            {"category": "Out of range", "slot_index": 15, "block_number": None},
            {"category": "Bad checksum", "slot_index": 15, "block_number": None},
        ],
    }

    expanded = tuner._expand_error_items_per_block([(label, 9)], first_data_frame=8)

    assert expanded == [("Out of range: Frame 9 slot 15 block ?", 9, None, None, 15)]


def test_gui_expanded_error_items_prefer_dump_block_number_for_out_of_range_slot():
    source = _FakeSource(list(range(30)))
    tuner = VbsInspector(source, (90, 90, 100, 100), initial_frame=0)
    label = "Frame 9: serialized expected block number"
    tuner._goto_error_entries[(8, label, 9)] = {
        "out_of_range_slots": 1,
        "slot_errors": [
            {"category": "Out of range", "slot_index": 15, "block_number": 24},
        ],
    }

    expanded = tuner._expand_error_items_per_block([(label, 9)], first_data_frame=8)

    assert expanded == [("Out of range: Frame 9 slot 15 b024", 9, None, [24], 15)]


def test_gui_expanded_error_items_display_dump_slot_entries_verbatim():
    source = _FakeSource(list(range(30)))
    tuner = VbsInspector(source, (90, 90, 100, 100), initial_frame=0)
    label = "Frame 9: duplicate tail error"
    tuner._goto_error_entries[(8, label, 9)] = {
        "bad_checksum_slots": 2,
        "slot_errors": [
            {"category": "Bad checksum", "slot_index": 14, "block_number": 93},
            {"category": "Bad checksum", "slot_index": 15, "block_number": 93},
        ],
    }

    expanded = tuner._expand_error_items_per_block([(label, 9)], first_data_frame=8)

    assert expanded == [
        ("Bad checksum: Frame 9 slot 14 b093", 9, None, [93], 14),
        ("Bad checksum: Frame 9 slot 15 b093", 9, None, [93], 15),
    ]


def test_gui_expanded_error_items_include_empty_and_tracksync_categories():
    source = _FakeSource(list(range(30)))
    tuner = VbsInspector(source, (90, 90, 100, 100), initial_frame=0)
    label = "Frame 9: 1 empty slot, 1 TRACKSYNC slot"
    tuner._goto_error_entries[(8, label, 9)] = {
        "empty_slots": 1,
        "tracksync_slots": 1,
        "slot_errors": [
            {"category": "Empty", "slot_index": 14, "block_number": None},
            {"category": "Tracksync", "slot_index": 15, "block_number": None},
        ],
    }

    expanded = tuner._expand_error_items_per_block([(label, 9)], first_data_frame=8)

    assert expanded == [
        ("Empty: Frame 9 slot 14 block ?", 9, None, None, 14),
        ("Tracksync: Frame 9 slot 15 block ?", 9, None, None, 15),
    ]


def test_gui_expanded_error_items_deduplicate_identical_slot_entries():
    source = _FakeSource(list(range(30)))
    tuner = VbsInspector(source, (90, 90, 100, 100), initial_frame=0)
    label = "Frame 9: duplicated bad checksum"
    tuner._goto_error_entries[(8, label, 9)] = {
        "bad_checksum_slots": 2,
        "slot_errors": [
            {"category": "Bad checksum", "slot_index": 15, "block_number": 21},
            {"category": "Bad checksum", "slot_index": 15, "block_number": 21},
        ],
    }

    expanded = tuner._expand_error_items_per_block([(label, 9)], first_data_frame=8)

    assert expanded == [("Bad checksum: Frame 9 slot 15 b021", 9, None, [21], 15)]


def test_gui_goto_tree_leaf_selection_uses_expanded_slot_metadata(monkeypatch):
    tuner = VbsInspector(_FakeSource([8, 9, 10]), (0, 0, 10, 10), initial_frame=8)
    tree = _RecordingTree()
    tuner._goto_tree = tree
    tuner._var_goto_frame = _Var()
    monkeypatch.setattr(
        tuner,
        "_build_goto_groups",
        lambda: [
            GotoGroup(
                disk_name="Disk",
                root_frame=8,
                first_data_frame=8,
                items=(),
                error_items=(("Frame 9", 9),),
            )
        ],
    )
    monkeypatch.setattr(
        tuner,
        "_cached_expanded_error_items",
        lambda error_items, first_data_frame: [("Bad checksum: Frame 9 b021", 9, 0, [21], 10)],
    )
    calls = {"goto": 0, "detail": 0, "redraw": 0}
    monkeypatch.setattr(tuner, "_do_goto_frame", lambda: calls.__setitem__("goto", calls["goto"] + 1))
    monkeypatch.setattr(tuner, "_update_slot_detail", lambda: calls.__setitem__("detail", calls["detail"] + 1))
    monkeypatch.setattr(tuner, "_redraw", lambda: calls.__setitem__("redraw", calls["redraw"] + 1))

    tuner._populate_goto_tree()

    root_id = tree.children[""][0]
    errors_id = next(item_id for item_id in tree.children[root_id] if tree.nodes[item_id]["text"] == "Errors (1)")
    category_id = tree.children[errors_id][0]
    track_id = tree.children[category_id][0]
    leaf_id = tree.children[track_id][0]
    tree.selection_set(leaf_id)

    assert tuner._goto_tree_slots[leaf_id] == 10

    tuner._on_goto_tree_select()

    assert calls == {"goto": 1, "detail": 1, "redraw": 1}
    assert tuner._selected_slot_idx == 10
    assert tuner._goto_highlight_slot_idx == 10


def test_gui_goto_tree_keeps_tracksync_and_unknown_outside_errors(monkeypatch):
    tuner = VbsInspector(_FakeSource([8, 9, 10]), (0, 0, 10, 10), initial_frame=8)
    tree = _RecordingTree()
    tuner._goto_tree = tree
    monkeypatch.setattr(
        tuner,
        "_build_goto_groups",
        lambda: [
            GotoGroup(
                disk_name="Disk",
                root_frame=8,
                first_data_frame=8,
                items=(),
                error_items=(("Frame 9", 9),),
            )
        ],
    )
    monkeypatch.setattr(
        tuner,
        "_cached_expanded_error_items",
        lambda error_items, first_data_frame: [
            ("Bad checksum: Frame 9 slot 10 b021", 9, 0, [21]),
            ("Tracksync: Frame 9 slot 11 block ?", 9, 0, None),
            ("Unknown: Frame 9 slot 12 block ?", 9, 0, None),
        ],
    )

    tuner._populate_goto_tree()

    root_id = tree.children[""][0]
    root_children = {tree.nodes[item_id]["text"]: item_id for item_id in tree.children[root_id]}
    assert set(root_children) == {"Errors (1)", "Tracksync (1)", "Unknown (1)"}
    errors_children = [tree.nodes[item_id]["text"] for item_id in tree.children[root_children["Errors (1)"]]]
    assert errors_children == ["Bad checksum (1)"]
    tracksync_children = [tree.nodes[item_id]["text"] for item_id in tree.children[root_children["Tracksync (1)"]]]
    unknown_children = [tree.nodes[item_id]["text"] for item_id in tree.children[root_children["Unknown (1)"]]]
    assert tracksync_children == ["T00.0 (1)"]
    assert unknown_children == ["T00.0 (1)"]
    tracksync_track_id = tree.children[root_children["Tracksync (1)"]][0]
    unknown_track_id = tree.children[root_children["Unknown (1)"]][0]
    assert [tree.nodes[item_id]["text"] for item_id in tree.children[tracksync_track_id]] == ["Frame 9 slot 11 block ?"]
    assert [tree.nodes[item_id]["text"] for item_id in tree.children[unknown_track_id]] == ["Frame 9 slot 12 block ?"]


def test_gui_goto_tree_keeps_other_non_bad_checksum_categories_outside_errors(monkeypatch):
    tuner = VbsInspector(_FakeSource([8, 9, 10]), (0, 0, 10, 10), initial_frame=8)
    tree = _RecordingTree()
    tuner._goto_tree = tree
    monkeypatch.setattr(
        tuner,
        "_build_goto_groups",
        lambda: [
            GotoGroup(
                disk_name="Disk",
                root_frame=8,
                first_data_frame=8,
                items=(),
                error_items=(("Frame 9", 9),),
            )
        ],
    )
    monkeypatch.setattr(
        tuner,
        "_cached_expanded_error_items",
        lambda error_items, first_data_frame: [
            ("Bad checksum: Frame 9 slot 10 b021", 9, 0, [21]),
            ("Empty: Frame 9 slot 11 block ?", 9, 0, None),
            ("Non-data: Frame 9 slot 12 block ?", 9, 0, None),
            ("Out of range: Frame 9 slot 13 block ?", 9, 0, None),
            ("Out of order: Frame 9 slot 14 block ?", 9, 0, None),
        ],
    )

    tuner._populate_goto_tree()

    root_id = tree.children[""][0]
    root_children = {tree.nodes[item_id]["text"]: item_id for item_id in tree.children[root_id]}

    assert set(root_children) == {"Errors (1)", "Empty (1)", "Non-data (1)", "Out of range (1)", "Out of order (1)"}
    for section in ("Empty (1)", "Non-data (1)", "Out of range (1)", "Out of order (1)"):
        track_children = [tree.nodes[item_id]["text"] for item_id in tree.children[root_children[section]]]
        assert track_children == ["T00.0 (1)"]


def test_gui_goto_tree_groups_missing_and_bad_sectors_by_track(monkeypatch):
    tuner = VbsInspector(_FakeSource([8, 9, 10, 26]), (0, 0, 10, 10), initial_frame=8)
    tree = _RecordingTree()
    tuner._goto_tree = tree
    monkeypatch.setattr(
        tuner, "_cached_frame_payload", lambda frame_nr: {9: {"track_nr": 0}, 26: {"track_nr": 1}}.get(frame_nr)
    )
    monkeypatch.setattr(
        tuner,
        "_build_goto_groups",
        lambda: [
            GotoGroup(
                disk_name="Disk",
                root_frame=8,
                first_data_frame=8,
                items=(),
                missing_items=(("Frame 9: 1 missing slot", 9), ("Frame 27: 2 missing slots", 26)),
                bad_sector_items=(("T00.0 sectors 1", 8, 0, [1]), ("T01.0 sectors 22", 26, 2, [0])),
            )
        ],
    )

    tuner._populate_goto_tree()

    root_id = tree.children[""][0]
    root_children = {tree.nodes[item_id]["text"]: item_id for item_id in tree.children[root_id]}
    missing_id = root_children["Missing slots/frames (2)"]
    bad_id = root_children["Bad sectors by track (2 tracks)"]
    assert "Bad sectors (2)" in root_children
    assert [tree.nodes[item_id]["text"] for item_id in tree.children[missing_id]] == ["T00.0 (1)", "T00.1 (1)"]
    assert [tree.nodes[item_id]["text"] for item_id in tree.children[bad_id]] == ["T00.0 (1)", "T01.0 (1)"]


def test_gui_goto_tree_populates_bad_sectors_lazily_and_clears_on_close(monkeypatch):
    tuner = VbsInspector(_FakeSource([8, 9, 10, 26]), (0, 0, 10, 10), initial_frame=8)
    monkeypatch.setattr(
        tuner,
        "_load_sequence_cache_entries",
        lambda: [{"first_data_frame": 8, "sector_numbers": {0: tuple(range(11)), 2: tuple(range(11))}}],
    )
    tree = _RecordingTree()
    tuner._goto_tree = tree
    monkeypatch.setattr(
        tuner,
        "_build_goto_groups",
        lambda: [
            GotoGroup(
                disk_name="Disk",
                root_frame=8,
                first_data_frame=8,
                items=(),
                bad_sector_items=(("T00.0 sectors 1", 8, 0, [1]), ("T01.0 sectors 22", 26, 2, [0])),
            )
        ],
    )

    tuner._populate_goto_tree()

    root_id = tree.children[""][0]
    root_children = {tree.nodes[item_id]["text"]: item_id for item_id in tree.children[root_id]}
    bad_sectors_id = root_children["Bad sectors (2)"]
    assert [tree.nodes[item_id]["text"] for item_id in tree.children[bad_sectors_id]] == [
        "Expand to load bad sectors..."
    ]

    tree.focus(bad_sectors_id)
    tuner._on_goto_tree_open()

    sector_labels = [tree.nodes[item_id]["text"] for item_id in tree.children[bad_sectors_id]]
    assert sector_labels == ["Sector 0001  T00.0 s01", "Sector 0022  T01.0 s00"]
    first_sector_id = tree.children[bad_sectors_id][0]
    assert tuner._goto_tree_bad_sectors[first_sector_id] == (8, 0, list(_slot_overlapping_block_numbers(1)))

    tree.focus(first_sector_id)
    tuner._on_goto_tree_open()

    block_labels = [tree.nodes[item_id]["text"] for item_id in tree.children[first_sector_id]]
    assert block_labels == [f"Block {block_nr:03d}" for block_nr in _slot_overlapping_block_numbers(1)]

    tree.focus(bad_sectors_id)
    tuner._on_goto_tree_close()

    assert [tree.nodes[item_id]["text"] for item_id in tree.children[bad_sectors_id]] == [
        "Expand to load bad sectors..."
    ]


def test_gui_goto_tree_populates_sectors_lazily_and_clears_on_close(monkeypatch):
    tuner = VbsInspector(_FakeSource([8, 9, 10]), (0, 0, 10, 10), initial_frame=8)
    monkeypatch.setattr(
        tuner,
        "_load_sequence_cache_entries",
        lambda: [{"first_data_frame": 8, "sector_numbers": {0: tuple(range(11))}}],
    )
    tree = _RecordingTree()
    tuner._goto_tree = tree
    monkeypatch.setattr(
        tuner,
        "_build_goto_groups",
        lambda: [
            GotoGroup(
                disk_name="Disk",
                root_frame=8,
                first_data_frame=8,
                items=(),
                sector_track_frames=((0, 8),),
            )
        ],
    )

    tuner._populate_goto_tree()

    root_id = tree.children[""][0]
    root_children = {tree.nodes[item_id]["text"]: item_id for item_id in tree.children[root_id]}
    sectors_id = root_children["Sectors (11)"]
    assert [tree.nodes[item_id]["text"] for item_id in tree.children[sectors_id]] == ["Expand to load sectors..."]

    tree.focus(sectors_id)
    tuner._on_goto_tree_open()

    sector_labels = [tree.nodes[item_id]["text"] for item_id in tree.children[sectors_id]]
    assert len(sector_labels) == 11
    assert sector_labels[0] == "Sector 0000  T00.0 s00"
    first_sector_id = tree.children[sectors_id][0]
    assert tuner._goto_tree_bad_sectors[first_sector_id] == (8, 0, list(range(9)))

    tree.focus(first_sector_id)
    tuner._on_goto_tree_open()

    block_labels = [tree.nodes[item_id]["text"] for item_id in tree.children[first_sector_id]]
    assert block_labels == [f"Block {block_nr:03d}" for block_nr in range(9)]

    tree.focus(first_sector_id)
    tuner._on_goto_tree_close()
    assert [tree.nodes[item_id]["text"] for item_id in tree.children[first_sector_id]] == ["Expand to load blocks..."]

    tree.focus(sectors_id)
    tuner._on_goto_tree_close()
    assert [tree.nodes[item_id]["text"] for item_id in tree.children[sectors_id]] == ["Expand to load sectors..."]


def test_gui_move_goto_tree_selection_moves_to_next_visible_item(monkeypatch):
    tuner = VbsInspector(_FakeSource([8, 9, 10]), (0, 0, 10, 10), initial_frame=8)
    tree = _RecordingTree()
    tuner._goto_tree = tree
    tuner._var_goto_frame = _Var()

    root_id = tree.insert("", "end", text="Disk", open=True)
    section_id = tree.insert(root_id, "end", text="Tracksync (2)", open=True)
    track_id = tree.insert(section_id, "end", text="T00.0 (2)", open=True)
    first_leaf = tree.insert(track_id, "end", text="Frame 9 slot 10 block ?")
    second_leaf = tree.insert(track_id, "end", text="Frame 9 slot 11 block ?")
    tree.selection_set(first_leaf)

    tuner._goto_tree_frames[first_leaf] = 9
    tuner._goto_tree_frames[second_leaf] = 10

    calls = {"goto": 0, "redraw": 0}
    monkeypatch.setattr(tuner, "_do_goto_frame", lambda: calls.__setitem__("goto", calls["goto"] + 1))
    monkeypatch.setattr(tuner, "_redraw", lambda: calls.__setitem__("redraw", calls["redraw"] + 1))

    result = tuner._move_goto_tree_selection(1)

    assert result == "break"
    assert tree.selection() == (second_leaf,)
    assert tree.focused == second_leaf
    assert tree.seen == [second_leaf]
    assert tuner._var_goto_frame.get() == "10"
    assert calls == {"goto": 1, "redraw": 1}


def test_gui_on_key_routes_up_down_to_goto_tree_when_tree_has_focus(monkeypatch):
    tuner = VbsInspector(_FakeSource([8, 9, 10]), (0, 0, 10, 10), initial_frame=8)
    tree = _RecordingTree()
    tuner._goto_tree = tree
    tuner._root = _FakeRoot(tree)

    calls: list[int] = []
    monkeypatch.setattr(tuner, "_move_goto_tree_selection", lambda delta, event=None: calls.append(delta) or "break")
    monkeypatch.setattr(
        tuner, "_navigate", lambda delta: (_ for _ in ()).throw(AssertionError("frame navigation should not run"))
    )

    tuner._on_key(SimpleNamespace(keysym="Down", state=0, widget=tuner._root))
    tuner._on_key(SimpleNamespace(keysym="Up", state=0, widget=tuner._root))

    assert calls == [1, -1]


def test_gui_on_key_routes_enter_to_goto_tree_when_tree_has_focus(monkeypatch):
    tuner = VbsInspector(_FakeSource([8, 9, 10]), (0, 0, 10, 10), initial_frame=8)
    tree = _RecordingTree()
    tuner._goto_tree = tree
    tuner._root = _FakeRoot(tree)

    calls = {"activate": 0}
    monkeypatch.setattr(
        tuner,
        "_activate_goto_tree_selection",
        lambda event=None: calls.__setitem__("activate", calls["activate"] + 1) or "break",
    )

    tuner._on_key(SimpleNamespace(keysym="Return", state=0, widget=tuner._root))

    assert calls == {"activate": 1}


def test_gui_activate_goto_tree_selection_opens_comparison_for_bad_checksum_leaf(monkeypatch):
    tuner = VbsInspector(_FakeSource([8, 9, 10]), (0, 0, 10, 10), initial_frame=8)
    tree = _RecordingTree()
    tuner._goto_tree = tree

    leaf_id = tree.insert("", "end", text="Frame 9 slot 10 b021")
    tree.selection_set(leaf_id)
    tuner._goto_tree_frames[leaf_id] = 9
    tuner._goto_tree_slots[leaf_id] = 10
    tuner._goto_tree_bad_sectors[leaf_id] = (8, 0, [21])

    targets = [
        {
            "label": "Bad checksum: Frame 9 slot 10 b021",
            "frame_nr": 9,
            "first_data_frame": 8,
            "track_nr": 0,
            "block_nrs": [21],
        }
    ]
    monkeypatch.setattr(tuner, "_comparison_error_targets_from_goto", lambda: list(targets))

    captured = {}

    def _fake_target_index(found_targets, first_data_frame, track_nr, block_nrs, frame_nr):
        captured["target_index_args"] = (found_targets, first_data_frame, track_nr, block_nrs, frame_nr)
        return 0

    def _fake_show(
        first_data_frame,
        track_nr,
        block_nrs,
        *,
        initial_frame_nr=None,
        initial_slot_idx=None,
        target_index=None,
        targets=None,
    ):
        captured["show_args"] = {
            "first_data_frame": first_data_frame,
            "track_nr": track_nr,
            "block_nrs": block_nrs,
            "initial_frame_nr": initial_frame_nr,
            "initial_slot_idx": initial_slot_idx,
            "target_index": target_index,
            "targets": targets,
        }

    monkeypatch.setattr(tuner, "_comparison_target_index_for", _fake_target_index)
    monkeypatch.setattr(tuner, "_show_bad_sector_comparison", _fake_show)

    result = tuner._activate_goto_tree_selection()

    assert result == "break"
    assert captured["target_index_args"] == (targets, 8, 0, [21], 9)
    assert captured["show_args"] == {
        "first_data_frame": 8,
        "track_nr": 0,
        "block_nrs": [21],
        "initial_frame_nr": 9,
        "initial_slot_idx": 10,
        "target_index": 0,
        "targets": targets,
    }


def test_gui_goto_tree_leaf_selection_restores_tree_focus_after_goto(monkeypatch):
    tuner = VbsInspector(_FakeSource([8, 9, 10]), (0, 0, 10, 10), initial_frame=8)
    tree = _RecordingTree()
    tuner._goto_tree = tree
    tuner._var_goto_frame = _Var()
    tuner._root = _FakeRoot(None)

    leaf_id = tree.insert("", "end", text="Frame 9 slot 10 block ?")
    tree.selection_set(leaf_id)
    tuner._goto_tree_frames[leaf_id] = 9

    def _fake_do_goto_frame() -> None:
        tuner._root.focused_widget = tuner._root

    monkeypatch.setattr(tuner, "_do_goto_frame", _fake_do_goto_frame)
    monkeypatch.setattr(tuner, "_redraw", lambda: None)

    tuner._on_goto_tree_select()

    assert tree.focus_set_calls >= 2


def test_gui_comparison_overlay_options_default_to_ok_and_current_entries():
    tuner = VbsInspector(_FakeSource([8, 9, 10]), (0, 0, 10, 10), initial_frame=8)
    tuner._set_comparison_content(
        [
            {"label": "Rep 1  F9  slot 10  b021  BAD", "tag": "bad"},
            {"label": "Rep 2  F15  slot 10  b021  OK", "tag": "ok"},
            {"label": "Rep 3  F21  slot 10  b021  BAD", "tag": "bad"},
        ],
        selected_index=2,
        targets=[],
        target_index=None,
    )

    assert tuner._comparison_overlay_option_labels() == [
        "00: Rep 1  F9  slot 10  b021  BAD",
        "01: Rep 2  F15  slot 10  b021  OK",
        "02: Rep 3  F21  slot 10  b021  BAD",
    ]
    assert tuner._comparison_overlay_indices() == (1, 2)
    assert tuner._comparison_overlay_option_index("02: Rep 3") == 2
    assert tuner._comparison_overlay_option_index("99: missing") is None


def test_gui_comparison_overlay_preview_height_uses_available_canvas_height():
    tuner = VbsInspector(_FakeSource([8, 9, 10]), (0, 0, 10, 10), initial_frame=8)

    tuner._comparison_canvas_h = 660
    assert tuner._comparison_overlay_preview_height() == 520

    tuner._comparison_canvas_h = 180
    assert tuner._comparison_overlay_preview_height() == 96


def test_gui_comparison_overlay_zoom_refreshes_only_preview(monkeypatch):
    tuner = VbsInspector(_FakeSource([8, 9, 10]), (0, 0, 10, 10), initial_frame=8)
    tuner._comparison_entries = [{"label": "Rep 1", "tag": "bad", "image": Image.new("L", (44, 17), 128)}]
    tuner._comparison_view_mode = "overlay"
    tuner._comparison_index = 0

    calls = {"preview": 0, "full": 0}
    monkeypatch.setattr(
        VbsInspector, "_render_comparison_preview_only", lambda self: calls.__setitem__("preview", calls["preview"] + 1)
    )
    monkeypatch.setattr(
        VbsInspector, "_render_comparison_views", lambda self: calls.__setitem__("full", calls["full"] + 1)
    )

    event = type("_Event", (), {"x": 10, "y": 5, "delta": 120})()
    tuner._comparison_zoom_at(event, 1.25, 220, 120)

    assert calls == {"preview": 1, "full": 0}


def test_gui_comparison_stacked_preview_height_grows_with_zoom():
    tuner = VbsInspector(_FakeSource([8, 9, 10]), (0, 0, 10, 10), initial_frame=8)
    entry = {"image": Image.new("L", (44, 17), 128)}

    tuner._comparison_canvas_w = 220
    tuner._comparison_zoom = 1.0
    assert tuner._comparison_stacked_preview_height(entry) == 96

    tuner._comparison_zoom = 2.0
    assert tuner._comparison_stacked_preview_height(entry) == 170


def test_gui_comparison_stacked_zoom_refreshes_only_preview(monkeypatch):
    tuner = VbsInspector(_FakeSource([8, 9, 10]), (0, 0, 10, 10), initial_frame=8)
    tuner._comparison_entries = [{"label": "Rep 1", "tag": "bad", "image": Image.new("L", (44, 17), 128)}]
    tuner._comparison_view_mode = "stacked"
    tuner._comparison_index = 0

    calls = {"preview": 0, "full": 0}
    monkeypatch.setattr(
        VbsInspector, "_render_comparison_preview_only", lambda self: calls.__setitem__("preview", calls["preview"] + 1)
    )
    monkeypatch.setattr(
        VbsInspector, "_render_comparison_views", lambda self: calls.__setitem__("full", calls["full"] + 1)
    )

    event = type("_Event", (), {"x": 10, "y": 5, "delta": 120})()
    tuner._comparison_zoom_at(event, 1.25, 220, 120)

    assert calls == {"preview": 1, "full": 0}


def test_gui_comparison_scroll_disabled_when_content_fits():
    tuner = VbsInspector(_FakeSource([8, 9, 10]), (0, 0, 10, 10), initial_frame=8)
    tuner._comparison_content_canvas = _FakeCanvas((0, 0, 100, 120), 400)

    assert tuner._comparison_content_overflows() is False

    tuner._scroll_comparison_content(120)
    tuner._update_comparison_scrollregion_now(preserve_yview=(0.4, 0.8))

    assert tuner._comparison_content_canvas.scroll_calls == []
    assert tuner._comparison_content_canvas.moveto_calls == [0.0]


def test_gui_comparison_scroll_enabled_when_content_overflows():
    tuner = VbsInspector(_FakeSource([8, 9, 10]), (0, 0, 10, 10), initial_frame=8)
    tuner._comparison_content_canvas = _FakeCanvas((0, 0, 100, 520), 400)

    assert tuner._comparison_content_overflows() is True

    tuner._scroll_comparison_content(120)
    tuner._update_comparison_scrollregion_now(preserve_yview=(0.4, 0.8))

    assert tuner._comparison_content_canvas.scroll_calls == [(-1, "units")]
    assert tuner._comparison_content_canvas.moveto_calls == [0.4]


def test_gui_vbss_last_frame_uses_last_frame_report(tmp_path):
    video_path = tmp_path / "tape.avi"
    video_path.write_bytes(b"")
    dump_dir = tmp_path / "tape"
    dump_dir.mkdir()
    write_vbs_dump(
        dump_dir / "001 - Test.vbss",
        VbsDiskDump(
            label="Test",
            source_path=str(video_path),
            first_data_frame=6086,
            detected_vbs_version="1.0",
            invocation=None,
            video_geometry={"data_decode_bbox": [0, 0, 44, 272], "row_offset": 0},
            tracks=(
                VbsTrackDump(
                    source_track_index=0,
                    start_frame=6102,
                    track_nr=0,
                    present_block_count=0,
                    missing_block_count=94,
                    selected_bad_checksum=0,
                    selected_sum_checksum=0,
                    selected_crc8_checksum=0,
                    blocks=(),
                    frame_reports=(
                        VbsFrameReport(frame_number=6102, start_index=0, block_count=16),
                        VbsFrameReport(frame_number=6119, start_index=0, block_count=16),
                    ),
                ),
            ),
        ),
    )

    source = _FakeSource(list(range(6086, 6120)))
    source.source_path = video_path
    tuner = VbsInspector(source, (0, 0, 44, 272), initial_frame=6103)

    entries = tuner._load_sequence_cache_entries()

    assert entries[0]["decode"]["last_frame"] == 6119


def test_gui_vbss_shows_dump_three_bad_candidates_category(tmp_path):
    video_path = tmp_path / "tape.avi"
    video_path.write_bytes(b"")
    dump_dir = tmp_path / "tape"
    dump_dir.mkdir()

    filler = _vbs_block(7, checksum_ok=True)
    bad_a = _vbs_block(41, checksum_ok=False)
    bad_b = DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 0),
        checksum=MatchResult(42, 0),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(41, 0),
        data=(b"\x00" * 38) + bytes([0x93]) + (b"\x00" * 15) + bytes([0xCB]) + (b"\x00" * 9),
        data_distances=(0,) * 64,
    )
    bad_c = DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 0),
        checksum=MatchResult(98, 0),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(41, 0),
        data=bytes([index ^ 0x55 for index in range(64)]),
        data_distances=(0,) * 64,
    )

    frame0_blocks = (filler,) * 14 + (bad_a, filler)
    frame1_blocks = (filler,) * 14 + (bad_b, filler)
    frame2_blocks = (filler,) * 14 + (bad_c, filler)

    write_vbs_dump(
        dump_dir / "001 - Test.vbss",
        VbsDiskDump(
            label="Test",
            source_path=str(video_path),
            first_data_frame=100,
            detected_vbs_version="1.0",
            invocation=None,
            video_geometry={"data_decode_bbox": [0, 0, 44, 272], "row_offset": 0},
            tracks=(
                VbsTrackDump(
                    source_track_index=0,
                    start_frame=100,
                    track_nr=0,
                    present_block_count=93,
                    missing_block_count=1,
                    selected_bad_checksum=1,
                    selected_sum_checksum=0,
                    selected_crc8_checksum=0,
                    blocks=frame0_blocks + frame1_blocks + frame2_blocks,
                    frame_reports=(
                        VbsFrameReport(
                            frame_number=100,
                            start_index=0,
                            block_count=16,
                            bad_checksum_slots=1,
                            slot_errors=(
                                VbsFrameSlotError("Bad checksum", 14, 41),
                                VbsFrameSlotError("3 bad candidates", 14, 41),
                            ),
                        ),
                        VbsFrameReport(
                            frame_number=106,
                            start_index=16,
                            block_count=16,
                            bad_checksum_slots=1,
                            slot_errors=(
                                VbsFrameSlotError("Bad checksum", 14, 41),
                                VbsFrameSlotError("3 bad candidates", 14, 41),
                            ),
                        ),
                        VbsFrameReport(
                            frame_number=112,
                            start_index=32,
                            block_count=16,
                            bad_checksum_slots=1,
                            slot_errors=(
                                VbsFrameSlotError("Bad checksum", 14, 41),
                                VbsFrameSlotError("3 bad candidates", 14, 41),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )

    source = _FakeSource(list(range(100, 113)))
    source.source_path = video_path
    tuner = VbsInspector(source, (0, 0, 44, 272), initial_frame=100)

    entries = tuner._load_sequence_cache_entries()
    error_frames = entries[0]["decode"]["error_frames"]

    assert len(error_frames) == 3
    for frame_entry in error_frames:
        categories = [slot_error["category"] for slot_error in frame_entry["slot_errors"]]
        assert categories == ["Bad checksum", "3 bad candidates"]


def test_gui_vbss_shows_dump_two_bad_candidates_category(tmp_path):
    video_path = tmp_path / "tape.avi"
    video_path.write_bytes(b"")
    dump_dir = tmp_path / "tape"
    dump_dir.mkdir()

    filler = _vbs_block(7, checksum_ok=True)
    bad_a = _vbs_block(41, checksum_ok=False)
    bad_b = DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 0),
        checksum=MatchResult(18, 0),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(41, 0),
        data=bytes([index ^ 0x33 for index in range(64)]),
        data_distances=(0,) * 64,
    )

    frame0_blocks = (filler,) * 14 + (bad_a, filler)
    frame1_blocks = (filler,) * 14 + (bad_b, filler)

    write_vbs_dump(
        dump_dir / "001 - Test.vbss",
        VbsDiskDump(
            label="Test",
            source_path=str(video_path),
            first_data_frame=100,
            detected_vbs_version="1.0",
            invocation=None,
            video_geometry={"data_decode_bbox": [0, 0, 44, 272], "row_offset": 0},
            tracks=(
                VbsTrackDump(
                    source_track_index=0,
                    start_frame=100,
                    track_nr=0,
                    present_block_count=93,
                    missing_block_count=1,
                    selected_bad_checksum=1,
                    selected_sum_checksum=0,
                    selected_crc8_checksum=0,
                    blocks=frame0_blocks + frame1_blocks,
                    frame_reports=(
                        VbsFrameReport(
                            frame_number=100,
                            start_index=0,
                            block_count=16,
                            bad_checksum_slots=1,
                            slot_errors=(
                                VbsFrameSlotError("Bad checksum", 14, 41),
                                VbsFrameSlotError("2 bad candidates", 14, 41),
                            ),
                        ),
                        VbsFrameReport(
                            frame_number=106,
                            start_index=16,
                            block_count=16,
                            bad_checksum_slots=1,
                            slot_errors=(
                                VbsFrameSlotError("Bad checksum", 14, 41),
                                VbsFrameSlotError("2 bad candidates", 14, 41),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )

    source = _FakeSource(list(range(100, 107)))
    source.source_path = video_path
    tuner = VbsInspector(source, (0, 0, 44, 272), initial_frame=100)

    entries = tuner._load_sequence_cache_entries()
    error_frames = entries[0]["decode"]["error_frames"]

    assert len(error_frames) == 2
    for frame_entry in error_frames:
        categories = [slot_error["category"] for slot_error in frame_entry["slot_errors"]]
        assert categories == ["Bad checksum", "2 bad candidates"]


def test_gui_comparison_targets_reuse_expanded_error_cache(monkeypatch):
    tuner = VbsInspector(_FakeSource([8, 9, 10]), (0, 0, 10, 10))
    group = GotoGroup(
        disk_name="disk",
        root_frame=8,
        items=(),
        first_data_frame=8,
        error_items=(("Frame 9: bad tail slot", 9),),
        missing_items=(),
        bad_sector_items=(),
    )
    tuner._goto_groups_cache = [group]
    calls = {"count": 0}

    def fake_expand(error_items, first_data_frame):
        calls["count"] += 1
        assert error_items == [("Frame 9: bad tail slot", 9)]
        assert first_data_frame == 8
        return [("Frame 9: b092", 9, 0, [92]), ("Frame 9: b093", 9, 0, [93])]

    monkeypatch.setattr(tuner, "_expand_error_items_per_block", fake_expand)

    first = tuner._comparison_error_targets_from_goto()
    second = tuner._comparison_error_targets_from_goto()

    assert calls["count"] == 1
    assert (
        first
        == second
        == [
            {
                "label": "Frame 9: b092",
                "frame_nr": 9,
                "first_data_frame": 8,
                "track_nr": 0,
                "block_nrs": [92],
            },
            {
                "label": "Frame 9: b093",
                "frame_nr": 9,
                "first_data_frame": 8,
                "track_nr": 0,
                "block_nrs": [93],
            },
        ]
    )


def test_gui_open_slot_comparison_accepts_good_blocks(monkeypatch):
    tuner = VbsInspector(_FakeSource([100]), (0, 0, 44, 272), initial_frame=100)
    tuner._slot_infos = [SlotInfo("none", None, 0)] * BLOCKS_PER_FRAME
    tuner._slot_infos[5] = SlotInfo("ok", 12, 0, decoded_block=_vbs_block(12, checksum_ok=True))

    monkeypatch.setattr(tuner, "_first_data_frame_for_frame", lambda frame_nr: 100)
    monkeypatch.setattr(tuner, "_cached_frame_payload", lambda frame_nr: {"track_nr": 0})
    captured: dict[str, object] = {}

    def fake_show(first_data_frame, track_nr, block_nrs, **kwargs):
        captured["first_data_frame"] = first_data_frame
        captured["track_nr"] = track_nr
        captured["block_nrs"] = block_nrs
        captured["kwargs"] = kwargs

    monkeypatch.setattr(tuner, "_show_bad_sector_comparison", fake_show)

    tuner._open_slot_comparison(5)

    assert captured == {
        "first_data_frame": 100,
        "track_nr": 0,
        "block_nrs": [12],
        "kwargs": {"initial_frame_nr": 100, "initial_slot_idx": 5},
    }


def test_gui_open_slot_comparison_uses_cached_track_number(monkeypatch):
    block = _vbs_block(21, checksum_ok=True)
    monkeypatch.setattr(
        VbsInspector,
        "_load_sequence_cache_entries",
        lambda self: [
            {
                "first_data_frame": 100,
                "data_decode": {"anchor_xs": [0, 14, 28, 42], "y0": 0, "y1": 272, "frames": 1},
                "decode": {"last_frame": 220},
                "_cached_frames": {
                    220: {
                        "track_nr": 1,
                        "slot_infos": [SlotInfo("none", None, 0)] * 5
                        + [SlotInfo("ok", 21, HEADERSYNC0, decoded_block=block)]
                        + [SlotInfo("none", None, 0)] * 10,
                        "slot_errors": [],
                    },
                },
            }
        ],
    )

    captured: dict[str, object] = {}

    def fake_show(first_data_frame, track_nr, block_nrs, **kwargs):
        captured["first_data_frame"] = first_data_frame
        captured["track_nr"] = track_nr
        captured["block_nrs"] = block_nrs
        captured["kwargs"] = kwargs

    tuner = VbsInspector(_FakeSource([220]), (0, 0, 44, 272), initial_frame=220)
    tuner._slot_infos = (
        [SlotInfo("none", None, 0)] * 5
        + [SlotInfo("ok", 21, HEADERSYNC0, decoded_block=block)]
        + [SlotInfo("none", None, 0)] * 10
    )
    monkeypatch.setattr(tuner, "_show_bad_sector_comparison", fake_show)

    tuner._open_slot_comparison(5)

    assert captured == {
        "first_data_frame": 100,
        "track_nr": 1,
        "block_nrs": [21],
        "kwargs": {"initial_frame_nr": 220, "initial_slot_idx": 5},
    }


def test_gui_comparison_entries_use_zero_based_slot_labels(monkeypatch):
    source = _FakeSource([100])
    tuner = VbsInspector(source, (0, 0, 44, 272), initial_frame=100)

    slot_infos = [
        SlotInfo("ok", slot_index, HEADERSYNC0, decoded_block=_vbs_block(slot_index, checksum_ok=True))
        for slot_index in range(BLOCKS_PER_FRAME - 1)
    ]
    slot_infos.append(SlotInfo("ok", 21, HEADERSYNC0, decoded_block=_vbs_block(21, checksum_ok=True)))
    monkeypatch.setattr(
        VbsInspector,
        "_load_sequence_cache_entries",
        lambda self: [
            {
                "first_data_frame": 100,
                "data_decode": {"anchor_xs": [0, 14, 28, 42], "y0": 0, "y1": 272, "frames": 1},
                "decode": {"last_frame": 100},
                "_cached_frames": {100: {"track_nr": 0, "slot_infos": slot_infos, "slot_errors": []}},
            }
        ],
    )

    entries = tuner._comparison_entries_for_blocks(100, 0, [21])

    assert len(entries) == 1
    assert "slot 15" in entries[0]["label"]
    assert "slot 16" not in entries[0]["label"]


def test_gui_comparison_entries_use_display_frame_ids(monkeypatch):
    class _InterlacedSource(_FakeSource):
        def display_frame_id(self, n: int) -> str:
            return f"{n // 2}{'A' if n % 2 == 0 else 'B'}"

    slot_infos = [
        SlotInfo("ok", slot_index, HEADERSYNC0, decoded_block=_vbs_block(slot_index, checksum_ok=True))
        for slot_index in range(BLOCKS_PER_FRAME)
    ]
    monkeypatch.setattr(
        VbsInspector,
        "_load_sequence_cache_entries",
        lambda self: [
            {
                "first_data_frame": 100,
                "data_decode": {"anchor_xs": [0, 14, 28, 42], "y0": 0, "y1": 272, "frames": 1},
                "decode": {"last_frame": 100},
                "_cached_frames": {100: {"track_nr": 0, "slot_infos": slot_infos, "slot_errors": []}},
            }
        ],
    )

    tuner = VbsInspector(_InterlacedSource([100]), (0, 0, 44, 272), initial_frame=100)

    entries = tuner._comparison_entries_for_blocks(100, 0, [5])

    assert entries[0]["label"].startswith("Powtórzenie nieznane  F50A  slot 05")
    payload = tuner._load_sequence_cache_entries()[0]["_cached_frames"][100]
    payload["repeat_number"] = 3
    entries = tuner._comparison_entries_for_frame(100, 0, 100, payload, {5})
    assert entries[0]["label"].startswith("Powtórzenie 3/3  F50A  slot 05")
    for invalid_repeat in (-3, 0, 4, True):
        payload["repeat_number"] = invalid_repeat
        entries = tuner._comparison_entries_for_frame(100, 0, 100, payload, {5})
        assert entries[0]["label"].startswith("Powtórzenie nieznane  F50A  slot 05")


def test_gui_comparison_slot_bits_text_uses_carrier_groups():
    tuner = VbsInspector(_FakeSource([100]), (0, 0, 44, 272), initial_frame=100)
    raw_block = np.zeros((17, BYTES_PER_LINE), dtype=np.uint8)
    raw_block[0, ::2] = 255
    raw_block[1, 10:22] = 255

    text = tuner._comparison_slot_bits_text(raw_block)
    lines = text.splitlines()

    assert len(lines) == 17
    assert lines[0] == "1010101010 101010101010 1010101010 101010101010"
    assert lines[1] == "0000000000 111111111111 0000000000 000000000000"


def test_gui_comparison_entries_include_raw_block_samples(monkeypatch):
    import vbsdecode.gui_inspector as gui_inspector_mod

    source = _FakeSource([100])
    tuner = VbsInspector(source, (0, 0, 44, 272), initial_frame=100)

    slot_infos = [
        SlotInfo("ok", slot_index, HEADERSYNC0, decoded_block=_vbs_block(slot_index, checksum_ok=True))
        for slot_index in range(BLOCKS_PER_FRAME)
    ]
    raw_blocks = tuple(
        np.full((17, BYTES_PER_LINE), slot_index, dtype=np.uint8) for slot_index in range(BLOCKS_PER_FRAME)
    )
    monkeypatch.setattr(
        VbsInspector,
        "_load_sequence_cache_entries",
        lambda self: [
            {
                "first_data_frame": 100,
                "data_decode": {"anchor_xs": [0, 14, 28, 42], "y0": 0, "y1": 272, "frames": 1},
                "decode": {"last_frame": 100},
                "_cached_frames": {100: {"track_nr": 0, "slot_infos": slot_infos, "slot_errors": []}},
            }
        ],
    )
    monkeypatch.setattr(gui_inspector_mod, "extract_raw_blocks", lambda loaded, block_count, row_offset: raw_blocks)

    entries = tuner._comparison_entries_for_blocks(100, 0, [5])

    assert len(entries) == 1
    assert np.array_equal(entries[0]["raw_block"], raw_blocks[5])


def test_gui_comparison_preview_uses_slot_crop_not_full_frame():
    tuner = VbsInspector(_FakeSource([100]), (0, 0, 44, 272), initial_frame=100)
    crop = Image.new("L", (44, 17), 128)
    raw_block = np.zeros((17, BYTES_PER_LINE), dtype=np.uint8)
    entry = {
        "image": crop,
        "raw_block": raw_block,
        "gray": np.zeros((480, 640), dtype=np.uint8),
    }

    raw_source = tuner._comparison_source_image(entry)
    tuner._comparison_tab_mode = "mask"
    mask_source = tuner._comparison_source_image(entry)

    assert raw_source.size == (44, 17)
    assert mask_source.size == (44, 17)


def test_gui_comparison_decoded_text_uses_normalized_payload():
    tuner = VbsInspector(_FakeSource([100]), (0, 0, 44, 272), initial_frame=100)
    block = DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 0),
        checksum=MatchResult(5, 0),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(21, 0),
        data=bytes(range(64)),
        data_distances=(0,) * 64,
    )
    entry = {
        "block_nr": 21,
        "slot_idx": 0,
        "slot_infos": [SlotInfo("ok", 21, HEADERSYNC0, decoded_block=block)],
    }

    text = tuner._comparison_decoded_text(entry)

    assert text.splitlines()[0] == "00 01 02 03 04 05 06 07 08 09 0A 0B 0C 0D 0E 0F"
    assert len(text.splitlines()) == 4


def test_gui_slot_summary_text_includes_repair_actions():
    tuner = VbsInspector(_FakeSource([100]), (0, 0, 44, 272), initial_frame=100)
    block = DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 10),
        checksum=MatchResult(5, 12),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(5, 0),
        data=b"\x00" * 64,
        repair_actions=("sync", "checksum"),
    )
    tuner._slot_infos = [SlotInfo("ok", 5, HEADERSYNC0, decoded_block=block)]

    summary = tuner._slot_summary_text(0)

    assert "repair=sync, checksum" in summary


def test_gui_repaired_ok_slots_use_blue_fill():
    repaired = DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 0),
        checksum=MatchResult(5, 0),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(5, 0),
        data=b"\x00" * 64,
        repair_actions=("sync",),
    )
    clean = DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 0),
        checksum=MatchResult(6, 0),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(6, 0),
        data=b"\x00" * 64,
    )

    assert (
        _render_standard_slot_fill(SlotInfo("ok", 5, HEADERSYNC0, decoded_block=repaired), darker=False)
        == SLOT_REPAIRED_RGBA
    )
    assert _render_standard_slot_fill(SlotInfo("ok", 6, HEADERSYNC0, decoded_block=clean), darker=False) == SLOT_OK_RGBA


def test_gui_slot_summary_text_includes_track_context(monkeypatch):
    tuner = VbsInspector(_FakeSource([100]), (0, 0, 44, 272), initial_frame=100)
    block = DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 0),
        checksum=MatchResult(5, 0),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(5, 0),
        data=b"\x00" * 64,
    )
    tuner._slot_infos = [SlotInfo("ok", 5, HEADERSYNC0, decoded_block=block)]
    monkeypatch.setattr(tuner, "_cached_frame_payload", lambda frame_nr: {"track_nr": 3})
    monkeypatch.setattr(tuner, "_first_data_frame_for_frame", lambda frame_nr: 100)

    summary = tuner._slot_summary_text(0)

    assert "track=T01.1" in summary
    assert "sectors=0033-0043" in summary


def test_gui_overlapping_frames_preserve_own_track_in_either_order():
    tuner = VbsInspector(_FakeSource([58488]), (0, 0, 44, 272), initial_frame=58488)
    block = _vbs_block(6)
    report = VbsFrameReport(
        frame_number=58488,
        start_index=0,
        block_count=1,
        slot_blocks=(block,),
        decoded_track_nr=118,
        repeat_number=1,
        slot_statuses=("ok",),
    )
    own = SimpleNamespace(track_nr=118, blocks=(block,), frame_reports=(report,), block_selection_infos=())
    foreign = SimpleNamespace(track_nr=119, blocks=(block,), frame_reports=(report,), block_selection_infos=())
    for tracks in ((own, foreign), (foreign, own)):
        entry = {}
        tuner._populate_sequence_entry_cached_frames(entry, SimpleNamespace(tracks=tracks, first_data_frame=56361))
        payload = entry["_cached_frames"][58488]
        assert payload["track_nr"] == 118
        assert payload["own_track"] is True
        assert payload["repeat_number"] == 1


def test_gui_slot_status_uses_dump_verdict_not_current_checksum():
    tuner = VbsInspector(_FakeSource([100]), (0, 0, 44, 272), initial_frame=100)
    blocks = (_vbs_block(0, checksum_ok=False), _vbs_block(1, checksum_ok=True))
    track = SimpleNamespace(blocks=blocks, block_selection_infos=())
    report = VbsFrameReport(100, 0, 2, slot_blocks=blocks, slot_statuses=("ok", "bad"))

    infos = tuner._slot_infos_from_frame_report(track, report)

    assert [info.status for info in infos[:2]] == ["ok", "bad"]
    unknown = tuner._slot_infos_from_frame_report(track, VbsFrameReport(100, 0, 2, slot_blocks=blocks))
    assert [info.status for info in unknown[:2]] == ["none", "none"]


def test_gui_slot_infos_from_frame_report_does_not_remap_out_of_range_block():
    tuner = VbsInspector(_FakeSource([100]), (0, 0, 44, 272), initial_frame=100)
    original = DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 0),
        checksum=MatchResult(107, 0),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(107, 0),
        data=b"\x22" * 64,
        data_distances=(0,) * 64,
    )
    remapped = DecodedBlock(
        header_sync=MatchResult(HEADERSYNC0, 0),
        checksum=MatchResult(107, 0),
        block_high=MatchResult(0, 0),
        block_low=MatchResult(14, 0),
        data=b"\x22" * 64,
        data_distances=(0,) * 64,
        repair_actions=("block number remap",),
    )
    track = SimpleNamespace(
        blocks=(original, remapped),
        block_selection_infos=(
            BlockSelectionInfo(
                mode="vbss",
                eligible=False,
                selected=False,
                candidate_count=0,
                candidate_rank=None,
                selection_reason="block number out of range",
                checksum_ok=False,
                checksum_kind="bad",
                checksum_distance=0,
                header_distance=0,
                average_data_distance=0.0,
                plausibility_score=0.0,
            ),
            BlockSelectionInfo(
                mode="vbss",
                eligible=True,
                selected=True,
                candidate_count=1,
                candidate_rank=1,
                selection_reason="best score; repair=block number remap",
                checksum_ok=False,
                checksum_kind="bad",
                checksum_distance=0,
                header_distance=0,
                average_data_distance=0.0,
                plausibility_score=0.0,
            ),
        ),
    )
    frame_report = SimpleNamespace(
        start_index=0,
        block_count=1,
        slot_blocks=(original,),
        slot_errors=(VbsFrameSlotError("Out of range", 0, 14),),
        empty_slot_indices=(),
    )

    slot_info = tuner._slot_infos_from_frame_report(track, frame_report)[0]

    assert slot_info.block_nr is None
    assert slot_info.sync_value == OUT_OF_RANGE_SLOT
    assert slot_info.decoded_block == original
    assert slot_info.selection_info is not None
    assert slot_info.selection_info.selected is False


def test_gui_comparison_reuses_existing_modal(monkeypatch):
    tuner = VbsInspector(_FakeSource([100]), (0, 0, 44, 272), initial_frame=100)
    entry = {
        "frame_nr": 100,
        "slot_idx": 15,
        "block_nr": 21,
        "label": "Frame 100: slot 15",
        "tag": "bad",
        "image": Image.new("L", (44, 17), 128),
        "raw_block": np.zeros((17, BYTES_PER_LINE), dtype=np.uint8),
    }
    monkeypatch.setattr(
        VbsInspector, "_comparison_entries_for_blocks", lambda self, first_data_frame, track_nr, block_nrs: [entry]
    )
    rendered = {"count": 0}
    monkeypatch.setattr(
        VbsInspector, "_render_comparison_views", lambda self: rendered.__setitem__("count", rendered["count"] + 1)
    )

    class _ExistingWin:
        def __init__(self):
            self.title_text = ""
            self.focused = False

        def winfo_exists(self):
            return True

        def title(self, text):
            self.title_text = text

        def focus_set(self):
            self.focused = True

    existing = _ExistingWin()
    tuner._comparison_win = existing

    tuner._show_bad_sector_comparison(100, 0, [21], initial_frame_nr=100, initial_slot_idx=15, targets=[])

    assert tuner._comparison_win is existing
    assert rendered["count"] == 1
    assert existing.focused
    assert tuner._comparison_entries == [entry]


def test_gui_close_comparison_window_destroys_only_modal():
    tuner = VbsInspector(_FakeSource([100]), (0, 0, 44, 272), initial_frame=100)

    class _ExistingWin:
        def __init__(self):
            self.destroyed = False

        def winfo_exists(self):
            return True

        def destroy(self):
            self.destroyed = True

    existing = _ExistingWin()
    tuner._comparison_win = existing

    tuner._close_comparison_window()

    assert existing.destroyed is True
    assert tuner._comparison_win is None


def _comparison_targets(*frame_nrs: int) -> list[dict[str, object]]:
    return [
        {"label": f"Bad checksum: Frame {frame_nr}", "frame_nr": frame_nr, "first_data_frame": 8, "track_nr": 0}
        for frame_nr in frame_nrs
    ]


def test_gui_comparison_step_moves_within_error_targets(monkeypatch):
    tuner = VbsInspector(_FakeSource([8, 9, 10]), (0, 0, 10, 10), initial_frame=8)
    tuner._comparison_error_targets = _comparison_targets(20, 30, 40)
    tuner._comparison_target_index = 1
    shown: list[int] = []
    monkeypatch.setattr(tuner, "_show_comparison_target", shown.append)

    tuner._comparison_step(1)
    tuner._comparison_step(-1)

    assert shown == [2, 0]
    tuner._comparison_target_index = 2
    assert tuner._comparison_step_target_index(1) is None


def test_gui_comparison_step_from_non_target_slot_uses_nearest_frame(monkeypatch):
    tuner = VbsInspector(_FakeSource([8, 9, 10]), (0, 0, 10, 10), initial_frame=8)
    # Go to lists targets per category, so frame order is not guaranteed.
    tuner._comparison_error_targets = _comparison_targets(50, 20, 35, 60, 30)
    tuner._comparison_target_index = None
    tuner._comparison_entries = [{"frame_nr": 33, "slot_idx": 4}]
    tuner._comparison_index = 0
    shown: list[int] = []
    monkeypatch.setattr(tuner, "_show_comparison_target", shown.append)

    tuner._comparison_step(1)
    tuner._comparison_step(-1)

    assert shown == [2, 4]


def test_gui_comparison_step_without_targets_does_nothing(monkeypatch):
    tuner = VbsInspector(_FakeSource([8, 9, 10]), (0, 0, 10, 10), initial_frame=8)
    tuner._comparison_error_targets = []
    tuner._comparison_entries = [{"frame_nr": 9, "slot_idx": 4}]
    monkeypatch.setattr(
        tuner, "_show_comparison_target", lambda _index: (_ for _ in ()).throw(AssertionError("no target"))
    )

    tuner._comparison_step(1)
    tuner._comparison_step(-1)


def test_gui_comparison_nav_buttons_disable_at_list_ends():
    tuner = VbsInspector(_FakeSource([8, 9, 10]), (0, 0, 10, 10), initial_frame=8)

    class _Button:
        def __init__(self):
            self.states: list[list[str]] = []

        def state(self, flags):
            self.states.append(flags)

    previous, following = _Button(), _Button()
    tuner._comparison_nav_buttons = {-1: previous, 1: following}
    tuner._comparison_error_targets = _comparison_targets(20, 30)
    tuner._comparison_target_index = 0

    tuner._update_comparison_status()

    assert previous.states[-1] == ["disabled"]
    assert following.states[-1] == ["!disabled"]


def test_gui_comparison_entry_click_goes_to_frame_and_highlights_slot(monkeypatch):
    tuner = VbsInspector(_FakeSource([8, 9, 10]), (0, 0, 10, 10), initial_frame=8)
    tuner._comparison_entries = [{"frame_nr": 8, "slot_idx": 1}, {"frame_nr": 10, "slot_idx": 3}]
    tuner._comparison_index = 0
    tuner._comparison_view_mode = "stacked"
    visited: list[tuple[int, int | None]] = []
    monkeypatch.setattr(
        tuner, "_goto_raw_frame", lambda frame_nr, slot_index=None: visited.append((frame_nr, slot_index))
    )
    monkeypatch.setattr(tuner, "_render_comparison_views", lambda: None)

    tuner._goto_comparison_entry(tuner._comparison_entries[1])

    assert visited == [(10, 3)]
    assert tuner._comparison_index == 1


def test_gui_sector_hex_dump_uses_disk_offsets():
    from vbsdecode.gui_sector_viewer import format_hex_dump, sector_disk_offset

    lines = format_hex_dump(bytes(range(32)), base_offset=sector_disk_offset(880)).splitlines()

    assert sector_disk_offset(880) == 880 * 512
    assert lines[0].startswith("06E000: 00 01 02")
    assert lines[1].startswith("06E010: 10 11 12")


def test_gui_without_cached_entries_keeps_fallback_geometry_across_frames(monkeypatch):
    monkeypatch.setattr(VbsInspector, "_load_sequence_cache_entries", lambda self: [])

    source = _FakeSource([10, 11])
    tuner = VbsInspector(source, (0, 0, 10, 10), initial_frame=10)

    tuner._update_frame_geometry(source.load_gray(10))

    tuner._frame_idx = 1
    tuner._update_frame_geometry(source.load_gray(11))

    assert tuner._frame_geometry.source == "fallback"
    assert tuner._frame_geometry.bbox == (0, 0, 10, 10)
    assert tuner._frame_geometry.anchor_xs is None


def test_gui_cached_fast_filesystem_keeps_decode_anchors_and_uses_fast_overlay(monkeypatch):
    monkeypatch.setattr(
        VbsInspector,
        "_load_sequence_cache_entries",
        lambda self: [
            {
                "sync_frames": [10],
                "data_sync_frames": [11],
                "anchor_xs": [48, 224, 400, 576],
                "approx_y0": 9,
                "approx_y1": 553,
                "first_data_frame": 12,
                "header": {"type_code": 5},
                "data_decode": {
                    "anchor_xs": [49, 225, 401, 577],
                    "y0": 13,
                    "y1": 557,
                    "frames": 8,
                },
                "decode": {"decode_kind": "filesystem", "last_frame": 20},
            }
        ],
    )

    import PIL.ImageTk

    import vbsdecode.sequence_analysis as sequence_analysis
    import vbsdecode.sync_scan as sync_scan

    monkeypatch.setattr(sync_scan, "detect_fast_sync_from_array", lambda gray: None)
    monkeypatch.setattr(
        sequence_analysis,
        "resolve_sync_anchor_xs_from_source",
        lambda source, frame_numbers, bbox: (49, 225, 401, 577),
    )
    monkeypatch.setattr(
        sequence_analysis,
        "refine_analysis_bbox_from_source",
        lambda source, frame_nr, gray, analysis_bbox: analysis_bbox,
    )

    source = _FakeSource([10, 11, 12])
    tuner = VbsInspector(source, (0, 0, 10, 10), initial_frame=12)

    gray = source.load_gray(12)
    tuner._update_frame_geometry(gray)

    assert tuner._frame_geometry.source == "cached filesystem"
    assert tuner._frame_geometry.bbox == (49, 13, 753, 557)
    assert tuner._frame_geometry.anchor_xs == (49, 225, 401, 577)
    assert tuner._frame_geometry.overlay_anchor_xs == (49, 225, 401)
    assert source.sync_anchor_xs == (49, 225, 401, 577)

    captured: dict[str, object] = {}

    def fake_render_frame(options):
        captured["options"] = options
        return Image.new("RGB", (2, 2), (0, 0, 0))

    class _DummyCanvas:
        def delete(self, *args, **kwargs):
            pass

        def create_image(self, *args, **kwargs):
            pass

    import vbsdecode.gui_inspector as gui_inspector_mod

    monkeypatch.setattr(gui_inspector_mod, "render_frame", fake_render_frame)
    monkeypatch.setattr(PIL.ImageTk, "PhotoImage", lambda image: image)

    tuner._canvas = _DummyCanvas()
    tuner._slot_infos = []
    tuner._redraw(gray)

    assert captured["options"].bbox == (49, 13, 753, 557)
    assert captured["options"].anchor_xs == (49, 225, 401, 577)
    assert captured["options"].overlay_anchor_xs == (49, 225, 401)


def test_gui_applies_interlaced_scan_mode_from_json_before_building_frame_list():
    """Scan mode from invocation.scan is applied to the source before frame_numbers()
    is called, so that Go To frame numbers from the JSON match the source's numbering."""

    class _InterlacedSource(_FakeSource):
        def __init__(self, progressive_frames: list[int], interlaced_frames: list[int]) -> None:
            self._progressive = progressive_frames
            self._interlaced = interlaced_frames
            self._scan_mode = "p"
            self.sync_anchor_xs = None

        def set_scan_mode(self, mode: str) -> None:
            self._scan_mode = mode

        def frame_numbers(self) -> list[int]:
            return list(self._interlaced if self._scan_mode == "i" else self._progressive)

        def load_gray(self, n: int) -> "np.ndarray":
            return np.full((4, 4), n % 256, dtype=np.uint8)

        def set_sync_anchor_xs(self, anchor_xs):
            self.sync_anchor_xs = anchor_xs

    source = _InterlacedSource(
        progressive_frames=list(range(100)),
        interlaced_frames=list(range(200)),
    )

    def fake_load_entries(self):
        return [{"invocation": {"scan": "i", "ntsc_in_pal": True}, "header_frame": 100}]

    from unittest.mock import patch

    with patch.object(VbsInspector, "_load_sequence_cache_entries", fake_load_entries):
        tuner = VbsInspector(source, (0, 0, 10, 10))

    # Scan mode must have been applied before frame_numbers() was called.
    assert source._scan_mode == "i"
    assert source.ntsc_in_pal is True
    # Frame list must reflect interlaced numbering (200 frames, not 100).
    assert len(tuner._frames) == 200
    # Initial frame should have been picked from the interlaced header_frame.
    assert tuner._frame_nr() == 100


def test_gui_applies_progressive_scan_mode_from_json():
    """Scan mode 'p' from invocation.scan leaves source in progressive mode."""

    class _SwitchableSource(_FakeSource):
        def __init__(self, frames: list[int]) -> None:
            super().__init__(frames)
            self._scan_mode = "i"  # starts as interlaced

        def set_scan_mode(self, mode: str) -> None:
            self._scan_mode = mode

        def frame_numbers(self) -> list[int]:
            return self._frames

    source = _SwitchableSource(list(range(10)))

    def fake_load_entries(self):
        return [{"invocation": {"scan": "p"}}]

    from unittest.mock import patch

    with patch.object(VbsInspector, "_load_sequence_cache_entries", fake_load_entries):
        VbsInspector(source, (0, 0, 10, 10))

    assert source._scan_mode == "p"


def test_gui_does_not_apply_scan_mode_when_invocation_absent():
    """If the JSON has no invocation section, scan mode is not changed."""

    class _SwitchableSource(_FakeSource):
        def __init__(self, frames: list[int]) -> None:
            super().__init__(frames)
            self._scan_mode = "p"

        def set_scan_mode(self, mode: str) -> None:
            self._scan_mode = mode

    source = _SwitchableSource(list(range(10)))

    def fake_load_entries(self):
        return [{"header_frame": 5}]  # no "invocation" key

    from unittest.mock import patch

    with patch.object(VbsInspector, "_load_sequence_cache_entries", fake_load_entries):
        VbsInspector(source, (0, 0, 10, 10))

    assert source._scan_mode == "p"  # unchanged


def test_raw_display_gray_uses_direct_read_for_interlaced_source_in_progressive_mode():
    """When InterlacedVideoFileSource.scan_mode == 'p', _raw_display_gray must read
    frame_nr directly — not split into fields via frame_nr // 2."""
    from unittest.mock import MagicMock

    from vbsdecode.png_input import InterlacedVideoFileSource

    reads: list[int] = []

    fake_source = MagicMock(spec=InterlacedVideoFileSource)
    fake_source.scan_mode = "p"
    fake_source._read_raw_gray_frame.side_effect = lambda n: reads.append(n) or np.full((4, 4), n % 256, dtype=np.uint8)
    fake_source._field_order = "tff"

    # Calling with frame 7 in progressive mode must read raw frame 7, not 7//2=3
    import vbsdecode.gui_slots as gui_slots_mod

    result = gui_slots_mod.raw_display_gray(fake_source, 7)

    assert reads == [7], f"expected [7], got {reads}"
    assert result[0, 0] == 7 % 256


def test_raw_display_gray_splits_fields_for_interlaced_source_in_interlaced_mode():
    """When InterlacedVideoFileSource.scan_mode == 'i', _raw_display_gray must
    extract the correct field from the underlying raw frame."""
    from unittest.mock import MagicMock

    from vbsdecode.png_input import InterlacedVideoFileSource

    # Build a fake 8-row raw frame: even rows = 0xAA, odd rows = 0xBB
    raw_frame = np.zeros((8, 4), dtype=np.uint8)
    raw_frame[0::2, :] = 0xAA  # top-field rows
    raw_frame[1::2, :] = 0xBB  # bottom-field rows

    fake_source = MagicMock(spec=InterlacedVideoFileSource)
    fake_source.scan_mode = "i"
    fake_source._field_order = "tff"
    fake_source._read_raw_gray_frame.return_value = raw_frame

    import vbsdecode.gui_slots as gui_slots_mod

    # TFF, synthetic frame 10 → orig_n=5, field=0 → top field (even rows = 0xAA)
    result = gui_slots_mod.raw_display_gray(fake_source, 10)
    assert result[0, 0] == 0xAA

    # TFF, synthetic frame 11 → orig_n=5, field=1 → bottom field (odd rows = 0xBB)
    result = gui_slots_mod.raw_display_gray(fake_source, 11)
    assert result[0, 0] == 0xBB


def test_gui_close_window_asks_for_confirmation(monkeypatch):
    class _Root:
        destroyed = False

        def destroy(self) -> None:
            self.destroyed = True

    tuner = VbsInspector(_FakeSource([10]), (0, 0, 10, 10), initial_frame=10)
    tuner._root = _Root()
    answers = iter((False, True))
    monkeypatch.setattr(tuner, "_confirm_close", lambda: next(answers))

    tuner._close_window()
    assert tuner._root.destroyed is False

    tuner._close_window()
    assert tuner._root.destroyed is True


def test_gui_garbage_header_sync_does_not_alias_virtual_slot_tokens():
    from vbsdecode.gui_rendering import slot_preview_text

    # Decoded header syncs are 9-bit; 0x100..0x108 used to alias EMPTY and RS TOP/MIDDLE/BOTTOM labels.
    for raw_sync in range(0x100, 0x109):
        text, _rgb = slot_preview_text(SlotInfo("none", None, raw_sync))
        assert text == "(X) Not recognized", (hex(raw_sync), text)


def _vbss_range_entries() -> list[dict]:
    return [
        {
            "sync_frames": [40, 41, 42],
            "header_frame": 43,
            "first_data_frame": 60,
            "decode": {"last_frame": 90},
        }
    ]


def test_gui_frames_are_limited_to_the_vbss_video_range(monkeypatch, tmp_path):
    tuner = VbsInspector(_FakeSource(list(range(200))), (0, 0, 10, 10), initial_frame=50)
    tuner._vbss_path = tmp_path / "vbss" / "001 - Disk.vbss"
    monkeypatch.setattr(tuner, "_load_sequence_cache_entries", _vbss_range_entries)
    tuner._source.fps = 5.0

    frames = tuner._frames_in_vbss_range(list(range(200)))

    # 4 s of visual header at 5 fps before the first sync frame, up to the last reported frame.
    assert tuner._vbss_video_range() == (40, 90, 4.0)
    assert frames == list(range(20, 91))


def test_gui_frames_stay_unrestricted_without_vbss(monkeypatch):
    tuner = VbsInspector(_FakeSource(list(range(20))), (0, 0, 10, 10), initial_frame=5)
    monkeypatch.setattr(tuner, "_load_sequence_cache_entries", _vbss_range_entries)

    assert tuner._vbss_path is None
    assert tuner._frames_in_vbss_range(list(range(20))) == list(range(20))


def test_gui_save_video_exports_the_split_video_range(monkeypatch, tmp_path):
    import threading
    from tkinter import filedialog

    import vbsdecode._output_paths as output_paths

    tuner = VbsInspector(_FakeSource(list(range(200))), (0, 0, 10, 10), initial_frame=50)
    tuner._vbss_path = tmp_path / "vbss" / "001 - Disk.vbss"
    tuner._source.source_path = tmp_path / "tape.avi"
    tuner._var_status = _Var()
    monkeypatch.setattr(tuner, "_load_sequence_cache_entries", _vbss_range_entries)
    target = tmp_path / "out.avi"
    monkeypatch.setattr(filedialog, "asksaveasfilename", lambda **kwargs: str(target))
    calls = []
    monkeypatch.setattr(output_paths, "export_video_frame_range", lambda *args, **kwargs: calls.append((args, kwargs)))

    class _InlineThread:
        def __init__(self, target, daemon):
            self._target = target

        def start(self):
            self._target()

    monkeypatch.setattr(threading, "Thread", _InlineThread)

    tuner._save_vbss_video()

    assert calls == [
        (
            (tuner._source, tmp_path / "tape.avi", target),
            {"first_frame": 40, "last_frame": 90, "lead_in_seconds": 4.0},
        )
    ]


def test_ffmpeg_copy_available_follows_path_and_vbs_ffmpeg(monkeypatch, tmp_path):
    import vbsdecode._output_paths as output_paths

    monkeypatch.delenv("VBS_FFMPEG", raising=False)
    monkeypatch.setattr(output_paths.shutil, "which", lambda name: None)
    assert output_paths.ffmpeg_copy_available() is False

    monkeypatch.setattr(output_paths.shutil, "which", lambda name: str(tmp_path / "ffmpeg.exe"))
    assert output_paths.ffmpeg_copy_available() is True

    monkeypatch.setattr(output_paths.shutil, "which", lambda name: None)
    configured = tmp_path / "custom-ffmpeg.exe"
    configured.write_bytes(b"")
    monkeypatch.setenv("VBS_FFMPEG", str(configured))
    assert output_paths.ffmpeg_copy_available() is True


def test_render_standard_slot_grid_follows_active_video_system():
    import vbsdecode.constants as constants_module
    from vbsdecode.gui_rendering import _draw_render_standard_slots

    class _RecordingDraw:
        def __init__(self):
            self.lines = []

        def line(self, points, **_kwargs):
            self.lines.append(points)

    original_video_system = constants_module.VIDEO_SYSTEM
    try:
        constants_module.set_video_system("ntsc")
        draw = _RecordingDraw()
        options = SimpleNamespace(bbox=(0, 0, 100, 442), slot_infos=[])
        _draw_render_standard_slots(options, draw=draw, font=None)
    finally:
        constants_module.set_video_system(original_video_system)

    # NTSC: 13 slots of 17 logical rows in a 221-row frame drawn 442 pixels high.
    assert [points[0][1] for points in draw.lines] == [index * 34 for index in range(13)]


class _OpenableFakeTree(_FakeTree):
    def __init__(self, selected: str, children: dict[str, tuple[str, ...]]) -> None:
        super().__init__(selected, children)
        self.open_state: dict[str, bool] = {}

    def item(self, item_id: str, option: str | None = None, **kwargs):
        if "open" in kwargs:
            self.open_state[item_id] = kwargs["open"]
            return None
        return self.open_state.get(item_id, False) if option == "open" else {}


def test_gui_enter_on_goto_leaf_without_comparison_shows_frame_and_status(monkeypatch):
    tuner = VbsInspector(_FakeSource([8, 9, 10]), (0, 0, 10, 10), initial_frame=8)
    tuner._goto_tree = _OpenableFakeTree("leaf", {})
    tuner._goto_tree_frames["leaf"] = 9
    tuner._var_status = _Var()
    calls = {"select": 0}
    monkeypatch.setattr(tuner, "_on_goto_tree_select", lambda: calls.__setitem__("select", calls["select"] + 1))

    assert tuner._activate_goto_tree_selection() == "break"

    assert calls == {"select": 1}
    assert "No slot comparison" in tuner._var_status.get()


def test_gui_enter_on_goto_group_toggles_it_and_runs_lazy_loaders(monkeypatch):
    tuner = VbsInspector(_FakeSource([8, 9, 10]), (0, 0, 10, 10), initial_frame=8)
    tree = _OpenableFakeTree("group", {"group": ("placeholder",)})
    tuner._goto_tree = tree
    calls = []
    monkeypatch.setattr(tuner, "_on_goto_tree_open", lambda: calls.append("open"))
    monkeypatch.setattr(tuner, "_on_goto_tree_close", lambda: calls.append("close"))

    tuner._activate_goto_tree_selection()
    tuner._activate_goto_tree_selection()

    assert calls == ["open", "close"]
    assert tree.open_state == {"group": False}


def test_header_data_and_out_of_order_colors_differ_from_ok_and_bad():
    from vbsdecode import gui_types

    def far(a, b):
        return sum((x - y) ** 2 for x, y in zip(a[:3], b[:3], strict=True)) ** 0.5 >= 90

    status_fills = (
        gui_types.SLOT_OK_RGBA,
        gui_types.SLOT_OK_DARK_RGBA,
        gui_types.SLOT_BAD_RGBA,
        gui_types.SLOT_BAD_DARK_RGBA,
    )
    status_labels = (gui_types.PREVIEW_OK_RGB, gui_types.PREVIEW_BAD_RGB)
    for token in (gui_types.HEADER_DATA_SLOT, gui_types.OUT_OF_ORDER_SLOT):
        assert all(far(gui_types.SYNC_FILL_RGBA[token], fill) for fill in status_fills)
        assert all(far(gui_types.SYNC_LABELS[token][1], label) for label in status_labels)


def test_gui_sector_viewer_opens_on_sector_of_selected_slot(monkeypatch):
    from vbsdecode.constants import SECTORS_PER_TRACK

    tuner = VbsInspector(_FakeSource([8, 9, 10]), (0, 0, 10, 10), initial_frame=8)
    monkeypatch.setattr(tuner, "_frame_track_context", lambda: (8, 3))
    monkeypatch.setattr(
        tuner,
        "_load_sequence_cache_entries",
        lambda: [{"first_data_frame": 8, "sector_numbers": {3: tuple(range(11))}}],
    )
    opened = []
    monkeypatch.setattr(tuner, "_show_sector_viewer", opened.append)
    tuner._slot_infos = [SlotInfo("ok", 50, HEADERSYNC0), SlotInfo("none", None, 0)]

    tuner._selected_slot_idx = 0
    tuner._open_current_sector_viewer()
    tuner._selected_slot_idx = 1
    tuner._open_current_sector_viewer()

    sector_of_block_50 = next(
        index for index in range(SECTORS_PER_TRACK) if 50 in _slot_overlapping_block_numbers(index)
    )
    assert sector_of_block_50 > 0
    assert opened == [3 * SECTORS_PER_TRACK + sector_of_block_50, 3 * SECTORS_PER_TRACK]


def test_rs_section_fallback_follows_active_video_system():
    import vbsdecode.constants as constants_module
    from vbsdecode._file_backup_dump import fast_rs_section_rows
    from vbsdecode.gui_rendering import _rs_section_rows

    original_video_system = constants_module.VIDEO_SYSTEM
    try:
        constants_module.set_video_system("ntsc")
        rows = _rs_section_rows(SimpleNamespace(rs_section_rows=None))
        expected = tuple(tuple(item) for item in fast_rs_section_rows())
    finally:
        constants_module.set_video_system(original_video_system)

    assert rows == expected
    assert rows[-1][1] < 221


def test_gui_sector_viewer_range_follows_tracks_in_dump(monkeypatch):
    from vbsdecode.constants import SECTORS_PER_TRACK

    tuner = VbsInspector(_FakeSource([8, 9, 10]), (0, 0, 10, 10), initial_frame=8)
    dump = SimpleNamespace(
        tracks=[
            SimpleNamespace(track_nr=163, source_track_index=0),
            SimpleNamespace(track_nr=None, source_track_index=5),
        ]
    )
    monkeypatch.setattr(tuner, "_load_current_vbss_dump", lambda: dump)
    assert tuner._max_sector_viewer_sector() == 164 * SECTORS_PER_TRACK - 1

    monkeypatch.setattr(tuner, "_load_current_vbss_dump", lambda: None)
    assert tuner._max_sector_viewer_sector() == 160 * SECTORS_PER_TRACK - 1


def test_build_sector_viewer_model_checks_tracks_of_the_dump():
    import pytest

    from vbsdecode.gui_sector_viewer import build_sector_viewer_model

    dump = SimpleNamespace(tracks=[])
    with pytest.raises(ValueError, match="negative"):
        build_sector_viewer_model(dump, -1)
    with pytest.raises(ValueError, match="track 163 not found"):
        build_sector_viewer_model(dump, 163 * 11)


def test_sector_viewer_reads_selection_and_checksum_verdict_from_dump():
    from vbsdecode.gui_sector_viewer import build_sector_viewer_model

    def info(*, selected: bool, checksum_ok: bool) -> BlockSelectionInfo:
        return BlockSelectionInfo(
            mode="vbss",
            eligible=True,
            selected=selected,
            candidate_count=2,
            candidate_rank=None,
            selection_reason=None,
            checksum_ok=checksum_ok,
            checksum_kind="sum",
            checksum_distance=0,
            header_distance=0,
            average_data_distance=0.0,
            plausibility_score=0.0,
        )

    first, second = _vbs_block(0), _vbs_block(0)  # identical payloads
    track = VbsTrackDump(
        source_track_index=0,
        start_frame=100,
        track_nr=0,
        present_block_count=1,
        missing_block_count=93,
        selected_bad_checksum=0,
        selected_sum_checksum=1,
        selected_crc8_checksum=0,
        blocks=(first, second),
        sector_numbers=tuple(range(11)),
        block_selection_infos=(info(selected=False, checksum_ok=False), info(selected=True, checksum_ok=True)),
        frame_reports=(
            VbsFrameReport(frame_number=100, start_index=0, block_count=1),
            VbsFrameReport(frame_number=106, start_index=1, block_count=1),
        ),
    )

    model = build_sector_viewer_model(SimpleNamespace(tracks=[track]), 0)
    row = next(row for row in model.rows if row.block_number == 0)

    assert [candidate.selected for candidate in row.candidates] == [False, True]
    assert [candidate.checksum_ok for candidate in row.candidates] == [False, True]
    assert model.selected_indices[0] == 1
    assert row.ok_count == 1


def test_sector_tree_uses_stored_rotation_and_actual_block_frame(monkeypatch):
    tuner = VbsInspector(_FakeSource([8, 9]), (0, 0, 10, 10), initial_frame=8)
    tree = _RecordingTree()
    tuner._goto_tree = tree
    monkeypatch.setattr(
        tuner,
        "_load_sequence_cache_entries",
        lambda: [
            {
                "first_data_frame": 8,
                "sector_numbers": {0: (7, 8, 9, 10, 0, 1, 2, 3, 4, 5, 6)},
                "_cached_frames": {
                    8: {"track_nr": 0, "slot_infos": [SlotInfo("ok", 0, HEADERSYNC0)]},
                    9: {"track_nr": 0, "slot_infos": [SlotInfo("ok", 34, HEADERSYNC0)]},
                },
            }
        ],
    )
    tuner._populate_goto_sector_children("", first_data_frame=8, track_nr=0, frame_nr=8, sector_nr=0)
    first_child = tree.children[""][0]
    assert tree.nodes[first_child]["text"] == "Block 034"
    assert tuner._goto_tree_frames[first_child] == 9
    assert tuner._goto_tree_slots[first_child] == 0
    assert all(child not in tuner._goto_tree_frames for child in tree.children[""][1:])


def test_missing_sector_stays_visible_without_navigation_target(monkeypatch):
    tuner = VbsInspector(_FakeSource([8]), (0, 0, 10, 10), initial_frame=8)
    monkeypatch.setattr(tuner, "_load_sequence_cache_entries", lambda: [])
    items = tuner._coerce_bad_sector_items([{"track": 158, "sector": 0}], 8)
    assert items == [("T79.0 sectors 1738", None, 158, [0])]
    tree = _RecordingTree()
    tuner._goto_tree = tree
    tuner._insert_goto_sector_item("", first_data_frame=8, track_nr=158, frame_nr=None, sector_nr=0)
    sector_id = tree.children[""][0]
    assert sector_id not in tuner._goto_tree_frames
    assert sector_id not in tuner._goto_tree_bad_sectors
