"""Interactive decode inspector GUI for the VBS decoder (--inspect flag).

A viewer of the ``.vbss`` dump next to the source video; see ``_INSPECTOR_SHORTCUTS_TEXT`` for the controls.

Layout
------
  Left  : view/overlay toolbar -> frame preview canvas -> frame slider -> navigation bar
  Right : "Go to" tree (cached analysis) and "Decode" tab (frame, slot, and block data)
  Bottom: status bar with the keyboard-shortcut reference and the colour/marker legend
"""

from __future__ import annotations

import re
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

from . import constants
from ._gui_style import (
    ACCENT_COLOR,
    BAD_COLOR,
    MUTED_COLOR,
    OK_COLOR,
    TEXT_BACKGROUND,
    TEXT_FOREGROUND,
    Tooltip,
    apply_theme,
    configure_detail_tags,
    show_tooltip_window,
)
from ._params_gui_widgets import _ScrollableFrame
from ._vbs_file_dump import (
    VbsFileChunkReport,
    VbsFileDump,
    VbsFileFrameReport,
    file_frame_effective_blocks,
    load_any_vbs_dump,
)
from .constants import (
    BACKUPSYNC,
    BLOCK_HEIGHT,
    BLOCKS_PER_TRACK,
    BYTES_PER_LINE,
    SECTORS_PER_TRACK,
    TRACKSYNC,
)
from .floppy_restore import _slot_overlapping_block_numbers
from .gui_rendering import (
    RenderFrameOptions,
    format_error_frame_label,
    render_frame,
    rendered_preview_size,
)
from .gui_sector_viewer import (
    SectorViewerModel,
    build_sector_viewer_model,
    decode_sector_selection,
    format_hex_dump,
    sector_disk_offset,
)
from .gui_slots import extract_raw_blocks, raw_display_gray
from .gui_types import (
    ANCHOR_RGBA,
    BBOX_BOTTOM_RGBA,
    BBOX_TOP_RGBA,
    EMPTY_SLOT,
    HEADER_DATA_SLOT,
    NON_DATA_SLOT,
    OUT_OF_ORDER_SLOT,
    OUT_OF_RANGE_SLOT,
    PREVIEW_BAD_RGB,
    PREVIEW_DIM_RGB,
    PREVIEW_LEFT_GUTTER,
    PREVIEW_OK_RGB,
    PREVIEW_TEXT_RGB,
    RS_SYNC_BOT,
    RS_SYNC_LABELS,
    RS_SYNC_MID,
    RS_SYNC_TOP,
    SAMPLE_POINT_RGB,
    SLOT_BAD_RGBA,
    SLOT_HOVER_LINE,
    SLOT_OK_RGBA,
    SLOT_REPAIRED_RGBA,
    SLOT_SELECTED_RGBA,
    SYNC_FILL_RGBA,
    SYNC_LABEL_DEFAULT,
    SYNC_LABELS,
    VISUAL_HEADER_SECONDS,
    FrameGeometry,
    GotoGroup,
    SlotInfo,
    ViewState,
    default_rs_section_rows,
)
from .png_input import _gray_to_mask
from .vbs_dump import VbsDiskDump

if TYPE_CHECKING:
    from .png_input import FrameSource


_INSPECTOR_TITLE = "VBS Decode Inspector"
_COMPARISON_CURRENT_ROW_BG = "#dcebfa"
_ADF_TRACK_COUNT = 160
_FAST_BACKUP_TYPE_CODES = frozenset((5, 6))
_RIGHT_PANEL_WIDTH = 500
_TEXT_INPUT_WIDGET_CLASSES = frozenset(("Entry", "TEntry", "TSpinbox", "Spinbox", "Text", "TCombobox"))
_SECTOR_CANDIDATE_COLUMNS = 2
_INSPECTOR_VIEW_MODES = (
    ("raw", "Raw", "Source video pixels (M cycles the views)."),
    ("mask", "Mask", "Black/white threshold mask used for bit sampling."),
    ("sample", "Sampling", "Sample grid: column lines and sample points of every bit cell."),
)
_INSPECTOR_SHORTCUTS_TEXT = "\n".join(
    (
        "Left / Right          previous / next frame",
        "Shift+Left / Right    10 frames back / forward",
        "Page Up / Page Down   10 frames back / forward",
        "M                     cycle Raw / Mask / Sampling view",
        "L                     toggle guide lines",
        "Ctrl+S                export preview as PNG",
        "Mouse wheel           zoom around the cursor",
        "Drag                  pan while zoomed in",
        "Hover a slot          show slot details",
        "Click a slot          compare the block across repeats",
        "Go to tree: Up/Down   move; Enter opens the slot comparison",
        "Esc                   close the inspector (asks for confirmation)",
        "",
        "Slot comparison: Left / Right previous / next error, click a slot label to show it, Esc close",
        "Sector viewer: Enter loads the sector, Esc close",
    )
)


def _legend_hex(rgb: tuple[int, ...]) -> str:
    return "#{:02x}{:02x}{:02x}".format(*rgb[:3])


# Rows of (swatch colour, marker, meaning); see ``_pack_legend_rows`` for headings and column breaks.
_INSPECTOR_LEGEND: tuple[tuple[str, str, str], ...] = (
    ("", "", "Frame preview: slot fill"),
    (_legend_hex(SLOT_OK_RGBA), "", "block checksum OK"),
    (_legend_hex(SLOT_REPAIRED_RGBA), "", "block OK after repair"),
    (_legend_hex(SLOT_BAD_RGBA), "", "block checksum BAD"),
    *(
        (_legend_hex(SYNC_FILL_RGBA[sync_value]), "", f"{SYNC_LABELS[sync_value][0]} slot")
        for sync_value in SYNC_FILL_RGBA
    ),
    (_legend_hex(SLOT_HOVER_LINE), "", "slot under the mouse"),
    (_legend_hex(SLOT_SELECTED_RGBA), "", "selected slot (click, Go to, Slot comparison)"),
    ("", "", "Frame preview: guide lines (L)"),
    (_legend_hex(ANCHOR_RGBA), "", "sync anchor column"),
    (_legend_hex(BBOX_TOP_RGBA), "", "top edge of the data area (y0)"),
    (_legend_hex(BBOX_BOTTOM_RGBA), "", "bottom edge of the data area (y1)"),
    (_legend_hex(SAMPLE_POINT_RGB), "", "bit sample point (Sampling view)"),
    ("", "", ""),
    ("", "", "Slot labels beside the preview"),
    (_legend_hex(PREVIEW_OK_RGB), "(+)", "block the decoder selected for the track"),
    (_legend_hex(PREVIEW_TEXT_RGB), "", "valid block, not selected"),
    (_legend_hex(PREVIEW_BAD_RGB), "(-)", "block with a bad checksum"),
    (_legend_hex(PREVIEW_DIM_RGB), "(X)", "unexpected header, or slot not recognized"),
    ("", "(N)", "non-data slot, coloured by its sync type"),
    ("", "", "Slot comparison and sector viewer"),
    (OK_COLOR, "", "checksum OK"),
    (BAD_COLOR, "", "checksum BAD"),
    (ACCENT_COLOR, "", "repaired block (sector viewer)"),
    (MUTED_COLOR, "", "slot without a data block"),
    (_COMPARISON_CURRENT_ROW_BG, "", "current slot row"),
    ("#00ff00", "", "overlay: base slot only"),
    ("#ff0000", "", "overlay: compared slot only"),
    ("#ffff00", "", "overlay: set in both slots"),
    ("", "★", "decoder's choice (sector viewer)"),
)
_FRAME_INFO_FIELDS = (
    ("frame", "Frame"),
    ("time", "Video time"),
    ("track", "Track"),
    ("geometry", "Geometry"),
    ("anchors", "Sync anchors"),
    ("slots", "Slots"),
    ("zoom", "Zoom"),
)
_SLOT_INFO_FIELDS = (
    ("slot", "Slot"),
    ("sync", "Sync"),
    ("status", "Status"),
    ("block", "Block"),
    ("checksum", "Checksum"),
    ("selection", "Selection"),
    ("repair", "Repair"),
)


# ── Main GUI class ────────────────────────────────────────────────────────────


class VbsInspector:
    """Interactive tkinter decode inspector.  Call ``run()`` to open the window."""

    _DEFAULT_CANVAS_W = 860
    _DEFAULT_CANVAS_H = 600

    def __init__(
        self,
        source: FrameSource,
        initial_bbox: tuple[int, int, int, int],
        initial_frame: int | None = None,
        initial_sample_effort: int = 1,
        vbss_path: Path | None = None,
        initial_target: dict[str, object] | None = None,
        loaded_dump: VbsDiskDump | VbsFileDump | None = None,
    ) -> None:
        self._source = source
        self._fallback_bbox = initial_bbox
        self._vbss_path = vbss_path
        self._initial_target = initial_target
        self._initialize_cached_state()
        self._dump_cache: dict[Path, VbsDiskDump | VbsFileDump | None] = {}
        if vbss_path is not None and loaded_dump is not None:
            self._dump_cache[vbss_path.resolve()] = loaded_dump
        self._apply_cached_scan_mode()
        self._frames = source.frame_numbers()
        if not self._frames:
            raise ValueError("source has no frames")
        self._frames = self._frames_in_vbss_range(self._frames)

        self._latched_sync_geometry: FrameGeometry | None = None
        target_frame = initial_target.get("frame") if initial_target is not None else None
        if (
            initial_target is not None
            and initial_target.get("kind") in {"frame", "slot"}
            and isinstance(target_frame, int)
            and not isinstance(target_frame, bool)
        ):
            # An explicit --frame/--slot target opens exactly there; only an untargeted start snaps to a header.
            initial_frame = target_frame
        else:
            initial_frame = self._preferred_initial_frame(initial_frame)
        self._frame_idx = self._resolve_initial_frame_index(initial_frame)
        self._initialize_view_state(initial_bbox, initial_sample_effort)
        self._initialize_widget_refs()

    def _initialize_cached_state(self) -> None:
        self._sequence_entries_cache: list[dict] | None = None
        self._goto_groups_cache: list[GotoGroup] | None = None
        self._expanded_error_items_cache: dict[
            tuple,
            list[tuple[str, int, int | None, list[int] | None, int | None]],
        ] = {}
        self._goto_error_entries: dict[tuple[int | None, str, int], dict] = {}
        self._comparison_error_targets_cache: list[dict[str, object]] | None = None

    def _resolve_initial_frame_index(self, initial_frame: int | None) -> int:
        if initial_frame is None:
            return 0
        try:
            return self._frames.index(initial_frame)
        except ValueError:
            return 0

    def _initialize_view_state(self, initial_bbox: tuple[int, int, int, int], initial_sample_effort: int) -> None:
        self._tab_mode = "raw"  # "raw" | "mask" | "sample"
        self._sample_effort = initial_sample_effort
        self._show_slots = True
        self._show_lines = True
        self._zoom = 1.0
        self._pan_sx: float | None = None
        self._pan_sy: float | None = None
        self._drag_start: tuple[int, int, float, float] | None = None
        self._canvas_w = self._DEFAULT_CANVAS_W
        self._canvas_h = self._DEFAULT_CANVAS_H
        self._resize_after: object | None = None
        self._gray_cache: tuple[int, np.ndarray] | None = None
        self._slot_infos: list[SlotInfo] = []
        self._frame_geometry = FrameGeometry(bbox=initial_bbox, anchor_xs=None, source="fallback")
        self._hover_slot_idx: int | None = None
        self._selected_slot_idx: int | None = None
        self._goto_highlight_slot_idx: int | None = None

    def _initialize_widget_refs(self) -> None:
        self._root = None
        self._canvas = None
        self._photo = None
        self._theme = None
        self._var_frame = None
        self._var_frame_position = None
        self._var_status = None
        self._info_vars: dict[str, object] = {}
        self._slot_vars: dict[str, object] = {}
        self._info_value_labels: dict[str, object] = {}
        self._txt_detail = None
        self._tab_mode_var = None
        self._show_slots_var = None
        self._show_lines_var = None
        self._right_notebook = None
        self._btn_slots = None
        self._btn_lines = None
        self._btn_sector_viewer = None
        self._var_goto_frame = None
        self._goto_tree = None
        self._goto_tree_frames: dict[str, int] = {}
        self._goto_tree_slots: dict[str, int] = {}
        self._goto_tree_bad_sectors: dict[str, tuple[int, int, list[int]]] = {}
        self._goto_tree_lazy_specs: dict[str, dict[str, object]] = {}
        self._goto_tree_lazy_placeholders: set[str] = set()
        self._comparison_win = None
        self._comparison_entries = []
        self._comparison_index = 0
        self._comparison_overlay_base_index: int | None = None
        self._comparison_overlay_current_index: int | None = None
        self._comparison_error_targets = []
        self._comparison_target_index: int | None = None
        self._comparison_view_mode = "stacked"
        self._comparison_tab_mode = "raw"
        self._comparison_zoom = 1.0
        self._comparison_pan_sx: float | None = None
        self._comparison_pan_sy: float | None = None
        self._comparison_drag_start: tuple[int, int, float, float] | None = None
        self._comparison_canvas_w = 1120
        self._comparison_canvas_h = 660
        self._comparison_view_var = None
        self._comparison_image_var = None
        self._comparison_content_canvas = None
        self._comparison_stack_frame = None
        self._comparison_overlay_frame = None
        self._comparison_stack_image_labels = []
        self._comparison_overlay_image_label = None
        self._comparison_status_var = None
        self._comparison_nav_buttons: dict[int, object] = {}
        self._comparison_photo_refs = []
        self._sector_win = None
        self._sector_model: SectorViewerModel | None = None
        self._sector_selected_indices: dict[int, int] = {}
        self._sector_hex_text = None
        self._sector_status_var = None
        self._sector_number_var = None
        self._sector_rows_parent = None
        self._sector_hex_parent = None
        self._sector_rows_frame = None
        self._sector_location_var = None
        self._sector_check_labels: dict[str, object] = {}
        self._sector_button_refs: dict[tuple[int, int], object] = {}
        self._tooltip_window = None
        self._tooltip_slot_idx: int | None = None
        self._trackbar = None
        self._trackbar_var = None
        self._waiting_label = None
        self._mouse_down_xy: tuple[int, int] | None = None

    def _set_status_message(self, text: str, current: int | None = None, total: int | None = None) -> None:
        display_text = text
        if total is not None and total > 0 and current is not None:
            pct = max(0, min(100, int(round((current / total) * 100))))
            display_text = f"{text}\n\n{pct}%"
        self._show_busy_overlay(display_text)
        root = getattr(self, "_root", None)
        if root is not None:
            with suppress(Exception):
                root.update_idletasks()

    def _vbss_paths(self) -> list[Path]:
        if self._vbss_path is not None:
            return [self._vbss_path]
        source_path = getattr(self._source, "source_path", None)
        if not isinstance(source_path, Path):
            return []
        vbs_dir = source_path.parent / source_path.stem
        if not vbs_dir.is_dir():
            return []
        return sorted(vbs_dir.glob("*.vbss"))

    def _load_cached_vbss_dump(self, vbs_path: Path) -> VbsDiskDump | VbsFileDump | None:
        key = vbs_path.resolve()
        if key not in self._dump_cache:
            try:
                self._dump_cache[key] = load_any_vbs_dump(vbs_path)
            except Exception:
                self._dump_cache[key] = None
        return self._dump_cache[key]

    def _header_frames_from_vbss_payloads(self) -> list[int]:
        header_frames: list[int] = []
        for vbs_path in self._vbss_paths():
            dump = self._load_cached_vbss_dump(vbs_path)
            if dump is None:
                continue
            geo = dump.video_geometry
            if not isinstance(geo, dict):
                continue
            header_frame = geo.get("header_frame")
            if isinstance(header_frame, int) and not isinstance(header_frame, bool):
                header_frames.append(header_frame)
        return header_frames

    def _apply_cached_scan_mode(self) -> None:
        set_scan_mode = getattr(self._source, "set_scan_mode", None)
        source = self._source
        if not callable(set_scan_mode):
            return
        vbss_paths = self._vbss_paths()
        for vbs_path in vbss_paths:
            dump = self._load_cached_vbss_dump(vbs_path)
            if dump is None:
                continue
            invocation = dump.invocation
            if not isinstance(invocation, dict):
                continue
            parity = invocation.get("repeated_field_parity")
            if parity in (0, 1) and hasattr(source, "repeated_field_parity"):
                source.repeated_field_parity = parity
            ntsc_in_pal = invocation.get("ntsc_in_pal")
            if isinstance(ntsc_in_pal, bool):
                source.ntsc_in_pal = ntsc_in_pal
            scan = invocation.get("scan")
            if scan in ("p", "i"):
                set_scan_mode(scan)
                return
        if vbss_paths:
            return
        for entry in self._load_sequence_cache_entries():
            invocation = entry.get("invocation")
            if not isinstance(invocation, dict):
                continue
            ntsc_in_pal = invocation.get("ntsc_in_pal")
            if isinstance(ntsc_in_pal, bool):
                source.ntsc_in_pal = ntsc_in_pal
            scan = invocation.get("scan")
            if scan in ("p", "i"):
                set_scan_mode(scan)
                return

    def _frame_nr(self) -> int:
        return self._frames[self._frame_idx]

    def _display_frame_id(self, frame_nr: int) -> str:
        formatter = getattr(self._source, "display_frame_id", None)
        if callable(formatter):
            try:
                display = formatter(frame_nr)
            except Exception:
                display = None
            if isinstance(display, str) and display:
                return display
        return str(frame_nr)

    def _format_error_frame_label(self, frame_nr: int, error_entry: dict) -> str:
        label = format_error_frame_label(frame_nr, error_entry)
        display_id = self._display_frame_id(frame_nr)
        if display_id == str(frame_nr):
            return label
        return label.replace(f"Frame {frame_nr}:", f"Frame {display_id}:", 1)

    def _load_raw_gray(self, n: int) -> np.ndarray:
        if self._gray_cache and self._gray_cache[0] == n:
            return self._gray_cache[1]
        gray = raw_display_gray(self._source, n)
        self._gray_cache = (n, gray)
        return gray

    def _fit_scale(self) -> float:
        gray = self._load_raw_gray(self._frame_nr())
        rw, rh = rendered_preview_size(gray)
        return min(self._canvas_w / rw, self._canvas_h / rh)

    def _current_view_state(self, gray: np.ndarray) -> ViewState:
        image_width, image_height = rendered_preview_size(gray)
        fit_scale = min(self._canvas_w / image_width, self._canvas_h / image_height)
        effective = fit_scale * max(1.0, self._zoom)

        if self._zoom <= 1.0001:
            display_width = max(1, int(image_width * effective))
            display_height = max(1, int(image_height * effective))
            return ViewState(
                effective=effective,
                crop_x0=0,
                crop_y0=0,
                display_width=display_width,
                display_height=display_height,
                canvas_x=max(0, (self._canvas_w - display_width) // 2),
                canvas_y=max(0, (self._canvas_h - display_height) // 2),
            )

        full_width = max(1, int(image_width * effective))
        full_height = max(1, int(image_height * effective))
        cx = int((self._pan_sx if self._pan_sx is not None else image_width / 2.0) * effective)
        cy = int((self._pan_sy if self._pan_sy is not None else image_height / 2.0) * effective)
        crop_x0 = max(0, cx - self._canvas_w // 2)
        crop_y0 = max(0, cy - self._canvas_h // 2)
        crop_x1 = min(full_width, crop_x0 + self._canvas_w)
        crop_y1 = min(full_height, crop_y0 + self._canvas_h)
        if crop_x1 - crop_x0 < self._canvas_w and crop_x0 > 0:
            crop_x0 = max(0, crop_x1 - self._canvas_w)
        if crop_y1 - crop_y0 < self._canvas_h and crop_y0 > 0:
            crop_y0 = max(0, crop_y1 - self._canvas_h)
        display_width = crop_x1 - crop_x0
        display_height = crop_y1 - crop_y0
        return ViewState(
            effective=effective,
            crop_x0=crop_x0,
            crop_y0=crop_y0,
            display_width=display_width,
            display_height=display_height,
            canvas_x=max(0, (self._canvas_w - display_width) // 2),
            canvas_y=max(0, (self._canvas_h - display_height) // 2),
        )

    def _slot_index_at_canvas(self, event_x: int, event_y: int) -> int | None:
        bbox = self._frame_geometry.bbox
        gray = self._load_raw_gray(self._frame_nr())
        view = self._current_view_state(gray)
        if not (
            view.canvas_x <= event_x < view.canvas_x + view.display_width
            and view.canvas_y <= event_y < view.canvas_y + view.display_height
        ):
            return None
        src_x = (event_x - view.canvas_x + view.crop_x0) / view.effective - PREVIEW_LEFT_GUTTER
        src_y = (event_y - view.canvas_y + view.crop_y0) / view.effective
        if bbox is None:
            return None
        left, top, right, bottom = bbox
        if not (left <= src_x < right and top <= src_y < bottom):
            return None
        scale_y = (bottom - top) / constants.FRAME_HEIGHT
        if scale_y <= 0:
            return None
        logical_row = int((src_y - top) / scale_y)
        if logical_row < 0 or logical_row >= constants.FRAME_HEIGHT:
            return None
        if self._frame_geometry.source == "cached filesystem":
            for sec_idx, (sec_start, sec_end) in enumerate(self._rs_sections()):
                if sec_start <= logical_row < sec_end:
                    return sec_idx
            return None
        slot_index = logical_row // BLOCK_HEIGHT
        if 0 <= slot_index < constants.BLOCKS_PER_FRAME:
            return slot_index
        return None

    def _rs_sections(self) -> tuple[tuple[int, int], ...]:
        """RS TOP/MID/BOTTOM row ranges stored in the FAST file dump (active video system layout otherwise)."""
        for entry in self._load_sequence_cache_entries():
            rows = entry.get("rs_section_rows")
            if isinstance(rows, tuple) and rows:
                return rows
        return default_rs_section_rows()

    def _select_default_slot(self) -> None:
        if self._selected_slot_idx is not None and 0 <= self._selected_slot_idx < len(self._slot_infos):
            return
        for index, info in enumerate(self._slot_infos):
            if info.decoded_block is not None or info.sync_value in SYNC_LABELS:
                self._selected_slot_idx = index
                return
        self._selected_slot_idx = 0 if self._slot_infos else None

    def _format_track_name(self, track_nr: int | None) -> str:
        if track_nr is None:
            return "-"
        return f"T{track_nr // 2:02d}.{track_nr % 2}"

    def _frame_track_context(self, frame_nr: int | None = None) -> tuple[int | None, int | None]:
        target_frame = self._frame_nr() if frame_nr is None else frame_nr
        cached_payload = self._cached_frame_payload(target_frame)
        cached_track_nr = cached_payload.get("track_nr") if isinstance(cached_payload, dict) else None
        first_data_frame = self._first_data_frame_for_frame(target_frame)
        if isinstance(cached_track_nr, int) and not isinstance(cached_track_nr, bool):
            return first_data_frame, cached_track_nr
        if self._is_file_backup_frame(target_frame):
            return first_data_frame, None
        return first_data_frame, self._track_nr_for_frame(first_data_frame, target_frame)

    def _frame_track_context_text(self, frame_nr: int | None = None) -> str | None:
        _first_data_frame, track_nr = self._frame_track_context(frame_nr)
        if track_nr is None:
            return None
        abs_sector_start = track_nr * SECTORS_PER_TRACK
        abs_sector_end = abs_sector_start + SECTORS_PER_TRACK - 1
        return f"track={self._format_track_name(track_nr)}  sectors={abs_sector_start:04d}-{abs_sector_end:04d}"

    def _slot_summary_text(self, slot_index: int) -> str:
        if not (0 <= slot_index < len(self._slot_infos)):
            return ""
        info = self._slot_infos[slot_index]
        track_context = self._frame_track_context_text()
        if info.sync_value in RS_SYNC_LABELS:
            rs_label = RS_SYNC_LABELS[info.sync_value]
            blk = f"0x{info.block_nr:02X}" if info.block_nr is not None else "-"
            summary = f"{rs_label}  block={blk}  {info.status}"
            return f"{summary}  {track_context}" if track_context else summary
        label, _ = SYNC_LABELS.get(info.sync_value, SYNC_LABEL_DEFAULT)
        block = info.decoded_block
        if block is None:
            summary = f"slot {slot_index:02d}  {label}"
            return f"{summary}  {track_context}" if track_context else summary
        checksum_kind = block.checksum_match_kind(normalized=True)
        block_text = f"{info.block_nr:03d}" if info.block_nr is not None else "unknown"
        summary = f"slot {slot_index:02d}  {label}  block={block_text}  status={info.status}  checksum={checksum_kind}"
        if track_context:
            summary = f"{summary}  {track_context}"
        if block.repair_actions:
            summary = f"{summary}  repair={', '.join(block.repair_actions)}"
        selection = info.selection_info
        if selection is None:
            return summary
        if not selection.eligible:
            return f"{summary}  selection=ignored ({selection.selection_reason or 'n/a'})"
        if selection.selected:
            return (
                f"{summary}  selection=selected {selection.candidate_rank}/{selection.candidate_count} "
                f"{selection.mode} ({selection.selection_reason or 'selected'})"
            )
        return (
            f"{summary}  selection=alt {selection.candidate_rank}/{selection.candidate_count} "
            f"{selection.mode} ({selection.selection_reason or 'not selected'})"
        )

    def _show_slot_tooltip(self, event_x: int, event_y: int, slot_index: int) -> None:
        if self._root is None or self._canvas is None or not (0 <= slot_index < len(self._slot_infos)):
            return
        x = self._canvas.winfo_rootx() + event_x + 18
        y = self._canvas.winfo_rooty() + event_y + 18
        if self._tooltip_window is not None and self._tooltip_slot_idx == slot_index:
            self._tooltip_window.geometry(f"+{x}+{y}")
            return
        self._hide_slot_tooltip()
        fields = self._slot_fields(slot_index)
        title = f"Slot {fields['slot'][0]}  ·  {fields['sync'][0]}"
        body_lines = [
            f"{caption}: {fields[key][0]}"
            for key, caption in _SLOT_INFO_FIELDS
            if key not in ("slot", "sync") and fields[key][0] != "–"
        ]
        track_context = self._frame_track_context_text()
        if track_context:
            body_lines.append(track_context)
        body_lines.append("Click to compare this block across repeats.")
        self._tooltip_window = show_tooltip_window(self._root, x, y, title, "\n".join(body_lines))
        self._tooltip_slot_idx = slot_index

    def _hide_slot_tooltip(self) -> None:
        if self._tooltip_window is not None:
            self._tooltip_window.destroy()
        self._tooltip_window = None
        self._tooltip_slot_idx = None

    def _update_tab_buttons(self) -> None:
        if self._tab_mode_var is not None and self._tab_mode_var.get() != self._tab_mode:
            self._tab_mode_var.set(self._tab_mode)

    def _toggle_slots(self) -> None:
        self._show_slots = not self._show_slots
        if self._show_slots_var is not None:
            self._show_slots_var.set(self._show_slots)
        self._redraw()

    def _toggle_lines(self) -> None:
        self._show_lines = not self._show_lines
        if self._show_lines_var is not None:
            self._show_lines_var.set(self._show_lines)
        self._redraw()

    def _show_busy_overlay(self, text: str) -> None:
        import tkinter as tk

        canvas = getattr(self, "_canvas", None)
        if canvas is None:
            return
        if getattr(self, "_waiting_label", None) is None:
            theme = getattr(self, "_theme", None)
            self._waiting_label = tk.Label(
                canvas,
                bg="#202020",
                fg="#e6e6e6",
                font=theme.title if theme is not None else None,
                justify=tk.CENTER,
                padx=28,
                pady=22,
            )
            self._waiting_label.place(relx=0.5, rely=0.5, anchor=tk.CENTER)
        self._waiting_label.configure(text=text)

    def _on_canvas_motion(self, event) -> None:
        slot_index = self._slot_index_at_canvas(event.x, event.y)
        if slot_index == self._hover_slot_idx:
            if slot_index is not None:
                self._show_slot_tooltip(event.x, event.y, slot_index)
            return
        self._hover_slot_idx = slot_index
        if slot_index is None:
            self._hide_slot_tooltip()
        else:
            self._selected_slot_idx = slot_index
            self._show_slot_tooltip(event.x, event.y, slot_index)
            self._update_slot_detail()
        self._redraw()

    def _on_canvas_leave(self, _event) -> None:
        self._hover_slot_idx = None
        self._hide_slot_tooltip()
        self._redraw()

    # ── Navigation / mutation ─────────────────────────────────────────────────

    def _clear_goto_highlight(self) -> None:
        self._goto_highlight_slot_idx = None

    def _navigate(self, delta: int) -> None:
        new = max(0, min(len(self._frames) - 1, self._frame_idx + delta))
        if new == self._frame_idx:
            return
        self._frame_idx = new
        self._gray_cache = None
        self._clear_goto_highlight()
        self._sync_trackbar()
        self._refresh()

    def _on_trackbar_change(self, value: str) -> None:
        new = int(float(value))
        if new == self._frame_idx:
            return
        self._frame_idx = new
        self._gray_cache = None
        self._clear_goto_highlight()
        self._refresh()

    def _sync_trackbar(self) -> None:
        if self._trackbar_var is not None:
            self._trackbar_var.set(self._frame_idx)

    def _bbox_from_anchor_ys(
        self, d: dict, *, y0_key: str = "y0", y1_key: str = "y1"
    ) -> tuple[int, int, int, int] | None:
        anchor_xs = d.get("anchor_xs")
        y0 = d.get(y0_key)
        y1 = d.get(y1_key)
        if not isinstance(anchor_xs, list) or len(anchor_xs) != 4:
            return None
        if not all(isinstance(x, int) and not isinstance(x, bool) for x in anchor_xs):
            return None
        if not isinstance(y0, int) or isinstance(y0, bool):
            return None
        if not isinstance(y1, int) or isinstance(y1, bool):
            return None
        repeat_width = (anchor_xs[3] - anchor_xs[0]) / 3.0
        left = anchor_xs[0]
        right = round(anchor_xs[3] + repeat_width)
        if left >= right or y0 >= y1:
            return None
        return (left, y0, right, y1)

    def _apply_frame_top(
        self, bbox: tuple[int, int, int, int], entry: dict, frame_nr: int
    ) -> tuple[int, int, int, int]:
        """Adjust bbox y0/y1 using per-frame frame_top if available."""
        frame_tops = entry.get("frame_tops")
        if not isinstance(frame_tops, dict):
            return bbox
        ft = frame_tops.get(frame_nr)
        if not isinstance(ft, int) or isinstance(ft, bool):
            return bbox
        left, top, right, bottom = bbox
        height = bottom - top
        return (left, ft, right, ft + height)

    def _load_sequence_cache_entries(self) -> list[dict]:
        if self._sequence_entries_cache is not None:
            return self._sequence_entries_cache

        vbss_paths = self._vbss_paths()
        entries = self._load_sequence_entries_from_vbss_paths(vbss_paths)
        self._sequence_entries_cache = entries
        return entries

    def _load_sequence_entries_from_vbss_paths(self, vbss_paths: list[Path]) -> list[dict]:
        if not vbss_paths:
            return []

        entries: list[dict] = []
        total_paths = len(vbss_paths)
        self._set_status_message(f"Loading cached analysis: {total_paths} .vbss file(s)...", 0, total_paths)
        for index, vbs_path in enumerate(vbss_paths, start=1):
            entry = self._load_sequence_entry_from_vbss_path(vbs_path, index=index, total_paths=total_paths)
            if entry is not None:
                entries.append(entry)
        return entries

    def _load_sequence_entry_from_vbss_path(self, vbs_path: Path, *, index: int, total_paths: int) -> dict | None:
        self._set_status_message(
            f"Loading cached analysis {index}/{total_paths}: {vbs_path.name}",
            index - 1,
            total_paths,
        )
        dump = self._load_cached_vbss_dump(vbs_path)
        if dump is None:
            return None
        self._set_status_message(
            f"Loading cached analysis {index}/{total_paths}: {vbs_path.name}",
            index,
            total_paths,
        )
        if isinstance(dump, VbsFileDump):
            return self._sequence_entry_from_file_dump(dump)
        return self._sequence_entry_from_dump(dump)

    def _sequence_entry_from_file_dump(self, dump: VbsFileDump) -> dict:
        """Sequence entry of a FileSystem/FAST/FASTCOMPR backup; every value comes from the file dump."""
        entry = self._base_sequence_entry_from_dump(dump)
        is_fast = dump.backup_type_code in _FAST_BACKUP_TYPE_CODES
        decode = entry.setdefault("decode", {})
        decode["decode_kind"] = "filesystem"
        decode["last_frame"] = dump.last_frame
        entry["file_chunks"] = dump.chunks
        entry["file_backup_type"] = dump.backup_type_name or f"type {dump.backup_type_code}"
        entry["data_sync_frames"] = sorted(
            set(self._coerce_int_list(entry.get("data_sync_frames"))) | set(dump.tracksync_frames)
        )
        if dump.invocation:
            entry["invocation"] = dump.invocation
        rs_sections = (dump.video_geometry or {}).get("fast_rs_sections")
        if is_fast and isinstance(rs_sections, list):
            entry["rs_section_rows"] = tuple((int(start), int(end)) for start, end in rs_sections)
        frame_types = self._frame_types_from_entry(entry)
        cached_frames: dict[int, dict[str, object]] = {}
        for frame in dump.frames:
            cached_frames[frame.frame_number] = {
                "track_nr": None,
                "first_data_frame": dump.first_data_frame,
                "slot_infos": self._slot_infos_from_file_frame(frame, is_fast=is_fast),
                "slot_errors": [],
                "frame_top": None,
                "file_frame": frame,
            }
            frame_types.setdefault(str(frame.frame_number), "data")
        entry["frame_types"] = frame_types
        entry["_cached_frames"] = cached_frames
        return entry

    @staticmethod
    def _slot_infos_from_file_frame(frame: VbsFileFrameReport, *, is_fast: bool) -> list[SlotInfo]:
        statuses = frame.slot_statuses
        if is_fast:
            numbers = frame.rs_block_numbers
            return [
                SlotInfo(
                    statuses[index] if index < len(statuses) else "none",
                    None if numbers is None else numbers[index],
                    sync_value,
                )
                for index, sync_value in enumerate((RS_SYNC_TOP, RS_SYNC_MID, RS_SYNC_BOT))
            ]
        result: list[SlotInfo] = []
        for index, block in enumerate(file_frame_effective_blocks(frame)):
            status = statuses[index] if index < len(statuses) else "none"
            block_nr = None if status == "none" else block.normalized_block_number
            result.append(SlotInfo(status, block_nr, block.normalized_header_sync, decoded_block=block))
        return result

    def _sequence_entry_from_dump(self, dump) -> dict:
        entry = self._base_sequence_entry_from_dump(dump)
        self._populate_sequence_entry_from_tracks(entry, dump)
        self._populate_sequence_entry_metadata(entry, dump)
        self._populate_sequence_entry_cached_frames(entry, dump)
        return entry

    def _base_sequence_entry_from_dump(self, dump) -> dict:
        geo = dump.video_geometry or {}
        entry: dict = {
            "header": self._header_dict_from_dump_geometry(dump.label, geo),
            "first_data_frame": dump.first_data_frame,
        }
        for source_key, target_key in (
            ("approx_y0", "approx_y0"),
            ("approx_y1", "approx_y1"),
            ("sync_anchor_xs", "anchor_xs"),
            ("header_frame", "header_frame"),
            ("sync_frames", "sync_frames"),
            ("data_sync_frames", "data_sync_frames"),
            ("row_offset", "row_offset"),
        ):
            if source_key in geo:
                entry[target_key] = geo[source_key]
        data_decode = self._data_decode_dict_from_dump_geometry(geo)
        if data_decode is not None:
            entry["data_decode"] = data_decode
        return entry

    def _header_dict_from_dump_geometry(self, label: str, geo: dict) -> dict:
        header_dict: dict = {"name": label}
        for source_key, target_key in (
            ("header_anchor_xs", "anchor_xs"),
            ("header_y0", "y0"),
            ("header_y1", "y1"),
            ("header_type_code", "type_code"),
            ("header_block_indices", "block_indices"),
            ("header_backupsync_slot", "backupsync_slot"),
            ("header_tracksync_slot", "tracksync_slot"),
        ):
            if source_key in geo:
                header_dict[target_key] = geo[source_key]
        return header_dict

    def _data_decode_dict_from_dump_geometry(self, geo: dict) -> dict | None:
        if "data_decode_bbox" not in geo:
            return None
        data_decode: dict = {"frames": geo.get("data_decode_frames")}
        for source_key, target_key in (
            ("data_decode_y0", "y0"),
            ("data_decode_y1", "y1"),
            ("anchor_xs", "anchor_xs"),
        ):
            if source_key in geo:
                data_decode[target_key] = geo[source_key]
        return data_decode

    def _populate_sequence_entry_from_tracks(self, entry: dict, dump) -> None:
        frame_tops: dict[int, int] = {}
        error_frames_by_nr: dict[int, dict[str, int]] = {}
        for track in dump.tracks:
            for frame_report in track.frame_reports:
                self._update_frame_top_cache(frame_tops, frame_report)
                self._merge_error_frame_entry(error_frames_by_nr, frame_report)
        if frame_tops:
            entry["frame_tops"] = frame_tops
        if error_frames_by_nr:
            entry.setdefault("decode", {})["error_frames"] = [
                error_frames_by_nr[frame_nr] for frame_nr in sorted(error_frames_by_nr)
            ]

    def _update_frame_top_cache(self, frame_tops: dict[int, int], frame_report) -> None:
        if frame_report.frame_top is not None:
            frame_tops[frame_report.frame_number] = frame_report.frame_top

    def _slot_error_identity(self, slot_error: dict[str, object]) -> tuple[str, int, int | None] | None:
        category = slot_error.get("category")
        slot_index = slot_error.get("slot_index")
        block_number = slot_error.get("block_number")
        if not isinstance(category, str):
            return None
        if not isinstance(slot_index, int) or isinstance(slot_index, bool):
            return None
        if not isinstance(block_number, int) or isinstance(block_number, bool):
            block_number = None
        return (category, slot_index, block_number)

    def _dedupe_slot_errors(self, slot_errors: list[dict[str, object]]) -> list[dict[str, object]]:
        seen: set[tuple[str, int, int | None]] = set()
        unique: list[dict[str, object]] = []
        for slot_error in slot_errors:
            if not isinstance(slot_error, dict):
                continue
            identity = self._slot_error_identity(slot_error)
            if identity is None or identity in seen:
                continue
            seen.add(identity)
            unique.append(slot_error)
        return unique

    def _normalize_error_entry(self, error_entry: dict[str, object]) -> None:
        count_keys = (
            "unknown_slots",
            "missing_slots",
            "bad_checksum_slots",
            "out_of_range_slots",
            "out_of_order_slots",
            "non_data_slots",
            "empty_slots",
            "tracksync_slots",
        )
        slot_errors = error_entry.get("slot_errors")
        if not isinstance(slot_errors, list) or not slot_errors:
            total_errors = sum(
                int(error_entry.get(key, 0))
                for key in count_keys
                if isinstance(error_entry.get(key), int) and not isinstance(error_entry.get(key), bool)
            )
            if total_errors > 0:
                error_entry["total_errors"] = total_errors
            else:
                error_entry.pop("total_errors", None)
            return

        unique_slot_errors = self._dedupe_slot_errors(slot_errors)
        error_entry["slot_errors"] = unique_slot_errors
        category_to_key = {
            "Unknown": "unknown_slots",
            "Bad checksum": "bad_checksum_slots",
            "Out of range": "out_of_range_slots",
            "Out of order": "out_of_order_slots",
            "Non-data": "non_data_slots",
            "Empty": "empty_slots",
            "Tracksync": "tracksync_slots",
        }
        counts = {key: 0 for key in count_keys}
        for slot_error in unique_slot_errors:
            category = slot_error.get("category")
            if not isinstance(category, str):
                continue
            count_key = category_to_key.get(category)
            if count_key is not None:
                counts[count_key] += 1

        for key in count_keys:
            if key in error_entry or counts[key] > 0:
                error_entry[key] = counts[key]

        total_errors = sum(counts.values())
        if total_errors <= 0:
            total_errors = len(unique_slot_errors)
        if total_errors > 0:
            error_entry["total_errors"] = total_errors
        else:
            error_entry.pop("total_errors", None)

    def _merge_error_frame_entry(
        self,
        error_frames_by_nr: dict[int, dict[str, int]],
        frame_report,
    ) -> None:
        error_entry = self._error_frame_entry_from_report(frame_report)
        if error_entry is None:
            return
        self._normalize_error_entry(error_entry)
        previous = error_frames_by_nr.get(frame_report.frame_number)
        if previous is None:
            error_frames_by_nr[frame_report.frame_number] = error_entry
            return
        previous.setdefault("slot_errors", []).extend(error_entry.get("slot_errors", []))
        self._normalize_error_entry(previous)

    def _repaired_block_entries_from_dump(self, dump) -> dict[tuple, dict[str, object]]:
        """Repaired blocks as the decoder stored them: slot blocks with repair actions and remap copies."""
        entries: dict[tuple, dict[str, object]] = {}
        for track in dump.tracks:
            for report in track.frame_reports:
                numbers = tuple(getattr(report, "slot_block_numbers", ()) or ())
                for slot_index, block in enumerate(self._frame_report_slot_blocks(track, report)):
                    number = numbers[slot_index] if slot_index < len(numbers) else None
                    self._add_repaired_block_entry(
                        entries, track, report.start_index + slot_index, report.frame_number, slot_index, number, block
                    )
            for index, frame_nr, slot_index in getattr(track, "remap_sources", ()):
                if 0 <= index < len(track.blocks):
                    block = track.blocks[index]
                    self._add_repaired_block_entry(
                        entries, track, index, frame_nr, slot_index, block.normalized_block_number, block
                    )
        return entries

    def _add_repaired_block_entry(
        self,
        entries: dict[tuple, dict[str, object]],
        track,
        index: int,
        frame_nr: int,
        slot_index: int,
        block_nr: int | None,
        block,
    ) -> None:
        if block is None or block_nr is None or not block.repair_actions:
            return
        infos = tuple(getattr(track, "block_selection_infos", ()) or ())
        key = (track.track_nr if track.track_nr is not None else -1, frame_nr, slot_index, block_nr)
        entries[key] = {
            "track": track.track_nr,
            "frame": frame_nr,
            "slot": slot_index,
            "block": block_nr,
            "repair_actions": list(block.repair_actions),
            "selected": bool(infos[index].selected) if 0 <= index < len(infos) else False,
        }

    def _populate_sequence_entry_metadata(self, entry: dict, dump) -> None:
        # Sector verdicts come from the Phase 2 result stored by the video decode; dumps without it show none.
        phase2_result = getattr(dump, "phase2_result", None) or {}
        checksum_errors: dict[tuple[int, int], list[str]] = {}
        for source_key, reason in (("mfm_bad_sectors", "MFM"), ("dos_bad_sectors", "DOS")):
            for item in phase2_result.get(source_key, ()):
                if isinstance(item, (list, tuple)) and len(item) == 2:
                    checksum_errors.setdefault((item[0], item[1]), []).append(reason)
        entry["sector_numbers"] = {
            track.track_nr: tuple(track.sector_numbers)
            for track in reversed(dump.tracks)
            if track.track_nr is not None and track.sector_numbers
        }
        for source_key, target_key in (
            ("bad_sectors", "bad_sector_list"),
            ("missing_sectors", "bad_sector_list"),
            ("unconfirmed_sectors", "unconfirmed_sector_list"),
        ):
            sectors = phase2_result.get(source_key)
            if isinstance(sectors, list) and sectors:
                entry.setdefault("decode", {}).setdefault(target_key, []).extend(
                    [
                        {
                            "track": item[0],
                            "sector": item[1],
                            "checksum_errors": checksum_errors.get((item[0], item[1]), []),
                        }
                        for item in sectors
                        if isinstance(item, (list, tuple)) and len(item) == 2
                    ]
                )
        repaired_blocks = self._repaired_block_entries_from_dump(dump)
        if repaired_blocks:
            entry.setdefault("decode", {})["repaired_blocks"] = [
                repaired_blocks[key] for key in sorted(repaired_blocks)
            ]
        if dump.tracks:
            entry.setdefault("decode", {})["last_frame"] = self._last_reported_frame_from_dump(dump)
        if dump.invocation:
            entry["invocation"] = dump.invocation

    def _last_reported_frame_from_dump(self, dump) -> int:
        reported_frames = [frame_report.frame_number for track in dump.tracks for frame_report in track.frame_reports]
        if reported_frames:
            return max(reported_frames)
        return max(track.start_frame for track in dump.tracks)

    def _populate_sequence_entry_cached_frames(self, entry: dict, dump) -> None:
        frame_types = self._frame_types_from_entry(entry)
        cached_frames: dict[int, dict[str, object]] = {}
        for track in dump.tracks:
            for frame_report in track.frame_reports:
                decoded_track_nr = frame_report.decoded_track_nr
                own_track = decoded_track_nr is not None and decoded_track_nr == track.track_nr
                previous = cached_frames.get(frame_report.frame_number)
                if previous is not None and previous["own_track"] and not own_track:
                    continue
                cached_frames[frame_report.frame_number] = {
                    "track_nr": decoded_track_nr,
                    "own_track": own_track,
                    "repeat_number": frame_report.repeat_number,
                    "first_data_frame": dump.first_data_frame,
                    "slot_infos": self._slot_infos_from_frame_report(track, frame_report),
                    "slot_errors": self._cached_slot_errors_from_frame_report(frame_report),
                    "frame_top": frame_report.frame_top,
                }
                frame_types.setdefault(str(frame_report.frame_number), "data")
        if frame_types:
            entry["frame_types"] = frame_types
        if cached_frames:
            entry["_cached_frames"] = cached_frames

    def _frame_types_from_entry(self, entry: dict) -> dict[str, str]:
        frame_types: dict[str, str] = (
            dict(entry.get("frame_types")) if isinstance(entry.get("frame_types"), dict) else {}
        )
        for frame_nr in self._coerce_int_list(entry.get("sync_frames")):
            frame_types[str(frame_nr)] = "sync"
        header_frame = entry.get("header_frame")
        if isinstance(header_frame, int) and not isinstance(header_frame, bool):
            frame_types[str(header_frame)] = "header"
        for frame_nr in self._coerce_int_list(entry.get("data_sync_frames")):
            frame_types[str(frame_nr)] = "data_sync"
        return frame_types

    def _cached_slot_errors_from_frame_report(self, frame_report) -> list[dict[str, object]]:
        return [
            {
                "category": error.category,
                "slot_index": error.slot_index,
                "block_number": error.block_number,
            }
            for error in getattr(frame_report, "slot_errors", ())
        ]

    def _error_frame_entry_from_report(self, frame_report) -> dict | None:
        slot_errors = [
            {
                "category": err.category,
                "slot_index": err.slot_index,
                "block_number": err.block_number,
            }
            for err in getattr(frame_report, "slot_errors", ())
        ]
        entry = {
            "frame": frame_report.frame_number,
            "unknown_slots": int(getattr(frame_report, "unknown_slots", 0)),
            "missing_slots": int(getattr(frame_report, "missing_slots", 0)),
            "bad_checksum_slots": int(getattr(frame_report, "bad_checksum_slots", 0)),
            "out_of_range_slots": int(getattr(frame_report, "out_of_range_slots", 0)),
            "out_of_order_slots": int(getattr(frame_report, "out_of_order_slots", 0)),
            "non_data_slots": int(getattr(frame_report, "non_data_slots", 0)),
            "empty_slots": int(getattr(frame_report, "empty_slots", 0)),
            "tracksync_slots": int(getattr(frame_report, "tracksync_slots", 0)),
            "slot_errors": slot_errors,
        }
        total_errors = sum(
            entry[key]
            for key in (
                "unknown_slots",
                "missing_slots",
                "bad_checksum_slots",
                "out_of_range_slots",
                "out_of_order_slots",
                "non_data_slots",
                "empty_slots",
                "tracksync_slots",
            )
        )
        if total_errors <= 0:
            total_errors = len(slot_errors)
        if total_errors <= 0:
            return None
        entry["total_errors"] = total_errors
        return entry

    def _hide_busy_overlay(self) -> None:
        self._hide_waiting_overlay()

    def _hide_waiting_overlay(self) -> None:
        if self._waiting_label is not None:
            self._waiting_label.destroy()
            self._waiting_label = None

    def _parse_optional_frame_nr(self, value) -> int | None:
        if not isinstance(value, int) or isinstance(value, bool):
            return None
        return value if value in self._frames else None

    def _frame_index_from_goto_text(self, text: str) -> int | None:
        normalized = text.strip().upper()
        if not normalized:
            return None
        for index, frame_nr in enumerate(self._frames):
            if self._display_frame_id(frame_nr).upper() == normalized:
                return index
        try:
            target = int(normalized)
        except ValueError:
            return None
        try:
            return self._frames.index(target)
        except ValueError:
            return min(range(len(self._frames)), key=lambda i: abs(self._frames[i] - target))

    def _coerce_anchor_tuple(self, value) -> tuple[int, int, int, int] | None:
        if not isinstance(value, (list, tuple)) or len(value) != 4:
            return None
        anchor_xs = tuple(value)
        if not all(isinstance(item, int) and not isinstance(item, bool) for item in anchor_xs):
            return None
        return anchor_xs

    def _frame_report_slot_blocks(self, track, frame_report):
        slot_blocks = tuple(getattr(frame_report, "slot_blocks", ()) or ())
        if slot_blocks:
            return slot_blocks
        start_index = getattr(frame_report, "start_index", 0)
        block_count = getattr(frame_report, "block_count", 0)
        return tuple(track.blocks[start_index : start_index + block_count])

    def _slot_infos_from_frame_report(self, track, frame_report) -> list[SlotInfo]:
        slot_blocks = self._frame_report_slot_blocks(track, frame_report)
        slot_statuses = tuple(getattr(frame_report, "slot_statuses", ()))
        slot_block_numbers = tuple(getattr(frame_report, "slot_block_numbers", ()) or ())
        selection_infos = tuple(getattr(track, "block_selection_infos", ()) or ())
        start_index = getattr(frame_report, "start_index", 0)
        empty_slot_indices = set(getattr(frame_report, "empty_slot_indices", ()))
        slot_error_categories: dict[int, set[str]] = {}
        for slot_error in getattr(frame_report, "slot_errors", ()):
            slot_index = getattr(slot_error, "slot_index", None)
            category = getattr(slot_error, "category", None)
            if not isinstance(slot_index, int) or isinstance(slot_index, bool) or not isinstance(category, str):
                continue
            slot_error_categories.setdefault(slot_index, set()).add(category)
        result: list[SlotInfo] = []
        for slot_index in range(constants.BLOCKS_PER_FRAME):
            block = slot_blocks[slot_index] if slot_index < len(slot_blocks) else None
            absolute_index = start_index + slot_index
            selection_info = selection_infos[absolute_index] if 0 <= absolute_index < len(selection_infos) else None
            categories = slot_error_categories.get(slot_index, set())
            block_nr = slot_block_numbers[slot_index] if slot_index < len(slot_block_numbers) else None
            if slot_index in empty_slot_indices or "Empty" in categories:
                result.append(SlotInfo("none", None, EMPTY_SLOT, decoded_block=block, selection_info=selection_info))
                continue
            if block is None:
                if "Tracksync" in categories:
                    result.append(SlotInfo("none", None, TRACKSYNC))
                    continue
                if "Non-data" in categories:
                    result.append(SlotInfo("none", None, NON_DATA_SLOT))
                    continue
                if "Out of range" in categories:
                    result.append(SlotInfo("none", None, OUT_OF_RANGE_SLOT))
                    continue
                if "Out of order" in categories:
                    result.append(SlotInfo("none", None, OUT_OF_ORDER_SLOT))
                    continue
                result.append(SlotInfo("none", None, 0))
                continue
            if "Out of range" in categories:
                result.append(
                    SlotInfo(
                        "bad",
                        block_nr,
                        OUT_OF_RANGE_SLOT,
                        decoded_block=block,
                        selection_info=selection_info,
                    )
                )
                continue
            sync_value = block.normalized_header_sync
            if not block.normalized_header_is_expected:
                result.append(SlotInfo("none", None, sync_value, decoded_block=block, selection_info=selection_info))
                continue
            status = slot_statuses[slot_index] if slot_index < len(slot_statuses) else "none"
            result.append(
                SlotInfo(
                    status,
                    block_nr,
                    sync_value,
                    decoded_block=block,
                    selection_info=selection_info,
                )
            )
        return result

    def _synthetic_slot_infos_for_frame(self, frame_nr: int) -> list[SlotInfo]:
        frame_kind = self._cached_frame_kind(frame_nr)
        if frame_kind in ("sync", "data_sync"):
            return [SlotInfo("none", None, TRACKSYNC) for _ in range(constants.BLOCKS_PER_FRAME)]

        if frame_kind != "header":
            return [SlotInfo("none", None, 0) for _ in range(constants.BLOCKS_PER_FRAME)]

        # Header frame layout as the decoder stored it; missing values stay unmarked.
        result = [SlotInfo("none", None, 0) for _ in range(constants.BLOCKS_PER_FRAME)]
        entry = self._cached_sequence_entry_for_frame(frame_nr)
        header = entry.get("header") if isinstance(entry, dict) and isinstance(entry.get("header"), dict) else {}
        slot_kinds = [(header.get("backupsync_slot"), BACKUPSYNC), (header.get("tracksync_slot"), TRACKSYNC)]
        raw_indices = header.get("block_indices")
        if isinstance(raw_indices, list):
            slot_kinds.extend((slot_index, HEADER_DATA_SLOT) for slot_index in self._coerce_int_list(raw_indices))
        for slot_index, sync_value in slot_kinds:
            valid_slot = isinstance(slot_index, int) and not isinstance(slot_index, bool)
            if valid_slot and 0 <= slot_index < constants.BLOCKS_PER_FRAME:
                result[slot_index] = SlotInfo("none", None, sync_value)
        return result

    def _cached_frame_payload(self, frame_nr: int) -> dict[str, object] | None:
        for entry in self._load_sequence_cache_entries():
            cached_frames = entry.get("_cached_frames")
            if not isinstance(cached_frames, dict):
                continue
            payload = cached_frames.get(frame_nr)
            if isinstance(payload, dict):
                return payload
        return None

    def _cached_sequence_entry_for_frame(self, frame_nr: int) -> dict[str, object] | None:
        for entry in self._load_sequence_cache_entries():
            cached_frames = entry.get("_cached_frames")
            if isinstance(cached_frames, dict) and frame_nr in cached_frames:
                return entry
            sync_frames = tuple(self._coerce_int_list(entry.get("sync_frames")))
            data_sync_frames = tuple(self._coerce_int_list(entry.get("data_sync_frames")))
            if frame_nr in sync_frames or frame_nr in data_sync_frames:
                return entry
            header_frame = entry.get("header_frame")
            if isinstance(header_frame, int) and not isinstance(header_frame, bool):
                header_start = (sync_frames[-1] + 1) if sync_frames else header_frame
                if header_start <= frame_nr <= header_frame:
                    return entry
        return None

    def _cached_frame_kind(self, frame_nr: int) -> str | None:
        for entry in self._load_sequence_cache_entries():
            frame_types = entry.get("frame_types")
            if not isinstance(frame_types, dict):
                frame_types = None
            if isinstance(frame_types, dict):
                kind = frame_types.get(str(frame_nr))
                if isinstance(kind, str):
                    if kind == "first_data":
                        return "data"
                    return kind
            sync_frames = tuple(self._coerce_int_list(entry.get("sync_frames")))
            if frame_nr in sync_frames:
                return "sync"
            header_frame = entry.get("header_frame")
            if isinstance(header_frame, int) and not isinstance(header_frame, bool):
                header_start = (sync_frames[-1] + 1) if sync_frames else header_frame
                if header_start <= frame_nr <= header_frame:
                    return "header"
            data_sync_frames = tuple(self._coerce_int_list(entry.get("data_sync_frames")))
            if frame_nr in data_sync_frames:
                return "data_sync"
            cached_frames = entry.get("_cached_frames")
            if isinstance(cached_frames, dict) and frame_nr in cached_frames:
                return "data"
        return None

    def _preferred_initial_frame(self, requested_frame: int | None) -> int | None:
        header_frames = self._header_frames_from_vbss_payloads()
        if not header_frames:
            for entry in self._load_sequence_cache_entries():
                header_frame = self._parse_optional_frame_nr(entry.get("header_frame"))
                if header_frame is not None:
                    header_frames.append(header_frame)
        if not header_frames:
            return requested_frame
        if requested_frame is None:
            return min(header_frames)
        return min(header_frames, key=lambda frame_nr: abs(frame_nr - requested_frame))

    def _cached_geometry_for_frame(self, frame_nr: int) -> FrameGeometry | None:
        for entry in self._load_sequence_cache_entries():
            file_frame_geometry = self._file_frame_geometry(entry, frame_nr)
            if file_frame_geometry is not None:
                return file_frame_geometry
        return self._cached_disk_geometry_for_frame(frame_nr)

    def _cached_disk_geometry_for_frame(self, frame_nr: int) -> FrameGeometry | None:
        for entry in self._load_sequence_cache_entries():
            sync_frames = tuple(self._coerce_int_list(entry.get("sync_frames")))
            data_sync_frames = tuple(self._coerce_int_list(entry.get("data_sync_frames")))
            sync_bbox = self._bbox_from_anchor_ys(entry, y0_key="approx_y0", y1_key="approx_y1")
            header = entry.get("header") if isinstance(entry.get("header"), dict) else {}
            header_bbox = self._bbox_from_anchor_ys(header) or sync_bbox
            data_decode = entry.get("data_decode") if isinstance(entry.get("data_decode"), dict) else {}
            data_bbox = self._bbox_from_anchor_ys(data_decode) or header_bbox or sync_bbox

            header_frame = entry.get("header_frame")
            if not isinstance(header_frame, int) or isinstance(header_frame, bool):
                header_frame = None
            first_data_frame = entry.get("first_data_frame")
            if not isinstance(first_data_frame, int) or isinstance(first_data_frame, bool):
                first_data_frame = None
            data_frame_count = data_decode.get("frames")
            if not isinstance(data_frame_count, int) or isinstance(data_frame_count, bool) or data_frame_count <= 0:
                data_frame_count = None

            entry_row_offset_raw = entry.get("row_offset")
            entry_row_offset = (
                entry_row_offset_raw
                if isinstance(entry_row_offset_raw, int) and not isinstance(entry_row_offset_raw, bool)
                else None
            )

            sync_anchor_xs = self._coerce_anchor_tuple(entry.get("anchor_xs"))
            header_anchor_xs = self._coerce_anchor_tuple(header.get("anchor_xs")) or sync_anchor_xs
            data_anchor_xs = self._coerce_anchor_tuple(data_decode.get("anchor_xs")) or sync_anchor_xs

            if frame_nr in sync_frames:
                return FrameGeometry(bbox=sync_bbox, anchor_xs=sync_anchor_xs, source="cached sync")

            if header_frame is not None and header_bbox is not None:
                header_start = (sync_frames[-1] + 1) if sync_frames else header_frame
                if header_start <= frame_nr <= header_frame:
                    return FrameGeometry(bbox=header_bbox, anchor_xs=header_anchor_xs, source="cached header")

            if data_sync_frames and data_bbox is not None and data_sync_frames[0] <= frame_nr <= data_sync_frames[-1]:
                return FrameGeometry(bbox=data_bbox, anchor_xs=data_anchor_xs, source="cached data sync")

            decode_section = entry.get("decode") if isinstance(entry.get("decode"), dict) else {}
            decode_kind = decode_section.get("decode_kind")
            header_type_code = header.get("type_code")
            is_fast_filesystem = (
                decode_kind == "filesystem"
                and isinstance(header_type_code, int)
                and not isinstance(header_type_code, bool)
                and header_type_code in (5, 6)
            )
            if is_fast_filesystem and first_data_frame is not None and data_bbox is not None:
                last_frame_raw = decode_section.get("last_frame")
                last_frame = (
                    last_frame_raw if isinstance(last_frame_raw, int) and not isinstance(last_frame_raw, bool) else None
                )
                if frame_nr >= first_data_frame and (last_frame is None or frame_nr <= last_frame):
                    effective_bbox = self._apply_frame_top(data_bbox, entry, frame_nr)
                    return FrameGeometry(
                        bbox=effective_bbox,
                        anchor_xs=data_anchor_xs,
                        source="cached filesystem",
                        row_offset=entry_row_offset,
                    )

            if first_data_frame is not None and data_bbox is not None:
                # Use decode.last_frame (actual decode end) if available,
                # otherwise fall back to data_decode.frames (probe count, less accurate).
                decode_last_frame_raw = decode_section.get("last_frame")
                decode_last_frame = (
                    decode_last_frame_raw
                    if isinstance(decode_last_frame_raw, int) and not isinstance(decode_last_frame_raw, bool)
                    else None
                )
                if decode_last_frame is not None:
                    last_data_frame = decode_last_frame
                elif data_frame_count is not None:
                    last_data_frame = first_data_frame + data_frame_count - 1
                else:
                    last_data_frame = None
                if frame_nr >= first_data_frame and (last_data_frame is None or frame_nr <= last_data_frame):
                    effective_bbox = self._apply_frame_top(data_bbox, entry, frame_nr)
                    return FrameGeometry(
                        bbox=effective_bbox, anchor_xs=data_anchor_xs, source="cached data", row_offset=entry_row_offset
                    )

        return None

    def _file_frame_geometry(self, entry: dict, frame_nr: int) -> FrameGeometry | None:
        """Geometry the file-backup restore sampled for ``frame_nr``, straight from the dump."""
        cached_frames = entry.get("_cached_frames")
        payload = cached_frames.get(frame_nr) if isinstance(cached_frames, dict) else None
        frame = payload.get("file_frame") if isinstance(payload, dict) else None
        if not isinstance(frame, VbsFileFrameReport):
            return None
        data_decode = entry.get("data_decode") if isinstance(entry.get("data_decode"), dict) else {}
        anchor_xs = self._coerce_anchor_tuple(data_decode.get("anchor_xs")) or self._coerce_anchor_tuple(
            entry.get("anchor_xs")
        )
        is_fast = frame.rs_block_numbers is not None or (not frame.slot_blocks and not frame.jitter_samples)
        return FrameGeometry(
            bbox=frame.bbox,
            anchor_xs=anchor_xs,
            source="cached filesystem" if is_fast else "cached file data",
            row_offset=frame.row_offset,
        )

    def _is_file_backup_frame(self, frame_nr: int) -> bool:
        for entry in self._load_sequence_cache_entries():
            decode = entry.get("decode") if isinstance(entry.get("decode"), dict) else {}
            if decode.get("decode_kind") != "filesystem":
                continue
            first_data_frame = entry.get("first_data_frame")
            last_frame = decode.get("last_frame")
            in_range = isinstance(first_data_frame, int) and isinstance(last_frame, int)
            if in_range and first_data_frame <= frame_nr <= last_frame:
                return True
        return False

    def _set_source_anchor_xs(self, anchor_xs: tuple[int, int, int, int] | None) -> None:
        setter = getattr(self._source, "set_sync_anchor_xs", None)
        if callable(setter):
            setter(anchor_xs)

    def _source_anchor_xs_for_geometry(self, geometry: FrameGeometry) -> tuple[int, int, int, int] | None:
        return geometry.anchor_xs

    def _overlay_anchor_xs_for_geometry(self, geometry: FrameGeometry) -> tuple[int, ...] | None:
        if geometry.overlay_anchor_xs is not None:
            return geometry.overlay_anchor_xs
        if geometry.source == "cached filesystem" and geometry.anchor_xs is not None:
            return geometry.anchor_xs[:3]
        return geometry.anchor_xs

    def _resolve_frame_geometry(self, frame_nr: int, gray: np.ndarray) -> FrameGeometry:
        cached = self._cached_geometry_for_frame(frame_nr)
        if cached is not None:
            if cached.source == "cached filesystem" and cached.bbox is not None:
                return FrameGeometry(
                    bbox=cached.bbox,
                    anchor_xs=cached.anchor_xs,
                    source="cached filesystem",
                    overlay_anchor_xs=cached.anchor_xs[:3] if cached.anchor_xs is not None else None,
                )
            if cached.source == "cached sync" and cached.bbox is not None and cached.anchor_xs is not None:
                self._latched_sync_geometry = FrameGeometry(
                    bbox=cached.bbox,
                    anchor_xs=cached.anchor_xs,
                    source="latched sync",
                )
            elif cached.anchor_xs is None and self._latched_sync_geometry is not None:
                return FrameGeometry(
                    bbox=cached.bbox,
                    anchor_xs=self._latched_sync_geometry.anchor_xs,
                    source=f"{cached.source} + latched sync",
                )
            return cached

        if self._latched_sync_geometry is not None:
            return self._latched_sync_geometry

        return FrameGeometry(bbox=self._fallback_bbox, anchor_xs=None, source="fallback")

    def _update_frame_geometry(self, gray: np.ndarray | None = None) -> None:
        if gray is None:
            gray = self._load_raw_gray(self._frame_nr())
        self._frame_geometry = self._resolve_frame_geometry(self._frame_nr(), gray)
        self._set_source_anchor_xs(self._source_anchor_xs_for_geometry(self._frame_geometry))

    # ── Refresh ───────────────────────────────────────────────────────────────

    def _refresh_stats(self, gray: np.ndarray | None = None) -> None:
        if gray is None:
            gray = self._load_raw_gray(self._frame_nr())
        bbox = self._frame_geometry.bbox
        if bbox is None:
            self._slot_infos = [SlotInfo("none", None, 0)] * constants.BLOCKS_PER_FRAME
            self._selected_slot_idx = None
            return
        cached_payload = self._cached_frame_payload(self._frame_nr())
        cached_slot_infos = cached_payload.get("slot_infos") if isinstance(cached_payload, dict) else None
        if isinstance(cached_slot_infos, list):
            self._slot_infos = list(cached_slot_infos)
        else:
            self._slot_infos = self._synthetic_slot_infos_for_frame(self._frame_nr())
        self._select_default_slot()

    def _redraw(self, gray: np.ndarray | None = None) -> None:
        from PIL import ImageTk

        if gray is None:
            gray = self._load_raw_gray(self._frame_nr())
        if self._pan_sx is None or self._pan_sy is None:
            rw, rh = rendered_preview_size(gray)
            self._pan_sx = rw / 2.0
            self._pan_sy = rh / 2.0
        img = render_frame(
            RenderFrameOptions(
                gray=gray,
                bbox=self._frame_geometry.bbox,
                slot_infos=self._slot_infos,
                tab_mode=self._tab_mode,
                show_slots=self._show_slots,
                canvas_w=self._canvas_w,
                canvas_h=self._canvas_h,
                zoom=self._zoom,
                pan_sx=self._pan_sx,
                pan_sy=self._pan_sy,
                sample_effort=self._sample_effort,
                anchor_xs=self._frame_geometry.anchor_xs,
                overlay_anchor_xs=self._overlay_anchor_xs_for_geometry(self._frame_geometry),
                hovered_slot=self._hover_slot_idx,
                selected_slot=self._goto_highlight_slot_idx,
                rs_frame_mode=(self._frame_geometry.source == "cached filesystem"),
                rs_section_rows=self._rs_sections(),
                show_lines=self._show_lines,
            )
        )
        self._photo = ImageTk.PhotoImage(img)
        self._canvas.delete("all")
        _img_x = max(0, (self._canvas_w - img.width) // 2)
        _img_y = max(0, (self._canvas_h - img.height) // 2)
        self._canvas.create_image(_img_x, _img_y, anchor="nw", image=self._photo)

    def _set_info_field(self, fields: dict[str, object], key: str, value: str, style: str = "Value.TLabel") -> None:
        var = fields.get(key)
        if var is not None:
            var.set(value)
        label = self._info_value_labels.get(key) if fields is self._slot_vars else None
        if label is not None:
            label.configure(style=style)

    def _set_status_text(self, text: str) -> None:
        if self._var_status is not None:
            self._var_status.set(text)

    def _frame_time_text(self, frame_nr: int) -> str:
        time_s = self._source.video_time_seconds(frame_nr)
        if time_s is None:
            return ""
        whole = int(time_s)
        millis = int((time_s - whole) * 1000)
        return f"{whole // 3600:02d}:{(whole % 3600) // 60:02d}:{whole % 60:02d}.{millis:03d}"

    def _update_info(self) -> None:
        if self._var_frame is None:
            return
        n = self._frame_nr()
        frame_id = self._display_frame_id(n)
        _first_data_frame, track_nr = self._frame_track_context(n)
        track_name = self._format_track_name(track_nr) if track_nr is not None else None
        position = f"{self._frame_idx + 1}/{len(self._frames)}"
        time_text = self._frame_time_text(n)
        self._var_frame.set(f"{frame_id}  {track_name}" if track_name else frame_id)
        if self._var_frame_position is not None:
            self._var_frame_position.set(f"{time_text}   frame {position}" if time_text else f"frame {position}")
        if self._root is not None:
            title = _INSPECTOR_TITLE
            if self._vbss_path is not None:
                title += f" - {self._vbss_path.name}"
            self._root.title(
                f"{title} - frame {frame_id}" + (f"  {time_text}" if time_text else "") + f"  [{position}]"
            )
        fields = self._info_vars
        self._set_info_field(fields, "frame", f"{frame_id}   ({position})")
        self._set_info_field(fields, "time", time_text or "unknown")
        if track_nr is None:
            self._set_info_field(fields, "track", self._file_frame_context_text(n) or "not a floppy data frame")
        else:
            first_sector = track_nr * SECTORS_PER_TRACK
            self._set_info_field(
                fields,
                "track",
                f"{track_name}   ·   sectors {first_sector:04d}–{first_sector + SECTORS_PER_TRACK - 1:04d}",
            )
        slot_count = len(self._slot_infos)
        ok = sum(1 for s in self._slot_infos if s.status == "ok")
        valid = sum(1 for s in self._slot_infos if s.status in ("ok", "bad"))
        if self._frame_geometry.source == "cached filesystem":
            self._set_info_field(fields, "slots", f"RS blocks OK {ok}/{slot_count}")
        elif valid == 0:
            self._set_info_field(fields, "slots", f"no data blocks ({slot_count} slots)")
        else:
            self._set_info_field(fields, "slots", f"OK {ok}/{slot_count}   decoded {valid}/{slot_count}")
        self._set_info_field(fields, "zoom", f"{self._zoom:.2f}×")
        if self._btn_sector_viewer is not None:
            self._btn_sector_viewer.state(["!disabled"] if track_nr is not None else ["disabled"])

    def _update_var_geometry(self) -> None:
        geometry = self._frame_geometry
        anchor_text = (
            ", ".join(str(value) for value in geometry.anchor_xs) if geometry.anchor_xs is not None else "none"
        )
        overlay_anchor_xs = self._overlay_anchor_xs_for_geometry(geometry)
        if overlay_anchor_xs is not None and overlay_anchor_xs != geometry.anchor_xs:
            anchor_text += f"   (overlay {', '.join(str(value) for value in overlay_anchor_xs)})"
        row_offset = geometry.row_offset or 0
        geometry_text = geometry.source + (f", row offset {row_offset}" if row_offset else "")
        self._set_info_field(self._info_vars, "geometry", geometry_text)
        self._set_info_field(self._info_vars, "anchors", anchor_text)

    def _slot_fields(self, slot_index: int) -> dict[str, tuple[str, str]]:
        """Display values (text, label style) of one slot, taken verbatim from the dump-backed slot info."""
        info = self._slot_infos[slot_index]
        status_styles = {
            "ok": ("OK", "Ok.TLabel"),
            "bad": ("BAD", "Bad.TLabel"),
            "none": ("not decoded", "Value.TLabel"),
        }
        status_text, status_style = status_styles.get(info.status, (info.status or "–", "Value.TLabel"))
        if info.sync_value in RS_SYNC_LABELS:
            sync_label = RS_SYNC_LABELS[info.sync_value]
        else:
            sync_label, _ = SYNC_LABELS.get(info.sync_value, SYNC_LABEL_DEFAULT)
        block = info.decoded_block
        block_nr = info.block_nr
        repair = "–" if block is None or not block.repair_actions else ", ".join(block.repair_actions)
        fields = {
            "slot": (f"{slot_index:02d}", "Value.TLabel"),
            "sync": (sync_label, "Value.TLabel"),
            "status": (status_text, status_style),
            "block": ("–" if block_nr is None else f"{block_nr:03d}", "Value.TLabel"),
            "checksum": ("–" if block is None else block.checksum_match_kind(normalized=True), "Value.TLabel"),
            "selection": (self._slot_selection_text(info), "Value.TLabel"),
            "repair": (repair, "Value.TLabel"),
        }
        return fields

    @staticmethod
    def _slot_selection_text(info: SlotInfo) -> str:
        selection = info.selection_info
        if selection is None:
            return "–"
        rank = f"{selection.candidate_rank}/{selection.candidate_count} {selection.mode}"
        if not selection.eligible:
            return f"ignored ({selection.selection_reason or 'n/a'})"
        if selection.selected:
            return f"selected {rank} ({selection.selection_reason or 'selected'})"
        return f"alternative {rank} ({selection.selection_reason or 'not selected'})"

    def _clear_slot_fields(self) -> None:
        for key, _caption in _SLOT_INFO_FIELDS:
            self._set_info_field(self._slot_vars, key, "–")

    def _update_slot_detail(self) -> None:
        import tkinter as tk

        if self._txt_detail is None:
            return
        self._txt_detail.config(state=tk.NORMAL)
        self._txt_detail.delete("1.0", tk.END)

        if self._selected_slot_idx is None or not (0 <= self._selected_slot_idx < len(self._slot_infos)):
            self._clear_slot_fields()
            self._txt_detail.insert(tk.END, "Hover a slot in the preview to inspect it.\n", "meta")
            self._txt_detail.config(state=tk.DISABLED)
            return

        for key, (value, style) in self._slot_fields(self._selected_slot_idx).items():
            self._set_info_field(self._slot_vars, key, value, style)

        # FAST RS data frame
        if self._frame_geometry.source == "cached filesystem":
            _RS_NAMES = ("TOP", "MID", "BOT")
            self._txt_detail.insert(tk.END, "FAST RS frame\n", "hdr")
            for sec_idx, sec_info in enumerate(self._slot_infos[:3]):
                sec_name = _RS_NAMES[sec_idx] if sec_idx < len(_RS_NAMES) else f"SEC{sec_idx}"
                blk = f"{sec_info.block_nr:03d}" if sec_info.block_nr is not None else "unreadable"
                status_tag = sec_info.status if sec_info.status in ("ok", "bad") else "none"
                self._txt_detail.insert(tk.END, f"{sec_name}  block {blk}  {status_tag}\n", status_tag)
            self._txt_detail.config(state=tk.DISABLED)
            return

        self._render_decoded_slot_detail(self._txt_detail, self._slot_infos[self._selected_slot_idx])
        self._txt_detail.config(state=tk.DISABLED)

    def _insert_detail_hex(self, widget, prefix: str, data: bytes | np.ndarray, tag: str, width: int = 16) -> None:
        import tkinter as tk

        raw = bytes(data.tolist()) if isinstance(data, np.ndarray) else bytes(data)
        if not raw:
            widget.insert(tk.END, prefix + "<empty>\n", "meta")
            return
        for offset in range(0, len(raw), width):
            chunk = raw[offset : offset + width]
            widget.insert(tk.END, f"{prefix}{offset:04X}  ", "meta")
            widget.insert(tk.END, " ".join(f"{value:02X}" for value in chunk), tag)
            widget.insert(tk.END, "\n", "meta")

    def _insert_detail_field(self, widget, name: str, value: str, tag: str) -> None:
        import tkinter as tk

        widget.insert(tk.END, f"{name:<16}", "meta")
        widget.insert(tk.END, f"{value}\n", tag)

    def _render_selection_detail(self, widget, info: SlotInfo) -> None:
        import tkinter as tk

        selection = info.selection_info
        if selection is None:
            return

        widget.insert(tk.END, "\nSelection\n", "hdr")
        self._insert_detail_field(widget, "mode", selection.mode, "info")
        if not selection.eligible:
            self._insert_detail_field(widget, "status", "ignored", "bad")
        elif selection.selected:
            self._insert_detail_field(widget, "status", "selected", "ok")
        else:
            self._insert_detail_field(widget, "status", "candidate", "info")
        self._insert_detail_field(widget, "reason", selection.selection_reason or "-", "info")
        rank = (
            "-"
            if selection.candidate_rank is None or selection.candidate_count <= 0
            else f"{selection.candidate_rank}/{selection.candidate_count}"
        )
        self._insert_detail_field(widget, "rank", rank, "info")
        for name, value in (
            ("checksum_ok", str(selection.checksum_ok)),
            ("checksum kind", str(selection.checksum_kind)),
            ("checksum dist.", str(selection.checksum_distance)),
            ("header dist.", str(selection.header_distance)),
            ("avg data dist.", f"{selection.average_data_distance:.2f}"),
            ("plausibility", f"{selection.plausibility_score:.3f}"),
        ):
            self._insert_detail_field(widget, name, value, "info")

    def _render_decoded_slot_detail(self, widget, info: SlotInfo) -> None:
        import tkinter as tk

        block = info.decoded_block
        if block is None:
            widget.insert(tk.END, "No decoded block stored for this slot.\n", "meta")
            return

        raw_sync_value = block.header_sync.value
        normalized_sync_value = block.normalized_header_sync
        raw_checksum_value = block.checksum.value
        normalized_checksum_value = block.normalized_checksum
        raw_checksum_calc = block.computed_checksum
        normalized_checksum_calc = block.normalized_computed_checksum
        raw_checksum_crc8 = block.computed_checksum_crc8
        normalized_checksum_crc8 = block.normalized_computed_checksum_crc8
        raw_block_nr = block.block_number
        normalized_block_nr = block.normalized_block_number
        raw_payload = block.data
        normalized_payload = block.normalized_data

        widget.insert(tk.END, "Decoded fields\n", "hdr")
        self._insert_detail_field(widget, "sync", f"0x{normalized_sync_value:03X}", "sync")
        if normalized_sync_value != raw_sync_value:
            self._insert_detail_field(widget, "  raw", f"0x{raw_sync_value:03X}", "sync")
        self._insert_detail_field(widget, "checksum stored", f"0x{normalized_checksum_value:02X}", "checksum")
        self._insert_detail_field(
            widget,
            "checksum calc.",
            f"sum 0x{normalized_checksum_calc:02X}   crc8 0x{normalized_checksum_crc8:02X}",
            "checksum",
        )
        self._insert_detail_field(widget, "checksum match", block.checksum_match_kind(normalized=True), "checksum")
        if (
            normalized_checksum_value != raw_checksum_value
            or normalized_checksum_calc != raw_checksum_calc
            or normalized_checksum_crc8 != raw_checksum_crc8
        ):
            self._insert_detail_field(
                widget,
                "  raw",
                f"stored 0x{raw_checksum_value:02X}   sum 0x{raw_checksum_calc:02X}   "
                f"crc8 0x{raw_checksum_crc8:02X}   {block.checksum_match_kind(normalized=False)}",
                "checksum",
            )
        self._insert_detail_field(widget, "block nr", f"0x{normalized_block_nr:04X} ({normalized_block_nr})", "blocknr")
        if normalized_block_nr != raw_block_nr:
            self._insert_detail_field(widget, "  raw", f"0x{raw_block_nr:04X} ({raw_block_nr})", "blocknr")
        if block.repair_actions:
            self._insert_detail_field(widget, "repair", ", ".join(block.repair_actions), "info")

        widget.insert(tk.END, "\nPayload\n", "hdr")
        self._insert_detail_hex(widget, "", normalized_payload, "payload")
        if normalized_payload != raw_payload:
            widget.insert(tk.END, "\nRaw payload\n", "hdr")
            self._insert_detail_hex(widget, "", raw_payload, "payload")
        self._render_selection_detail(widget, info)

    def _refresh(self) -> None:
        gray = self._load_raw_gray(self._frame_nr())
        self._update_frame_geometry(gray)
        self._refresh_stats(gray)
        self._redraw(gray)
        self._update_info()
        self._update_var_geometry()
        self._update_slot_detail()

    # ── Zoom / pan ────────────────────────────────────────────────────────────

    def _zoom_at(self, cx: float, cy: float, factor: float) -> None:
        gray = self._load_raw_gray(self._frame_nr())
        W, H = rendered_preview_size(gray)
        fit = self._fit_scale()
        pan_sx = self._pan_sx if self._pan_sx is not None else W / 2.0
        pan_sy = self._pan_sy if self._pan_sy is not None else H / 2.0

        old_eff = fit * self._zoom
        half_cw = self._canvas_w / 2
        half_ch = self._canvas_h / 2
        src_x = (cx - half_cw) / old_eff + pan_sx
        src_y = (cy - half_ch) / old_eff + pan_sy

        new_zoom = max(1.0, min(8.0, self._zoom * factor))
        new_eff = fit * max(1.0, new_zoom)

        self._pan_sx = max(0.0, min(float(W), src_x - (cx - half_cw) / new_eff))
        self._pan_sy = max(0.0, min(float(H), src_y - (cy - half_ch) / new_eff))
        self._zoom = new_zoom
        self._redraw()
        self._update_info()

    # ── Event handlers ────────────────────────────────────────────────────────

    def _on_key(self, event) -> None:
        shift = bool(event.state & 0x0001)
        key = event.keysym
        widget_class = getattr(getattr(event, "widget", None), "winfo_class", lambda: "")()
        if widget_class in _TEXT_INPUT_WIDGET_CLASSES:
            return

        if key in ("Up", "Down") and self._goto_tree_has_focus(event):
            self._move_goto_tree_selection(-1 if key == "Up" else 1, event)
            return

        if key in ("Return", "KP_Enter") and self._goto_tree_has_focus(event):
            self._activate_goto_tree_selection(event)
            return

        if key == "Left":
            self._navigate(-6 if shift else -1)
        elif key == "Right":
            self._navigate(+6 if shift else +1)
        elif key == "Prior":
            self._navigate(-18)
        elif key == "Next":
            self._navigate(+18)
        elif key == "Escape":
            self._close_window()
        elif key in ("m", "M"):
            self._cycle_tab()
        elif key in ("l", "L"):
            self._toggle_lines()
        elif key in ("s", "S") and bool(event.state & 0x0004):
            self._export_png()

    def _goto_tree_has_focus(self, event=None) -> bool:
        if self._goto_tree is None:
            return False
        widget = getattr(event, "widget", None)
        if widget is self._goto_tree:
            return True
        root = getattr(self, "_root", None)
        focus_get = getattr(root, "focus_get", None)
        if callable(focus_get):
            try:
                return focus_get() is self._goto_tree
            except Exception:
                return False
        return False

    def _focus_goto_tree(self, _event=None) -> str | None:
        if self._goto_tree is None:
            return None
        focus_set = getattr(self._goto_tree, "focus_set", None)
        if callable(focus_set):
            focus_set()
        return None

    def _activate_goto_tree_item_without_comparison(self, item_id: str, *, has_frame: bool) -> None:
        """Enter on a tree item that opens no comparison: toggle a group, or show the item's frame."""
        if self._goto_tree.get_children(item_id):
            # Setting "open" programmatically fires no <<TreeviewOpen>>/<<TreeviewClose>>; run the lazy loaders.
            opening = not self._goto_tree.item(item_id, "open")
            self._goto_tree.item(item_id, open=opening)
            if opening:
                self._on_goto_tree_open()
            else:
                self._on_goto_tree_close()
            return
        if has_frame:
            self._on_goto_tree_select()
            self._set_status_text("No slot comparison for this entry; showing its frame.")
            return
        self._set_status_text("Nothing to open for this entry.")

    def _activate_goto_tree_selection(self, _event=None) -> str:
        if self._goto_tree is None:
            return "break"
        selection = self._goto_tree.selection()
        if not selection:
            return "break"
        item_id = selection[0]
        target = self._goto_tree_bad_sectors.get(item_id)
        frame_nr = self._goto_tree_frames.get(item_id)
        has_frame = isinstance(frame_nr, int) and not isinstance(frame_nr, bool)
        if target is None or not has_frame:
            self._activate_goto_tree_item_without_comparison(item_id, has_frame=has_frame)
            return "break"
        slot_index = self._goto_tree_slots.get(item_id)
        first_data_frame, track_nr, block_nrs = target
        targets = self._comparison_error_targets_from_goto()
        target_index = self._comparison_target_index_for(targets, first_data_frame, track_nr, block_nrs, frame_nr)
        self._show_bad_sector_comparison(
            first_data_frame,
            track_nr,
            block_nrs,
            initial_frame_nr=frame_nr,
            initial_slot_idx=slot_index,
            target_index=target_index,
            targets=targets,
        )
        return "break"

    def _on_wheel(self, event) -> None:
        delta = event.delta
        if event.num == 4:
            delta = 120
        elif event.num == 5:
            delta = -120
        if delta == 0:
            return
        self._zoom_at(float(event.x), float(event.y), 1.25 if delta > 0 else (1.0 / 1.25))

    def _on_canvas_press(self, event) -> None:
        if self._root is not None:
            self._root.focus_set()
        self._mouse_down_xy = (event.x, event.y)
        if self._zoom > 1.0:
            sx = self._pan_sx or 0.0
            sy = self._pan_sy or 0.0
            self._drag_start = (event.x, event.y, sx, sy)
        else:
            self._drag_start = None

    def _on_canvas_drag(self, event) -> None:
        if self._drag_start is None or self._zoom <= 1.0:
            return
        sx0, sy0, orig_px, orig_py = self._drag_start
        gray = self._load_raw_gray(self._frame_nr())
        W, H = rendered_preview_size(gray)
        eff = self._fit_scale() * self._zoom
        self._pan_sx = max(0.0, min(float(W), orig_px - (event.x - sx0) / eff))
        self._pan_sy = max(0.0, min(float(H), orig_py - (event.y - sy0) / eff))
        self._redraw()

    def _on_canvas_release(self, event) -> None:
        click_xy = self._mouse_down_xy
        self._mouse_down_xy = None
        self._drag_start = None
        if click_xy is None:
            return
        if abs(event.x - click_xy[0]) > 3 or abs(event.y - click_xy[1]) > 3:
            return
        slot_index = self._slot_index_at_canvas(event.x, event.y)
        if slot_index is None:
            return
        self._open_slot_comparison(slot_index)

    def _on_canvas_configure(self, event) -> None:
        self._canvas_w = max(100, event.width)
        self._canvas_h = max(100, event.height)
        if self._resize_after is not None:
            self._root.after_cancel(self._resize_after)
        self._resize_after = self._root.after(60, self._redraw)

    def _cycle_tab(self) -> None:
        order = ("raw", "mask", "sample")
        self._tab_mode = order[(order.index(self._tab_mode) + 1) % len(order)]
        self._update_tab_buttons()
        self._redraw()

    def _set_tab_mode(self, mode: str) -> None:
        if self._tab_mode == mode:
            return
        self._tab_mode = mode
        self._update_tab_buttons()
        self._redraw()

    def _confirm_close(self) -> bool:
        from tkinter import messagebox

        return bool(
            messagebox.askyesno(
                "Close inspector",
                "Close the VBS Decode Inspector?",
                icon="question",
                default="no",
                parent=self._root,
            )
        )

    def _close_window(self) -> None:
        if self._root is None or not self._confirm_close():
            return
        self._root.destroy()

    def _close_comparison_window(self) -> None:
        win = self._comparison_win
        self._comparison_win = None
        self._comparison_nav_buttons = {}
        if win is None:
            return
        try:
            if win.winfo_exists():
                win.destroy()
        except Exception:
            return

    def _export_png(self) -> None:
        from tkinter import filedialog

        gray = self._load_raw_gray(self._frame_nr())
        img = render_frame(
            RenderFrameOptions(
                gray=gray,
                bbox=self._frame_geometry.bbox,
                slot_infos=self._slot_infos,
                tab_mode=self._tab_mode,
                show_slots=self._show_slots,
                canvas_w=self._canvas_w,
                canvas_h=self._canvas_h,
                zoom=self._zoom,
                pan_sx=self._pan_sx,
                pan_sy=self._pan_sy,
                sample_effort=self._sample_effort,
                anchor_xs=self._frame_geometry.anchor_xs,
                overlay_anchor_xs=self._overlay_anchor_xs_for_geometry(self._frame_geometry),
                hovered_slot=self._hover_slot_idx,
                selected_slot=self._goto_highlight_slot_idx,
                rs_frame_mode=(self._frame_geometry.source == "cached filesystem"),
                rs_section_rows=self._rs_sections(),
                show_lines=self._show_lines,
            )
        )
        default_name = f"frame_{self._frame_nr():06d}.png"
        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG files", "*.png"), ("All files", "*.*")],
            initialfile=default_name,
            title="Export frame as PNG",
        )
        if path:
            img.save(path)

    def _first_data_frame_for_frame(self, frame_nr: int) -> int | None:
        for entry in self._load_sequence_cache_entries():
            first_data_frame = entry.get("first_data_frame")
            if not isinstance(first_data_frame, int) or isinstance(first_data_frame, bool):
                continue
            decode = entry.get("decode") if isinstance(entry.get("decode"), dict) else {}
            last_frame = decode.get("last_frame")
            if isinstance(last_frame, bool) or not isinstance(last_frame, int):
                data_decode = entry.get("data_decode") if isinstance(entry.get("data_decode"), dict) else {}
                frame_count = data_decode.get("frames")
                if isinstance(frame_count, int) and not isinstance(frame_count, bool) and frame_count > 0:
                    last_frame = first_data_frame + frame_count - 1
                else:
                    last_frame = None
            if frame_nr >= first_data_frame and (last_frame is None or frame_nr <= last_frame):
                return first_data_frame
        return None

    def _open_slot_comparison(self, slot_index: int) -> None:
        if not (0 <= slot_index < len(self._slot_infos)):
            return
        info = self._slot_infos[slot_index]
        block_nr = info.block_nr
        if info.status not in ("ok", "bad") or info.decoded_block is None or block_nr is None:
            return
        frame_nr = self._frame_nr()
        first_data_frame = self._first_data_frame_for_frame(frame_nr)
        if first_data_frame is None:
            return
        self._set_status_message("Opening slot comparison...")
        cached_payload = self._cached_frame_payload(frame_nr)
        file_frame = cached_payload.get("file_frame") if isinstance(cached_payload, dict) else None
        if isinstance(file_frame, VbsFileFrameReport):
            self._show_bad_sector_comparison(
                first_data_frame,
                None,
                [block_nr],
                initial_frame_nr=frame_nr,
                initial_slot_idx=slot_index,
                file_chunk_index=file_frame.chunk_index,
            )
            return
        cached_track_nr = cached_payload.get("track_nr") if isinstance(cached_payload, dict) else None
        if isinstance(cached_track_nr, int) and not isinstance(cached_track_nr, bool):
            track_nr = cached_track_nr
        else:
            self._hide_busy_overlay()
            self._set_status_text("Track number is not stored for this frame.")
            return
        self._show_bad_sector_comparison(
            first_data_frame,
            track_nr,
            [block_nr],
            initial_frame_nr=frame_nr,
            initial_slot_idx=slot_index,
        )

    def _comparison_error_targets_from_goto(self) -> list[dict[str, object]]:
        if self._comparison_error_targets_cache is not None:
            return list(self._comparison_error_targets_cache)

        self._set_status_message("Preparing comparison targets...")
        targets: list[dict[str, object]] = []
        for group in self._build_goto_groups():
            expanded = self._cached_expanded_error_items(group.error_items, group.first_data_frame)
            for item in expanded:
                label, frame_nr, track_nr, block_nrs, _slot_index = self._expanded_error_item_parts(item)
                if group.first_data_frame is None or track_nr is None or not block_nrs:
                    continue
                targets.append(
                    {
                        "label": label,
                        "frame_nr": frame_nr,
                        "first_data_frame": group.first_data_frame,
                        "track_nr": track_nr,
                        "block_nrs": list(block_nrs),
                    }
                )
        self._comparison_error_targets_cache = targets
        return list(targets)

    def _comparison_target_index_for(
        self,
        targets: list[dict[str, object]],
        first_data_frame: int,
        track_nr: int | None,
        block_nrs: list[int],
        frame_nr: int | None,
    ) -> int | None:
        wanted = set(block_nrs)
        fallback: int | None = None
        for index, target in enumerate(targets):
            if target.get("first_data_frame") != first_data_frame or target.get("track_nr") != track_nr:
                continue
            target_blocks = target.get("block_nrs")
            if not isinstance(target_blocks, list) or not wanted.intersection(target_blocks):
                continue
            if fallback is None:
                fallback = index
            if frame_nr is not None and target.get("frame_nr") == frame_nr:
                return index
        return fallback

    def _show_comparison_target(self, target_index: int) -> None:
        if not self._comparison_error_targets:
            return
        target_index = max(0, min(len(self._comparison_error_targets) - 1, target_index))
        target = self._comparison_error_targets[target_index]
        frame_nr = target.get("frame_nr")
        if isinstance(frame_nr, int) and frame_nr in self._frames and frame_nr != self._frame_nr():
            self._frame_idx = self._frames.index(frame_nr)
            self._gray_cache = None
            self._sync_trackbar()
            self._refresh()
        self._show_bad_sector_comparison(
            int(target["first_data_frame"]),
            int(target["track_nr"]),
            list(target["block_nrs"]),
            initial_frame_nr=frame_nr if isinstance(frame_nr, int) else None,
            target_index=target_index,
            targets=self._comparison_error_targets,
        )

    def _set_comparison_content(
        self,
        entries,
        selected_index: int,
        targets: list[dict[str, object]],
        target_index: int | None,
    ) -> None:
        self._comparison_entries = entries
        self._comparison_index = selected_index
        self._comparison_overlay_base_index = None
        self._comparison_overlay_current_index = None
        self._comparison_error_targets = targets
        self._comparison_target_index = target_index
        self._comparison_zoom = 1.0
        self._comparison_pan_sx = None
        self._comparison_pan_sy = None
        self._comparison_drag_start = None

    def _comparison_entries_for_blocks(
        self,
        first_data_frame: int,
        track_nr: int | None,
        block_nrs: list[int],
        *,
        file_chunk_index: int | None = None,
    ):
        wanted = set(block_nrs)
        entries = []
        matching_frames = self._comparison_matching_frames(
            first_data_frame,
            track_nr,
            file_chunk_index=file_chunk_index,
        )

        total_frames = len(matching_frames) or 1
        self._set_status_message("Preparing comparison frames...", 0, total_frames)

        for checked_frames, (frame_nr, payload) in enumerate(matching_frames, start=1):
            entries.extend(
                self._comparison_entries_for_frame(
                    first_data_frame,
                    track_nr,
                    frame_nr,
                    payload,
                    wanted,
                )
            )
            self._set_status_message("Preparing comparison frames...", checked_frames, total_frames)
        return entries

    def _comparison_matching_frames(
        self,
        first_data_frame: int,
        track_nr: int | None,
        *,
        file_chunk_index: int | None = None,
    ) -> list[tuple[int, dict[str, object]]]:
        matching_frames: list[tuple[int, dict[str, object]]] = []
        for entry in self._load_sequence_cache_entries():
            if entry.get("first_data_frame") != first_data_frame:
                continue
            cached_frames = entry.get("_cached_frames")
            if not isinstance(cached_frames, dict):
                continue
            for frame_nr, payload in cached_frames.items():
                if not isinstance(payload, dict) or payload.get("track_nr") != track_nr:
                    continue
                if file_chunk_index is not None:
                    file_frame = payload.get("file_frame")
                    if not isinstance(file_frame, VbsFileFrameReport) or file_frame.chunk_index != file_chunk_index:
                        continue
                matching_frames.append((frame_nr, payload))
        matching_frames.sort(key=lambda item: item[0])
        return matching_frames

    def _comparison_slot_geometry(self, payload: dict[str, object], slot_index: int, geometry: FrameGeometry):
        frame = payload.get("file_frame")
        if isinstance(frame, VbsFileFrameReport):
            for sample in frame.jitter_samples:
                if sample.slot_index == slot_index:
                    return replace(
                        geometry,
                        bbox=sample.bbox,
                        row_offset=sample.row_offset,
                        anchor_xs=sample.anchor_xs,
                        overlay_anchor_xs=None,
                    )
        return geometry

    def _comparison_jitter_raw_blocks(self, frame_nr: int, geometry: FrameGeometry) -> tuple[np.ndarray, ...]:
        try:
            loaded = self._source.build_loaded_frame(
                frame_nr,
                self._source.load_gray(frame_nr),
                geometry.bbox,
                anchor_xs=geometry.anchor_xs,
                already_binary=bool(getattr(self._source, "supports_time_range", False)),
            )
            return extract_raw_blocks(loaded, constants.BLOCKS_PER_FRAME, geometry.row_offset or 0)
        except Exception:
            return ()

    def _comparison_entries_for_frame(
        self,
        first_data_frame: int,
        track_nr: int | None,
        frame_nr: int,
        payload: dict[str, object],
        wanted: set[int],
    ) -> list[dict[str, object]]:
        geometry = self._cached_geometry_for_frame(frame_nr) or self._frame_geometry
        bbox = geometry.bbox
        slot_infos = payload.get("slot_infos")
        if bbox is None or not isinstance(slot_infos, list):
            return []

        try:
            gray = raw_display_gray(self._source, frame_nr)
        except Exception:
            return []

        raw_blocks: tuple[np.ndarray, ...] = ()
        try:
            loaded = self._source.load_frame(frame_nr, bbox)
            raw_blocks = extract_raw_blocks(loaded, constants.BLOCKS_PER_FRAME, geometry.row_offset or 0)
        except Exception:
            raw_blocks = ()

        repeat_number = payload.get("repeat_number")
        repeat_label = (
            f"Powtórzenie {repeat_number}/3"
            if type(repeat_number) is int and 1 <= repeat_number <= 3
            else "Powtórzenie nieznane"
        )
        file_frame = payload.get("file_frame")
        if isinstance(file_frame, VbsFileFrameReport):
            repeat_label = f"Chunk {file_frame.chunk_index + 1}"
        slot_error_categories = self._slot_error_categories(payload)
        entries: list[dict[str, object]] = []

        for slot_idx, info in enumerate(slot_infos[: constants.BLOCKS_PER_FRAME]):
            block_nr = info.block_nr
            if block_nr not in wanted:
                continue
            slot_geometry = self._comparison_slot_geometry(payload, slot_idx, geometry)
            slot_raw_blocks = (
                self._comparison_jitter_raw_blocks(frame_nr, slot_geometry)
                if slot_geometry is not geometry
                else raw_blocks
            )
            left, top, right, bottom = slot_geometry.bbox
            scale_y = (bottom - top) / constants.FRAME_HEIGHT
            phase = (slot_geometry.row_offset or 0) if isinstance(file_frame, VbsFileFrameReport) else 0
            sy = int(round(top + (slot_idx * BLOCK_HEIGHT + phase) * scale_y))
            ey = int(round(top + ((slot_idx + 1) * BLOCK_HEIGHT + phase) * scale_y))
            sy = max(0, min(gray.shape[0] - 1, sy))
            ey = max(sy + 1, min(gray.shape[0], ey))
            crop_left = max(0, left)
            crop_right = min(gray.shape[1], right)
            if crop_left >= crop_right:
                continue
            crop_img = Image.fromarray(gray[sy:ey, crop_left:crop_right], mode="L")

            decoded_block = info.decoded_block
            sync_label, _ = SYNC_LABELS.get(info.sync_value, SYNC_LABEL_DEFAULT)
            if info.status == "ok":
                tag = "ok"
                status = "OK"
            elif info.status == "bad":
                tag = "bad"
                status = f"BAD ck_d={decoded_block.checksum.distance}" if decoded_block is not None else "BAD"
            else:
                tag = "none"
                categories = slot_error_categories.get(slot_idx)
                status = categories[0] if categories else sync_label

            entries.append(
                {
                    "frame_nr": frame_nr,
                    "slot_idx": slot_idx,
                    "block_nr": block_nr,
                    "label": (
                        f"{repeat_label}{' [jitter]' if slot_geometry is not geometry else ''}  "
                        f"F{self._display_frame_id(frame_nr)}  "
                        f"slot {slot_idx:02d}  b{block_nr:03d}  {status}  {sync_label}"
                    ),
                    "tag": tag,
                    "image": crop_img,
                    "raw_block": slot_raw_blocks[slot_idx] if slot_idx < len(slot_raw_blocks) else None,
                    "gray": gray,
                    "geometry": slot_geometry,
                    "slot_infos": list(slot_infos),
                }
            )

        return entries

    def _comparison_slot_bits_text(self, raw_block) -> str:
        if not isinstance(raw_block, np.ndarray) or raw_block.ndim != 2 or raw_block.shape[1] != BYTES_PER_LINE:
            return "<raw carrier samples unavailable>"
        groups = ((0, 10), (10, 22), (22, 32), (32, 44))
        lines: list[str] = []
        for row in raw_block:
            parts = []
            for start, stop in groups:
                parts.append("".join("1" if int(value) >= 128 else "0" for value in row[start:stop]))
            lines.append(" ".join(parts))
        return "\n".join(lines)

    def _overlay_comparison_image(self, base_img: Image.Image, current_img: Image.Image) -> Image.Image:
        width = max(base_img.width, current_img.width)
        height = max(base_img.height, current_img.height)
        base = Image.new("L", (width, height), 0)
        current = Image.new("L", (width, height), 0)
        base.paste(base_img.convert("L"), (0, 0))
        current.paste(current_img.convert("L"), (0, 0))
        zero = Image.new("L", (width, height), 0)
        return Image.merge("RGB", (current, base, zero))

    def _comparison_overlay_option_labels(self) -> list[str]:
        return [f"{index:02d}: {entry.get('label', 'slot')}" for index, entry in enumerate(self._comparison_entries)]

    def _comparison_overlay_option_index(self, value: str) -> int | None:
        match = re.match(r"\s*(\d+)", value)
        if match is None:
            return None
        index = int(match.group(1))
        return index if 0 <= index < len(self._comparison_entries) else None

    def _comparison_overlay_indices(self) -> tuple[int, int]:
        entries = self._comparison_entries
        if not entries:
            return 0, 0
        default_base = next((index for index, entry in enumerate(entries) if entry.get("tag") == "ok"), 0)
        default_current = max(0, min(len(entries) - 1, self._comparison_index))
        if self._comparison_overlay_base_index is None or not (0 <= self._comparison_overlay_base_index < len(entries)):
            self._comparison_overlay_base_index = default_base
        if self._comparison_overlay_current_index is None or not (
            0 <= self._comparison_overlay_current_index < len(entries)
        ):
            self._comparison_overlay_current_index = default_current
        return self._comparison_overlay_base_index, self._comparison_overlay_current_index

    def _comparison_overlay_preview_height(self) -> int:
        reserved_height = 140
        return max(96, self._comparison_canvas_h - reserved_height)

    def _comparison_stacked_preview_height(self, entry: dict[str, object]) -> int:
        if self._comparison_zoom <= 1.0001:
            return 96
        source = self._comparison_source_image(entry)
        image_width, image_height = source.size
        if image_width <= 0 or image_height <= 0:
            return 96
        fit = self._comparison_canvas_w / image_width
        return max(96, int(image_height * fit * self._comparison_zoom))

    def _comparison_copy_button(self, parent, text: str, command):
        from tkinter import ttk

        return ttk.Button(parent, text=text, command=command)

    def _comparison_header_row(self, parent, entry: dict[str, object], row_bg: str, text_color: str):
        import tkinter as tk

        header = tk.Frame(parent, bg=row_bg)
        header.pack(fill=tk.X, pady=(2, 2))
        link = tk.Label(
            header,
            text=entry["label"],
            anchor=tk.W,
            bg=row_bg,
            fg=text_color,
            cursor="hand2",
            font=self._theme.mono_bold if self._theme is not None else None,
        )
        link.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 0))
        link.bind("<Button-1>", lambda _event, e=entry: self._schedule_goto_comparison_entry(e))
        Tooltip(link, "Show in the main window", "Go to this frame and highlight the slot.")
        copy_decoded = self._comparison_copy_button(
            header,
            "Copy decoded",
            lambda e=entry: self._copy_comparison_text(self._comparison_decoded_text(e)),
        )
        copy_decoded.pack(side=tk.RIGHT, padx=(4, 0))
        Tooltip(copy_decoded, "Copy decoded", "Copy the decoded block payload (hex) to the clipboard.")
        copy_binary = self._comparison_copy_button(
            header,
            "Copy binary",
            lambda e=entry: self._copy_comparison_text(self._comparison_slot_bits_text(e.get("raw_block"))),
        )
        copy_binary.pack(side=tk.RIGHT, padx=(4, 0))
        Tooltip(copy_binary, "Copy binary", "Copy the sampled slot bits (carrier groups) to the clipboard.")
        return header

    def _schedule_goto_comparison_entry(self, entry: dict[str, object]) -> None:
        # Defer: showing the entry re-renders the rows, which destroys the clicked label.
        target = self._comparison_win if self._comparison_win is not None else self._root
        if target is None:
            self._goto_comparison_entry(entry)
        else:
            target.after_idle(lambda: self._goto_comparison_entry(entry))

    def _goto_comparison_entry(self, entry: dict[str, object]) -> None:
        frame_nr = entry.get("frame_nr")
        slot_idx = entry.get("slot_idx")
        if not isinstance(frame_nr, int) or not isinstance(slot_idx, int):
            return
        self._goto_raw_frame(frame_nr, slot_idx)
        index = next(
            (
                position
                for position, candidate in enumerate(self._comparison_entries)
                if candidate.get("frame_nr") == frame_nr and candidate.get("slot_idx") == slot_idx
            ),
            None,
        )
        if index is not None and index != self._comparison_index and self._comparison_view_mode == "stacked":
            self._set_comparison_index(index)

    def _comparison_tag_colors(self) -> dict[str, str]:
        return {"ok": OK_COLOR, "bad": BAD_COLOR, "none": MUTED_COLOR}

    def _comparison_background(self) -> str:
        return self._theme.background if self._theme is not None else "#f0f0f0"

    def _render_comparison_views(self) -> None:
        import tkinter as tk
        from tkinter import ttk

        from PIL import ImageTk

        if self._comparison_stack_frame is None or self._comparison_overlay_frame is None:
            return
        self._comparison_stack_image_labels = []
        self._comparison_overlay_image_label = None
        for frame in (self._comparison_stack_frame, self._comparison_overlay_frame):
            for child in frame.winfo_children():
                child.destroy()

        entries = self._comparison_entries
        if not entries:
            return
        if self._comparison_view_mode == "overlay":
            _base_index, current_index = self._comparison_overlay_indices()
            self._comparison_index = current_index
        self._update_comparison_status()

        tag_colors = self._comparison_tag_colors()
        photo_refs = []

        if self._comparison_view_mode == "stacked":
            self._render_stacked_comparison_view(tk, ImageTk, tag_colors, photo_refs)
        else:
            self._render_overlay_comparison_view(tk, ttk, ImageTk, tag_colors, photo_refs)
        self._comparison_photo_refs = photo_refs
        self._update_comparison_scrollregion()

    def _render_stacked_comparison_view(self, tk, ImageTk, tag_colors: dict[str, str], photo_refs: list) -> None:
        visible_frame = self._comparison_stack_frame
        hidden_frame = self._comparison_overlay_frame
        visible_frame.pack(fill=tk.BOTH, expand=True)
        hidden_frame.pack_forget()
        background = self._comparison_background()
        for index, entry in enumerate(self._comparison_entries):
            row_h = self._comparison_stacked_preview_height(entry)
            row_bg = _COMPARISON_CURRENT_ROW_BG if index == self._comparison_index else background
            row_frame = tk.Frame(visible_frame, bg=row_bg, padx=4, pady=2)
            row_frame.pack(fill=tk.X, pady=(4, 0))
            self._comparison_header_row(row_frame, entry, row_bg, tag_colors.get(entry["tag"], TEXT_FOREGROUND))
            preview = self._comparison_entry_preview(entry, self._comparison_canvas_w, row_h)
            photo = ImageTk.PhotoImage(preview)
            photo_refs.append(photo)
            image_label = tk.Label(row_frame, image=photo, bg=row_bg, borderwidth=0)
            image_label.pack(fill=tk.X)
            self._comparison_stack_image_labels.append(image_label)
            self._bind_comparison_image_events(image_label, row_h)

    def _render_overlay_comparison_view(self, tk, ttk, ImageTk, tag_colors: dict[str, str], photo_refs: list) -> None:
        visible_frame = self._comparison_overlay_frame
        hidden_frame = self._comparison_stack_frame
        visible_frame.pack(fill=tk.BOTH, expand=True)
        hidden_frame.pack_forget()
        overlay_options = self._comparison_overlay_option_labels()
        base_index, current_index = self._comparison_overlay_indices()
        baseline = self._comparison_entries[base_index]
        current = self._comparison_entries[current_index]
        overlay_h = self._comparison_overlay_preview_height()
        base_preview = self._comparison_entry_preview(baseline, self._comparison_canvas_w, overlay_h)
        current_preview = self._comparison_entry_preview(current, self._comparison_canvas_w, overlay_h)
        overlay = self._overlay_comparison_image(base_preview, current_preview)
        overlay_photo = ImageTk.PhotoImage(overlay)
        photo_refs.append(overlay_photo)
        self._build_overlay_selector_row(
            tk,
            ttk,
            visible_frame,
            overlay_options,
            base_index=base_index,
            current_index=current_index,
        )
        ttk.Label(
            visible_frame,
            text="Green: base pixels   Red: compared pixels   Yellow: both",
            style="Hint.TLabel",
        ).pack(fill=tk.X, padx=4, pady=(6, 0))
        image_label = tk.Label(visible_frame, image=overlay_photo, bg=self._comparison_background(), borderwidth=0)
        image_label.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)
        self._comparison_overlay_image_label = image_label
        self._bind_comparison_image_events(image_label, overlay_h)
        self._build_overlay_header_row(tk, visible_frame, baseline, current, tag_colors)

    def _build_overlay_selector_row(
        self,
        tk,
        ttk,
        visible_frame,
        overlay_options: list[str],
        *,
        base_index: int,
        current_index: int,
    ) -> None:
        selector_row = ttk.Frame(visible_frame)
        selector_row.pack(fill=tk.X, padx=4, pady=(4, 0))
        ttk.Label(selector_row, text="Base", style="Hint.TLabel").pack(side=tk.LEFT, padx=(0, 6))
        base_combo = ttk.Combobox(selector_row, values=overlay_options, state="readonly", width=58)
        base_combo.set(overlay_options[base_index])
        base_combo.pack(side=tk.LEFT, padx=(0, 16))
        base_combo.bind(
            "<<ComboboxSelected>>",
            lambda _event, combo=base_combo: self._select_overlay_base(combo),
        )
        ttk.Label(selector_row, text="Compare with", style="Hint.TLabel").pack(side=tk.LEFT, padx=(0, 6))
        current_combo = ttk.Combobox(selector_row, values=overlay_options, state="readonly", width=58)
        current_combo.set(overlay_options[current_index])
        current_combo.pack(side=tk.LEFT, fill=tk.X, expand=True)
        current_combo.bind(
            "<<ComboboxSelected>>",
            lambda _event, combo=current_combo: self._select_overlay_current(combo),
        )

    def _build_overlay_header_row(
        self,
        tk,
        visible_frame,
        baseline: dict[str, object],
        current: dict[str, object],
        tag_colors: dict[str, str],
    ) -> None:
        background = self._comparison_background()
        text_row = tk.Frame(visible_frame, bg=background)
        text_row.pack(fill=tk.X, padx=4, pady=(0, 4))
        for label, entry in (("base", baseline), ("compare", current)):
            box_frame = tk.Frame(text_row, bg=background)
            box_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 4))
            labelled_entry = dict(entry)
            labelled_entry["label"] = f"{label}: {entry['label']}"
            self._comparison_header_row(
                box_frame,
                labelled_entry,
                background,
                tag_colors.get(entry["tag"], TEXT_FOREGROUND),
            )

    def _update_comparison_status(self) -> None:
        self._update_comparison_nav_buttons()
        if self._comparison_status_var is None or not self._comparison_entries:
            return
        current = self._comparison_entries[self._comparison_index]
        zoom = f"zoom {self._comparison_zoom:.1f}×"
        target_count = len(self._comparison_error_targets)
        if self._comparison_error_targets and self._comparison_target_index is not None:
            target_label = self._comparison_error_targets[self._comparison_target_index].get("label", "")
            self._comparison_status_var.set(
                f"Error {self._comparison_target_index + 1} of {target_count}: {target_label}"
                f"   ·   {current['label']}   ·   {zoom}"
            )
        elif target_count:
            self._comparison_status_var.set(
                f"Not an error target ({target_count} in Go to)   ·   {current['label']}   ·   {zoom}"
            )
        else:
            self._comparison_status_var.set(f"No errors in Go to   ·   {current['label']}   ·   {zoom}")

    def _update_comparison_nav_buttons(self) -> None:
        for delta, button in self._comparison_nav_buttons.items():
            with suppress(Exception):
                enabled = self._comparison_step_target_index(delta) is not None
                button.state(["!disabled"] if enabled else ["disabled"])

    def _update_comparison_tab_buttons(self) -> None:
        if self._comparison_view_var is not None and self._comparison_view_var.get() != self._comparison_view_mode:
            self._comparison_view_var.set(self._comparison_view_mode)
        if self._comparison_image_var is not None and self._comparison_image_var.get() != self._comparison_tab_mode:
            self._comparison_image_var.set(self._comparison_tab_mode)

    def _build_comparison_controls(self, win, tk) -> None:
        from tkinter import ttk

        controls = ttk.Frame(win, padding=(10, 8, 10, 4))
        controls.pack(fill=tk.X)
        previous = ttk.Button(controls, text="◀ Previous", command=lambda: self._comparison_step(-1))
        previous.pack(side=tk.LEFT, padx=(0, 4))
        Tooltip(previous, "Previous error (Left)", "Show the previous error target from the Go to tree.")
        following = ttk.Button(controls, text="Next ▶", command=lambda: self._comparison_step(1))
        following.pack(side=tk.LEFT)
        Tooltip(following, "Next error (Right)", "Show the next error target from the Go to tree.")
        self._comparison_nav_buttons = {-1: previous, 1: following}
        self._comparison_status_var = tk.StringVar(value="")
        ttk.Label(controls, textvariable=self._comparison_status_var, font=self._theme.bold).pack(
            side=tk.LEFT,
            fill=tk.X,
            expand=True,
            padx=12,
        )

    def _build_comparison_tabs(self, win, tk) -> None:
        from tkinter import ttk

        view_row = ttk.Frame(win, padding=(10, 0, 10, 6))
        view_row.pack(fill=tk.X)
        ttk.Label(view_row, text="Layout", style="Hint.TLabel").pack(side=tk.LEFT, padx=(0, 6))
        self._comparison_view_var = tk.StringVar(value=self._comparison_view_mode)
        for mode, text, tip in (
            ("stacked", "Stacked", "One row per repeat of the block, current slot highlighted."),
            ("overlay", "Overlay", "Two selected repeats blended: green = base, red = compared."),
        ):
            button = ttk.Radiobutton(
                view_row,
                text=text,
                value=mode,
                variable=self._comparison_view_var,
                style="Toolbutton",
                command=lambda selected=mode: self._set_comparison_view_mode(selected),
            )
            button.pack(side=tk.LEFT)
            Tooltip(button, text, tip)
        ttk.Separator(view_row, orient="vertical").pack(side=tk.LEFT, fill=tk.Y, padx=12)
        ttk.Label(view_row, text="Image", style="Hint.TLabel").pack(side=tk.LEFT, padx=(0, 6))
        self._comparison_image_var = tk.StringVar(value=self._comparison_tab_mode)
        for mode, text in (("raw", "Raw"), ("mask", "Mask")):
            ttk.Radiobutton(
                view_row,
                text=text,
                value=mode,
                variable=self._comparison_image_var,
                style="Toolbutton",
                command=lambda selected=mode: self._set_comparison_tab_mode(selected),
            ).pack(side=tk.LEFT)
        ttk.Label(view_row, text="Wheel: zoom   Drag: pan   Left/Right: errors   Esc: close", style="Hint.TLabel").pack(
            side=tk.RIGHT
        )

    def _build_comparison_content_area(self, win, tk) -> None:
        from tkinter import ttk

        background = self._comparison_background()
        content = ttk.Frame(win, padding=(10, 0, 10, 10))
        content.pack(fill=tk.BOTH, expand=True)
        content_scroll = ttk.Scrollbar(content, orient=tk.VERTICAL)
        content_canvas = tk.Canvas(
            content,
            bg=background,
            highlightthickness=0,
            yscrollcommand=content_scroll.set,
        )
        content_scroll.configure(command=content_canvas.yview)
        content_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        content_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        content_inner = tk.Frame(content_canvas, bg=background)
        content_window = content_canvas.create_window((0, 0), window=content_inner, anchor="nw")
        self._comparison_content_canvas = content_canvas
        self._comparison_stack_frame = tk.Frame(content_inner, bg=background)
        self._comparison_overlay_frame = tk.Frame(content_inner, bg=background)
        self._comparison_stack_frame.pack(fill=tk.BOTH, expand=True)
        self._update_comparison_tab_buttons()
        self._bind_comparison_content_events(
            content,
            content_canvas,
            content_inner,
            content_scroll,
            content_window,
        )

    def _comparison_window_title(self, track_nr: int | None, sector_nrs: list[int]) -> str:
        blocks = ", ".join(f"{block:03d}" for block in sector_nrs)
        return f"Slot comparison - {self._format_track_name(track_nr)} - block {blocks}"

    def _update_comparison_scrollregion(self, preserve_yview: tuple[float, float] | None = None) -> None:
        if self._comparison_content_canvas is not None:
            self._comparison_content_canvas.after_idle(lambda: self._update_comparison_scrollregion_now(preserve_yview))

    def _update_comparison_scrollregion_now(self, preserve_yview: tuple[float, float] | None = None) -> None:
        if self._comparison_content_canvas is None:
            return
        self._comparison_content_canvas.configure(scrollregion=self._comparison_content_canvas.bbox("all"))
        if not self._comparison_content_overflows():
            self._comparison_content_canvas.yview_moveto(0.0)
        elif preserve_yview is not None:
            self._comparison_content_canvas.yview_moveto(preserve_yview[0])

    def _comparison_content_overflows(self) -> bool:
        if self._comparison_content_canvas is None:
            return False
        bbox = self._comparison_content_canvas.bbox("all")
        if bbox is None:
            return False
        try:
            viewport_height = int(self._comparison_content_canvas.winfo_height())
        except Exception:
            return False
        if viewport_height <= 1:
            return False
        return (bbox[3] - bbox[1]) > viewport_height

    def _scroll_comparison_content(self, delta: int) -> None:
        if self._comparison_content_canvas is None or delta == 0 or not self._comparison_content_overflows():
            return
        units = delta // 120
        if units == 0:
            return
        self._comparison_content_canvas.yview_scroll(-1 * units, "units")

    def _render_comparison_preview_only(self) -> None:
        from PIL import ImageTk

        if not self._comparison_entries:
            self._render_comparison_views()
            return

        preserve_yview = None
        if self._comparison_content_canvas is not None:
            preserve_yview = self._comparison_content_canvas.yview()

        if self._comparison_view_mode == "overlay":
            if self._comparison_overlay_image_label is None:
                self._render_comparison_views()
                return
            try:
                if not self._comparison_overlay_image_label.winfo_exists():
                    self._render_comparison_views()
                    return
            except Exception:
                self._render_comparison_views()
                return

            base_index, current_index = self._comparison_overlay_indices()
            self._comparison_index = current_index
            baseline = self._comparison_entries[base_index]
            current = self._comparison_entries[current_index]
            overlay_h = self._comparison_overlay_preview_height()
            base_preview = self._comparison_entry_preview(baseline, self._comparison_canvas_w, overlay_h)
            current_preview = self._comparison_entry_preview(current, self._comparison_canvas_w, overlay_h)
            overlay = self._overlay_comparison_image(base_preview, current_preview)
            overlay_photo = ImageTk.PhotoImage(overlay)
            self._comparison_overlay_image_label.configure(image=overlay_photo)
            self._comparison_photo_refs = [overlay_photo]
        else:
            if len(self._comparison_stack_image_labels) != len(self._comparison_entries):
                self._render_comparison_views()
                return
            photo_refs = []
            for image_label, entry in zip(self._comparison_stack_image_labels, self._comparison_entries, strict=True):
                try:
                    if not image_label.winfo_exists():
                        self._render_comparison_views()
                        return
                except Exception:
                    self._render_comparison_views()
                    return
                row_h = self._comparison_stacked_preview_height(entry)
                preview = self._comparison_entry_preview(entry, self._comparison_canvas_w, row_h)
                photo = ImageTk.PhotoImage(preview)
                image_label.configure(image=photo)
                photo_refs.append(photo)
            self._comparison_photo_refs = photo_refs

        self._update_comparison_status()
        self._update_comparison_scrollregion(preserve_yview=preserve_yview)

    def _refresh_comparison_after_pan_or_zoom(self) -> None:
        self._render_comparison_preview_only()

    def _comparison_event_canvas_height(self, event, fallback: int) -> int:
        widget = getattr(event, "widget", None)
        if widget is not None:
            try:
                height = int(widget.winfo_height())
                if height > 1:
                    return height
            except Exception:
                pass
        return max(1, fallback)

    def _set_comparison_index(self, index: int) -> None:
        if not self._comparison_entries:
            return
        self._comparison_index = max(0, min(len(self._comparison_entries) - 1, index))
        self._render_comparison_views()

    def _comparison_step(self, delta: int) -> None:
        target_index = self._comparison_step_target_index(delta)
        if target_index is not None:
            self._show_comparison_target(target_index)

    def _comparison_step_target_index(self, delta: int) -> int | None:
        """Error target reached by one Previous/Next step, or ``None`` at either end of the list."""
        targets = self._comparison_error_targets
        if not targets:
            return None
        if self._comparison_target_index is not None:
            index = self._comparison_target_index + delta
            return index if 0 <= index < len(targets) else None
        # The slot on screen is not an error target: step to the nearest target in frame order.
        frame_nr = self._comparison_current_frame_nr()
        if frame_nr is None:
            return 0 if delta > 0 else None
        candidates = [
            (target_frame, index)
            for index, target in enumerate(targets)
            if isinstance(target_frame := target.get("frame_nr"), int)
            and (target_frame >= frame_nr if delta > 0 else target_frame < frame_nr)
        ]
        if not candidates:
            return None
        if delta > 0:
            return min(candidates)[1]
        return max(candidates, key=lambda item: (item[0], -item[1]))[1]

    def _comparison_current_frame_nr(self) -> int | None:
        if not 0 <= self._comparison_index < len(self._comparison_entries):
            return None
        frame_nr = self._comparison_entries[self._comparison_index].get("frame_nr")
        return frame_nr if isinstance(frame_nr, int) else None

    def _set_comparison_view_mode(self, mode: str) -> None:
        if self._comparison_view_mode == mode:
            return
        self._comparison_view_mode = mode
        self._update_comparison_tab_buttons()
        self._render_comparison_views()

    def _set_comparison_tab_mode(self, mode: str) -> None:
        if mode not in ("raw", "mask"):
            mode = "raw"
        if self._comparison_tab_mode == mode:
            return
        self._comparison_tab_mode = mode
        self._comparison_pan_sx = None
        self._comparison_pan_sy = None
        self._update_comparison_tab_buttons()
        self._render_comparison_views()

    def _comparison_source_image(self, entry: dict[str, object]) -> Image.Image:
        image = entry.get("image")
        source = (
            image.convert("L") if isinstance(image, Image.Image) else Image.new("L", (BYTES_PER_LINE, BLOCK_HEIGHT), 0)
        )
        if self._comparison_tab_mode == "mask":
            masked = np.where(_gray_to_mask(np.array(source)), np.uint8(255), np.uint8(0))
            return Image.fromarray(masked, mode="L")
        return source

    def _comparison_decoded_text(self, entry: dict[str, object]) -> str:
        block = None
        slot_infos = entry.get("slot_infos", [])
        slot_index = entry.get("slot_idx")
        if isinstance(slot_infos, list) and isinstance(slot_index, int) and 0 <= slot_index < len(slot_infos):
            info = slot_infos[slot_index]
            if isinstance(info, SlotInfo):
                block = info.decoded_block
        if block is None:
            return "<decoded payload unavailable>"
        payload = block.normalized_data
        return "\n".join(
            " ".join(f"{value:02X}" for value in payload[offset : offset + 16]) for offset in range(0, len(payload), 16)
        )

    def _copy_comparison_text(self, text: str) -> None:
        target = self._comparison_win if self._comparison_win is not None else self._root
        if target is None:
            return
        target.clipboard_clear()
        target.clipboard_append(text)

    def _comparison_entry_preview(self, entry: dict[str, object], canvas_w: int, canvas_h: int) -> Image.Image:
        source = self._comparison_source_image(entry)
        image_width, image_height = source.size
        if self._comparison_pan_sx is None or self._comparison_pan_sy is None:
            self._comparison_pan_sx = image_width / 2.0
            self._comparison_pan_sy = image_height / 2.0
        if image_width <= 0 or image_height <= 0:
            return source

        fit = min(canvas_w / image_width, canvas_h / image_height)
        effective = fit * max(1.0, self._comparison_zoom)
        if self._comparison_zoom <= 1.0001:
            new_width = max(1, int(image_width * effective))
            new_height = max(1, int(image_height * effective))
            return source.resize((new_width, new_height), Image.Resampling.NEAREST)

        full_width = max(1, int(image_width * effective))
        full_height = max(1, int(image_height * effective))
        scaled = source.resize((full_width, full_height), Image.Resampling.NEAREST)
        center_x = int(
            (self._comparison_pan_sx if self._comparison_pan_sx is not None else image_width / 2.0) * effective
        )
        center_y = int(
            (self._comparison_pan_sy if self._comparison_pan_sy is not None else image_height / 2.0) * effective
        )
        x0 = max(0, center_x - canvas_w // 2)
        y0 = max(0, center_y - canvas_h // 2)
        x1 = min(full_width, x0 + canvas_w)
        y1 = min(full_height, y0 + canvas_h)
        if x1 - x0 < canvas_w and x0 > 0:
            x0 = max(0, x1 - canvas_w)
        if y1 - y0 < canvas_h and y0 > 0:
            y0 = max(0, y1 - canvas_h)
        return scaled.crop((x0, y0, x1, y1))

    def _comparison_zoom_at(self, event, factor: float, canvas_w: int, canvas_h: int) -> None:
        if not self._comparison_entries:
            return
        entry = self._comparison_entries[self._comparison_index]
        image_width, image_height = self._comparison_source_image(entry).size
        fit = min(canvas_w / image_width, canvas_h / image_height)
        pan_sx = self._comparison_pan_sx if self._comparison_pan_sx is not None else image_width / 2.0
        pan_sy = self._comparison_pan_sy if self._comparison_pan_sy is not None else image_height / 2.0
        old_eff = fit * self._comparison_zoom
        half_w = canvas_w / 2
        half_h = canvas_h / 2
        src_x = (event.x - half_w) / old_eff + pan_sx
        src_y = (event.y - half_h) / old_eff + pan_sy
        new_zoom = max(1.0, min(8.0, self._comparison_zoom * factor))
        new_eff = fit * new_zoom
        self._comparison_pan_sx = max(0.0, min(float(image_width), src_x - (event.x - half_w) / new_eff))
        self._comparison_pan_sy = max(0.0, min(float(image_height), src_y - (event.y - half_h) / new_eff))
        self._comparison_zoom = new_zoom
        self._refresh_comparison_after_pan_or_zoom()

    def _on_comparison_wheel(self, event, canvas_w: int, canvas_h: int) -> None:
        delta = event.delta
        if getattr(event, "num", None) == 4:
            delta = 120
        elif getattr(event, "num", None) == 5:
            delta = -120
        if delta == 0:
            return
        self._comparison_zoom_at(
            event,
            1.25 if delta > 0 else (1.0 / 1.25),
            canvas_w,
            self._comparison_event_canvas_height(event, canvas_h),
        )

    def _on_comparison_press(self, event) -> None:
        pan_sx = self._comparison_pan_sx if self._comparison_pan_sx is not None else 0.0
        pan_sy = self._comparison_pan_sy if self._comparison_pan_sy is not None else 0.0
        self._comparison_drag_start = (event.x, event.y, pan_sx, pan_sy)

    def _on_comparison_drag(self, event, canvas_w: int, canvas_h: int) -> None:
        if self._comparison_drag_start is None or self._comparison_zoom <= 1.0 or not self._comparison_entries:
            return
        start_x, start_y, pan_sx, pan_sy = self._comparison_drag_start
        entry = self._comparison_entries[self._comparison_index]
        image_width, image_height = self._comparison_source_image(entry).size
        canvas_h = self._comparison_event_canvas_height(event, canvas_h)
        fit = min(canvas_w / image_width, canvas_h / image_height)
        eff = fit * self._comparison_zoom
        self._comparison_pan_sx = max(0.0, min(float(image_width), pan_sx - (event.x - start_x) / eff))
        self._comparison_pan_sy = max(0.0, min(float(image_height), pan_sy - (event.y - start_y) / eff))
        self._refresh_comparison_after_pan_or_zoom()

    def _on_comparison_release(self, _event) -> None:
        self._comparison_drag_start = None

    def _select_overlay_base(self, combo) -> None:
        selected = self._comparison_overlay_option_index(combo.get())
        if selected is None:
            return
        self._comparison_overlay_base_index = selected
        self._comparison_pan_sx = None
        self._comparison_pan_sy = None
        self._render_comparison_views()

    def _select_overlay_current(self, combo) -> None:
        selected = self._comparison_overlay_option_index(combo.get())
        if selected is None:
            return
        self._comparison_overlay_current_index = selected
        self._comparison_index = selected
        self._comparison_pan_sx = None
        self._comparison_pan_sy = None
        self._render_comparison_views()

    def _bind_comparison_image_events(self, image_label, preview_height: int) -> None:
        image_label.bind(
            "<MouseWheel>",
            lambda e, h=preview_height: self._on_comparison_wheel(e, self._comparison_canvas_w, h),
        )
        image_label.bind(
            "<Button-4>",
            lambda e, h=preview_height: self._on_comparison_wheel(e, self._comparison_canvas_w, h),
        )
        image_label.bind(
            "<Button-5>",
            lambda e, h=preview_height: self._on_comparison_wheel(e, self._comparison_canvas_w, h),
        )
        image_label.bind("<ButtonPress-1>", self._on_comparison_press)
        image_label.bind(
            "<B1-Motion>",
            lambda e, h=preview_height: self._on_comparison_drag(e, self._comparison_canvas_w, h),
        )
        image_label.bind("<ButtonRelease-1>", self._on_comparison_release)

    def _show_bad_sector_comparison(
        self,
        first_data_frame: int,
        track_nr: int | None,
        sector_nrs: list[int],
        *,
        initial_frame_nr: int | None = None,
        initial_slot_idx: int | None = None,
        target_index: int | None = None,
        targets: list[dict[str, object]] | None = None,
        file_chunk_index: int | None = None,
    ) -> None:
        """Open a graphical comparison window showing slot crops for selected blocks."""
        import tkinter as tk

        if file_chunk_index is None:
            entries = self._comparison_entries_for_blocks(first_data_frame, track_nr, sector_nrs)
        else:
            entries = self._comparison_entries_for_blocks(
                first_data_frame,
                track_nr,
                sector_nrs,
                file_chunk_index=file_chunk_index,
            )
            targets = []
        if not entries:
            self._hide_busy_overlay()
            self._set_status_text(f"No stored slots of the selected blocks on {self._format_track_name(track_nr)}.")
            return

        selected_index = self._comparison_selected_index(entries, sector_nrs, initial_frame_nr, initial_slot_idx)

        targets, target_index = self._resolve_comparison_targets(
            first_data_frame,
            track_nr,
            sector_nrs,
            initial_frame_nr=initial_frame_nr,
            targets=targets,
            target_index=target_index,
        )

        title = self._comparison_window_title(track_nr, sector_nrs)
        if file_chunk_index is not None:
            blocks = ",".join(str(number) for number in sector_nrs)
            title = f"Slot comparison - chunk {file_chunk_index + 1} - block {blocks}"
        if self._reuse_existing_comparison_window(title, entries, selected_index, targets, target_index):
            return

        win = tk.Toplevel(self._root)
        self._comparison_win = win
        self._set_comparison_content(entries, selected_index, targets, target_index)
        win.title(title)
        win.minsize(900, 520)
        self._build_comparison_window(win, tk)
        self._bind_comparison_window_events(win)
        self._render_comparison_views()
        win.geometry("1220x860")
        win.focus_set()
        self._hide_busy_overlay()

    def _resolve_comparison_targets(
        self,
        first_data_frame: int,
        track_nr: int | None,
        sector_nrs: list[int],
        *,
        initial_frame_nr: int | None,
        targets: list[dict[str, object]] | None,
        target_index: int | None,
    ) -> tuple[list[dict[str, object]], int | None]:
        resolved_targets = self._comparison_error_targets_from_goto() if targets is None else targets
        resolved_target_index = target_index
        if resolved_target_index is None:
            resolved_target_index = self._comparison_target_index_for(
                resolved_targets,
                first_data_frame,
                track_nr,
                sector_nrs,
                initial_frame_nr,
            )
        return resolved_targets, resolved_target_index

    def _reuse_existing_comparison_window(
        self,
        title: str,
        entries: list[dict[str, object]],
        selected_index: int,
        targets: list[dict[str, object]],
        target_index: int | None,
    ) -> bool:
        if self._comparison_win is None or not self._comparison_win.winfo_exists():
            return False
        self._set_comparison_content(entries, selected_index, targets, target_index)
        self._comparison_win.title(title)
        self._render_comparison_views()
        self._comparison_win.focus_set()
        self._hide_busy_overlay()
        return True

    def _show_sector_viewer(self, absolute_sector: int) -> None:
        import tkinter as tk
        from tkinter import ttk

        if self._sector_win is not None and self._sector_win.winfo_exists():
            if self._sector_number_var is not None:
                self._sector_number_var.set(str(absolute_sector))
            self._load_sector_viewer_selection()
            self._sector_win.lift()
            self._sector_win.focus_set()
            return

        win = tk.Toplevel(self._root)
        self._sector_win = win
        win.title("Sector viewer")
        win.geometry("1240x800")
        win.minsize(900, 520)
        win.bind("<Escape>", lambda _event: win.destroy())
        win.bind("<MouseWheel>", self._scroll_sector_rows)
        header = ttk.Frame(win, padding=(12, 10, 12, 6))
        header.pack(fill=tk.X)
        ttk.Label(header, text="Sector", style="Section.TLabel").pack(side=tk.LEFT)
        self._sector_number_var = tk.StringVar(value=str(absolute_sector))
        max_sector = self._max_sector_viewer_sector()
        previous = ttk.Button(header, text="◀", width=3, command=lambda: self._step_sector_viewer(-1))
        previous.pack(side=tk.LEFT, padx=(10, 2))
        Tooltip(previous, "Previous sector")
        sector_entry = ttk.Spinbox(
            header,
            from_=0,
            to=max_sector,
            increment=1,
            width=6,
            textvariable=self._sector_number_var,
            command=self._load_sector_viewer_selection,
        )
        sector_entry.pack(side=tk.LEFT, padx=2)
        sector_entry.bind("<Return>", lambda _event: self._load_sector_viewer_selection())
        Tooltip(sector_entry, "Absolute ADF sector", f"0–{max_sector}; Enter loads the sector.")
        following = ttk.Button(header, text="▶", width=3, command=lambda: self._step_sector_viewer(1))
        following.pack(side=tk.LEFT, padx=(2, 6))
        Tooltip(following, "Next sector")
        self._sector_location_var = tk.StringVar(value="")
        ttk.Label(header, textvariable=self._sector_location_var, font=self._theme.bold).pack(
            side=tk.LEFT,
            padx=(16, 0),
        )
        checks = ttk.Frame(win, padding=(12, 0, 12, 6))
        checks.pack(fill=tk.X)
        self._sector_check_labels = {}
        for key, caption in (("header", "MFM header"), ("data", "MFM data"), ("dos", "AmigaDOS data")):
            ttk.Label(checks, text=caption, style="Hint.TLabel").pack(side=tk.LEFT, padx=(0, 4))
            value = ttk.Label(checks, text="–", style="Value.TLabel")
            value.pack(side=tk.LEFT, padx=(0, 18))
            self._sector_check_labels[key] = value
        self._sector_status_var = tk.StringVar(value="")
        ttk.Label(checks, textvariable=self._sector_status_var, style="Hint.TLabel").pack(side=tk.LEFT)
        ttk.Separator(win).pack(fill=tk.X, padx=12)

        body = ttk.PanedWindow(win, orient="horizontal")
        body.pack(fill=tk.BOTH, expand=True, padx=12, pady=(8, 12))
        self._sector_rows_parent = ttk.Frame(body)
        self._sector_hex_parent = ttk.Frame(body, padding=(10, 0, 0, 0))
        body.add(self._sector_rows_parent, weight=3)
        body.add(self._sector_hex_parent, weight=2)
        self._load_sector_viewer_selection()
        win.focus_set()

    def _max_sector_viewer_sector(self) -> int:
        """Last absolute sector of the highest track in the loaded dump (160 ADF tracks without one)."""
        dump = self._load_current_vbss_dump()
        track_nrs = [
            track.track_nr if track.track_nr is not None else track.source_track_index
            for track in (dump.tracks if dump is not None else ())
        ]
        track_count = max(track_nrs) + 1 if track_nrs else _ADF_TRACK_COUNT
        return track_count * SECTORS_PER_TRACK - 1

    def _step_sector_viewer(self, delta: int) -> None:
        if self._sector_number_var is None:
            return
        text = self._sector_number_var.get().strip()
        if not text.isdigit():
            return
        self._sector_number_var.set(str(max(0, min(self._max_sector_viewer_sector(), int(text) + delta))))
        self._load_sector_viewer_selection()

    def _load_sector_viewer_selection(self) -> None:
        if self._sector_number_var is None:
            return
        text = self._sector_number_var.get().strip()
        max_sector = self._max_sector_viewer_sector()
        if not text.isdigit() or not 0 <= int(text) <= max_sector:
            if self._sector_status_var is not None:
                self._sector_status_var.set(f"Sector must be a number 0..{max_sector}")
            return
        self._load_sector_viewer_model(int(text))

    def _load_sector_viewer_model(self, absolute_sector: int) -> None:
        import tkinter as tk
        from tkinter import ttk

        dump = self._load_current_vbss_dump()
        if dump is None:
            if self._sector_status_var is not None:
                self._sector_status_var.set("The sector viewer needs the .vbss dump passed with --inspect.")
            return
        try:
            model = build_sector_viewer_model(dump, absolute_sector)
        except ValueError as exc:
            if self._sector_status_var is not None:
                self._sector_status_var.set(str(exc))
            return

        self._sector_model = model
        self._sector_selected_indices = dict(model.selected_indices)
        self._sector_button_refs = {}
        if self._sector_win is not None:
            self._sector_win.title(
                f"Sector viewer - sector {absolute_sector:04d} - {self._format_track_name(model.track_nr)}"
            )
        if self._sector_location_var is not None:
            self._sector_location_var.set(
                f"{self._format_track_name(model.track_nr)}   sector {model.sector_nr:02d} of track   "
                f"(absolute {absolute_sector:04d}, ADF offset ${sector_disk_offset(absolute_sector):06X})"
            )
        if self._sector_rows_parent is not None:
            for child in self._sector_rows_parent.winfo_children():
                child.destroy()
            self._build_sector_rows(tk, ttk, self._sector_rows_parent)
        if self._sector_hex_parent is not None:
            for child in self._sector_hex_parent.winfo_children():
                child.destroy()
            self._build_sector_hex(tk, ttk, self._sector_hex_parent)
        self._refresh_sector_viewer()

    def _build_sector_rows(self, tk, ttk, parent) -> None:
        ttk.Label(parent, text="VBS block candidates", style="Section.TLabel").pack(anchor="w")
        ttk.Label(
            parent,
            text="Pick one candidate per block to simulate the sector; ★ marks the decoder's choice.",
            style="Hint.TLabel",
        ).pack(anchor="w", pady=(0, 6))
        rows_frame = _ScrollableFrame(parent, padding=(0, 0, 8, 0))
        rows_frame.pack(fill=tk.BOTH, expand=True)
        rows_frame.set_background(self._theme.background)
        inner = rows_frame.body
        inner.columnconfigure(0, weight=1)
        self._sector_rows_frame = rows_frame

        model = self._sector_model
        if model is None:
            return
        for row_index, row in enumerate(model.rows):
            summary = self._sector_row_summary(row)
            title = ttk.Frame(inner)
            title.grid(row=row_index * 2, column=0, sticky="ew", pady=(8, 2))
            ttk.Label(title, text=f"Block {row.block_number:03d}", font=self._theme.bold).pack(side=tk.LEFT)
            ttk.Label(
                title,
                text=summary,
                style="Hint.TLabel" if row.missing or row.ok_count == row.candidate_count else "Bad.TLabel",
            ).pack(side=tk.LEFT, padx=(10, 0))
            button_row = ttk.Frame(inner)
            button_row.grid(row=row_index * 2 + 1, column=0, sticky="ew", padx=(12, 0))
            if row.missing:
                ttk.Label(button_row, text="no candidate stored in the dump", style="Bad.TLabel").pack(side=tk.LEFT)
                continue
            choice = tk.IntVar(value=self._sector_selected_indices.get(row.block_number, -1))
            self._sector_button_refs[(row.block_number, -1)] = choice
            for candidate_position, candidate in enumerate(row.candidates):
                button = ttk.Radiobutton(
                    button_row,
                    text=self._sector_candidate_label(candidate),
                    value=candidate.index,
                    variable=choice,
                    style=self._sector_candidate_style(candidate),
                    command=lambda b=row.block_number, i=candidate.index: self._select_sector_candidate(b, i),
                )
                button.grid(
                    row=candidate_position // _SECTOR_CANDIDATE_COLUMNS,
                    column=candidate_position % _SECTOR_CANDIDATE_COLUMNS,
                    sticky="w",
                    padx=(0, 18),
                    pady=1,
                )
                self._sector_button_refs[(row.block_number, candidate.index)] = button

    def _scroll_sector_rows(self, event) -> None:
        frame = getattr(self, "_sector_rows_frame", None)
        if frame is None or self._sector_win is None or not self._sector_win.winfo_exists():
            return
        if str(event.widget).startswith(str(frame)):
            frame.scroll(int(event.delta))

    def _build_sector_hex(self, tk, ttk, parent) -> None:
        ttk.Label(parent, text="Decoded sector", style="Section.TLabel").pack(anchor="w")
        ttk.Label(
            parent,
            text="Payload of the simulated candidate selection; offsets are byte positions in the ADF.",
            style="Hint.TLabel",
        ).pack(
            anchor="w",
            pady=(0, 6),
        )
        text_frame = ttk.Frame(parent)
        text_frame.pack(fill=tk.BOTH, expand=True)
        scroll = ttk.Scrollbar(text_frame, orient="vertical")
        self._sector_hex_text = tk.Text(
            text_frame,
            width=74,
            height=36,
            wrap="none",
            state=tk.DISABLED,
            font=self._theme.mono,
            relief="solid",
            borderwidth=1,
            padx=6,
            pady=4,
            background=TEXT_BACKGROUND,
            foreground=TEXT_FOREGROUND,
            highlightthickness=0,
            yscrollcommand=scroll.set,
        )
        scroll.configure(command=self._sector_hex_text.yview)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self._sector_hex_text.pack(fill=tk.BOTH, expand=True)

    def _sector_row_summary(self, row) -> str:
        if row.missing:
            return "missing"
        payload = "same payload" if row.all_payload_same else f"{row.payload_variants} different payloads"
        return f"{row.candidate_count} candidates, {payload}, checksum OK {row.ok_count}/{row.candidate_count}"

    def _sector_candidate_label(self, candidate) -> str:
        block = candidate.block
        frame = "?" if candidate.frame_number is None else self._display_frame_id(candidate.frame_number)
        slot = "?" if candidate.slot_index is None else f"{candidate.slot_index:02d}"
        checksum = {True: "OK", False: "BAD"}.get(candidate.checksum_ok, "checksum ?")
        repaired = " repaired" if block is not None and block.repair_actions else ""
        marker = "★ " if candidate.selected else ""
        return f"{marker}#{candidate.index + 1}  frame {frame} slot {slot}  {checksum}{repaired}"

    @staticmethod
    def _sector_candidate_style(candidate) -> str:
        block = candidate.block
        if block is None or candidate.checksum_ok is None:
            return "TRadiobutton"
        if block.repair_actions:
            return "Repaired.TRadiobutton"
        return "Ok.TRadiobutton" if candidate.checksum_ok else "Bad.TRadiobutton"

    def _select_sector_candidate(self, block_number: int, candidate_index: int) -> None:
        self._sector_selected_indices[block_number] = candidate_index
        self._refresh_sector_viewer()

    def _set_sector_check(self, key: str, ok: bool | None) -> None:
        label = self._sector_check_labels.get(key) if hasattr(self, "_sector_check_labels") else None
        if label is None:
            return
        if ok is None:
            label.configure(text="n/a", style="Value.TLabel")
        else:
            label.configure(text="OK" if ok else "BAD", style="Ok.TLabel" if ok else "Bad.TLabel")

    def _refresh_sector_viewer(self) -> None:
        model = self._sector_model
        if model is None:
            return
        for row in model.rows:
            choice = self._sector_button_refs.get((row.block_number, -1))
            selected = self._sector_selected_indices.get(row.block_number)
            if choice is not None and selected is not None and choice.get() != selected:
                choice.set(selected)
        state = decode_sector_selection(model, self._sector_selected_indices)
        self._set_sector_check("header", state.header_checksum_ok)
        self._set_sector_check("data", state.data_checksum_ok)
        self._set_sector_check("dos", state.dos_checksum_ok)
        if self._sector_status_var is not None:
            self._sector_status_var.set(
                f"MFM header reports track {state.sector.track_nr:03d}, sector {state.sector.sector_nr:02d}"
            )
        if self._sector_hex_text is not None:
            self._sector_hex_text.configure(state="normal")
            self._sector_hex_text.delete("1.0", "end")
            self._sector_hex_text.insert(
                "1.0",
                format_hex_dump(state.sector.payload, base_offset=sector_disk_offset(model.absolute_sector)),
            )
            self._sector_hex_text.configure(state="disabled")

    def _load_current_vbss_dump(self):
        if self._vbss_path is None:
            return None
        dump = self._load_cached_vbss_dump(self._vbss_path)
        return dump if isinstance(dump, VbsDiskDump) else None

    def _build_comparison_window(self, win, tk) -> None:
        self._build_comparison_controls(win, tk)
        self._build_comparison_tabs(win, tk)
        self._build_comparison_content_area(win, tk)

    def _bind_comparison_content_events(
        self,
        content,
        content_canvas,
        content_inner,
        content_scroll,
        content_window,
    ) -> None:
        def _on_inner_configure(_event=None):
            content_canvas.configure(scrollregion=content_canvas.bbox("all"))

        content_inner.bind("<Configure>", _on_inner_configure)

        def _on_resize(event):
            if event.width <= 1 or event.height <= 1:
                return
            # Size rows from the visible canvas itself so row headers and previews never overflow it.
            content_canvas.itemconfigure(content_window, width=event.width)
            self._comparison_canvas_w = max(600, event.width - 12)
            self._comparison_canvas_h = max(360, event.height - 16)
            self._render_comparison_views()

        content_canvas.bind("<Configure>", _on_resize)

        def _on_scroll(event):
            delta = event.delta
            if getattr(event, "num", None) == 4:
                delta = 120
            elif getattr(event, "num", None) == 5:
                delta = -120
            self._scroll_comparison_content(delta)

        content_canvas.bind("<MouseWheel>", _on_scroll)
        content_canvas.bind("<Button-4>", _on_scroll)
        content_canvas.bind("<Button-5>", _on_scroll)

    def _bind_comparison_window_events(self, win) -> None:
        win.bind("<Left>", lambda _e: self._comparison_step(-1))
        win.bind("<Right>", lambda _e: self._comparison_step(1))
        win.bind("<Escape>", lambda _e: self._close_comparison_window())
        win.protocol("WM_DELETE_WINDOW", self._close_comparison_window)

    def _comparison_selected_index(
        self,
        entries: list[dict[str, object]],
        sector_nrs: list[int],
        initial_frame_nr: int | None,
        initial_slot_idx: int | None,
    ) -> int:
        if initial_frame_nr is not None and initial_slot_idx is not None:
            for index, entry in enumerate(entries):
                if entry["frame_nr"] == initial_frame_nr and entry["slot_idx"] == initial_slot_idx:
                    return index
            return 0
        if initial_frame_nr is None:
            return 0
        wanted_blocks = set(sector_nrs)
        for index, entry in enumerate(entries):
            if entry["frame_nr"] == initial_frame_nr and entry.get("block_nr") in wanted_blocks:
                return index
        return 0

    def _do_goto_frame(self) -> None:
        if self._var_goto_frame is None:
            return
        text = self._var_goto_frame.get().strip()
        if not text:
            return
        idx = self._frame_index_from_goto_text(text)
        if idx is None:
            return
        if idx != self._frame_idx:
            self._frame_idx = idx
            self._gray_cache = None
            self._clear_goto_highlight()
            self._sync_trackbar()
            self._refresh()
        if self._root is not None:
            self._root.focus_set()

    def _slot_index_from_error_label(self, label: str) -> int | None:
        match = re.search(r"\bslot\s+(\d{1,2})\b", label)
        if match is None:
            return None
        slot_index = int(match.group(1))
        return slot_index if 0 <= slot_index < constants.BLOCKS_PER_FRAME else None

    def _format_frame_range(self, frames: list[int]) -> str:
        if not frames:
            return "-"
        if len(frames) == 1:
            return self._display_frame_id(frames[0])
        return f"{self._display_frame_id(frames[0])}-{self._display_frame_id(frames[-1])}"

    def _coerce_int_list(self, value) -> list[int]:
        if not isinstance(value, list):
            return []
        result: list[int] = []
        for item in value:
            if isinstance(item, bool):
                continue
            if isinstance(item, int):
                result.append(item)
        return result

    def _split_error_items(
        self, value, first_data_frame: int | None
    ) -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:
        """Split error_frames into (missing_items, other_error_items)."""
        if not isinstance(value, list):
            return [], []

        missing: list[tuple[str, int]] = []
        errors: list[tuple[str, int]] = []
        for entry in value:
            if not isinstance(entry, dict):
                continue
            frame_nr = entry.get("frame")
            if not isinstance(frame_nr, int) or isinstance(frame_nr, bool):
                continue
            if frame_nr not in self._frames:
                continue
            label = self._format_error_frame_label(frame_nr, entry)
            ms = entry.get("missing_slots", 0)
            has_missing = isinstance(ms, int) and ms > 0
            has_other = any(
                isinstance(entry.get(k), int) and entry.get(k) > 0
                for k in (
                    "unknown_slots",
                    "bad_checksum_slots",
                    "out_of_range_slots",
                    "out_of_order_slots",
                    "non_data_slots",
                    "empty_slots",
                    "tracksync_slots",
                )
            )
            if has_missing and not has_other:
                missing.append((label, frame_nr))
            else:
                self._goto_error_entries[(first_data_frame, label, frame_nr)] = entry
                errors.append((label, frame_nr))
        missing.sort(key=lambda item: item[1])
        errors.sort(key=lambda item: item[1])
        return missing, errors

    def _expand_error_items_per_block(
        self,
        error_items: list[tuple[str, int]],
        first_data_frame: int | None,
    ) -> list[tuple[str, int, int | None, list[int] | None, int | None]]:
        """Expand error items so each bad block gets its own tree entry.

        Returns (label, frame_nr, track_nr_or_None, [block_number]_or_None, slot_index_or_None).
        Items without stored slot detail keep track_nr/sector_nrs as None.
        """
        expanded: list[tuple[str, int, int | None, list[int] | None, int | None]] = []
        seen_expanded: set[tuple[int, int | None, str, int | None, int | None]] = set()
        total = len(error_items)
        for index, (label, frame_nr) in enumerate(error_items, start=1):
            self._set_status_message(f"Building Go To error index: frame {index}/{total}", index - 1, total)
            track_nr = self._track_nr_for_frame(first_data_frame, frame_nr)
            entry = self._goto_error_entries.get((first_data_frame, label, frame_nr), {})
            if self._append_expanded_slot_errors(
                expanded,
                seen_expanded,
                entry.get("slot_errors"),
                frame_nr=frame_nr,
                track_nr=track_nr,
            ):
                self._set_status_message(f"Building Go To error index: frame {index}/{total}", index, total)
                continue

            self._append_expanded_frame_level_errors(expanded, seen_expanded, entry, label, frame_nr, track_nr)
            self._set_status_message(f"Building Go To error index: frame {index}/{total}", index, total)
        return expanded

    def _append_expanded_slot_errors(
        self,
        expanded: list[tuple[str, int, int | None, list[int] | None, int | None]],
        seen_expanded: set[tuple[int, int | None, str, int | None, int | None]],
        slot_errors,
        *,
        frame_nr: int,
        track_nr: int | None,
    ) -> bool:
        if not isinstance(slot_errors, list) or not slot_errors:
            return False

        categories_by_slot: dict[int, set[str]] = {}
        for slot_error in slot_errors:
            if not isinstance(slot_error, dict):
                continue
            slot_index = slot_error.get("slot_index")
            category = slot_error.get("category")
            if not isinstance(slot_index, int) or isinstance(slot_index, bool) or not isinstance(category, str):
                continue
            categories_by_slot.setdefault(slot_index, set()).add(category)

        for slot_error in slot_errors:
            if not isinstance(slot_error, dict):
                continue
            category = str(slot_error.get("category") or "Other")
            slot_index = slot_error.get("slot_index")
            if not isinstance(slot_index, int) or isinstance(slot_index, bool):
                continue
            if category == "Bad checksum" and "Out of range" in categories_by_slot.get(slot_index, set()):
                continue
            block_nr_raw = slot_error.get("block_number")
            block_nr = (
                block_nr_raw
                if isinstance(block_nr_raw, int)
                and not isinstance(block_nr_raw, bool)
                and 0 <= block_nr_raw < BLOCKS_PER_TRACK
                else None
            )
            dedupe_key = (frame_nr, track_nr, category, slot_index, block_nr)
            if dedupe_key in seen_expanded:
                continue
            seen_expanded.add(dedupe_key)
            block_label = f"b{block_nr:03d}" if block_nr is not None else "block ?"
            expanded.append(
                (
                    f"{category}: Frame {self._display_frame_id(frame_nr)} slot {slot_index:02d} {block_label}",
                    frame_nr,
                    track_nr,
                    [block_nr] if block_nr is not None else None,
                    slot_index,
                )
            )
        return True

    def _append_expanded_frame_level_errors(
        self,
        expanded: list[tuple[str, int, int | None, list[int] | None, int | None]],
        seen_expanded: set[tuple[int, int | None, str, int | None, int | None]],
        entry: dict[str, object],
        label: str,
        frame_nr: int,
        track_nr: int | None,
    ) -> None:
        count_keys = (
            ("unknown_slots", "Unknown"),
            ("bad_checksum_slots", "Bad checksum"),
            ("out_of_range_slots", "Out of range"),
            ("out_of_order_slots", "Out of order"),
            ("non_data_slots", "Non-data"),
            ("empty_slots", "Empty"),
            ("tracksync_slots", "Tracksync"),
        )
        added_frame_level = False
        for key, category in count_keys:
            value = entry.get(key)
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                dedupe_key = (frame_nr, track_nr, category, None, None)
                if dedupe_key in seen_expanded:
                    continue
                seen_expanded.add(dedupe_key)
                expanded.append((f"{category}: {label}", frame_nr, track_nr, None, None))
                added_frame_level = True
        if added_frame_level:
            return
        dedupe_key = (frame_nr, track_nr, "Other", None, None)
        if dedupe_key not in seen_expanded:
            seen_expanded.add(dedupe_key)
            expanded.append((f"Other: {label}", frame_nr, track_nr, None, None))

    def _expanded_error_item_parts(
        self,
        item: tuple,
    ) -> tuple[str, int, int | None, list[int] | None, int | None]:
        label = str(item[0])
        frame_nr = int(item[1])
        track_nr = item[2] if len(item) > 2 and isinstance(item[2], int) and not isinstance(item[2], bool) else None
        block_nrs = item[3] if len(item) > 3 and isinstance(item[3], list) else None
        slot_index = item[4] if len(item) > 4 and isinstance(item[4], int) and not isinstance(item[4], bool) else None
        if slot_index is None:
            slot_index = self._slot_index_from_error_label(label)
        return label, frame_nr, track_nr, block_nrs, slot_index

    def _coerce_bad_sector_items(self, value, first_data_frame: int | None) -> list[tuple[str, int, int, list[int]]]:
        """Parse bad_sector_list from JSON into (label, frame_nr, track_nr, sector_nrs) items."""
        if not isinstance(value, list) or first_data_frame is None:
            return []

        by_track: dict[int, list[int]] = {}
        checksum_errors: dict[tuple[int, int], list[str]] = {}
        for entry in value:
            if not isinstance(entry, dict):
                continue
            track_nr = entry.get("track")
            sector_nr = entry.get("sector")
            if not isinstance(track_nr, int) or isinstance(track_nr, bool):
                continue
            if not isinstance(sector_nr, int) or isinstance(sector_nr, bool):
                continue
            by_track.setdefault(track_nr, []).append(sector_nr)
            checksum_errors[track_nr, sector_nr] = entry.get("checksum_errors", [])

        items: list[tuple[str, int, int, list[int]]] = []
        for track_nr in sorted(by_track):
            sectors = sorted(by_track[track_nr])
            sector_labels = []
            for sector_nr in sectors:
                reasons = checksum_errors[track_nr, sector_nr]
                suffix = f" [{', '.join(reasons)}]" if reasons else ""
                sector_labels.append(f"{track_nr * SECTORS_PER_TRACK + sector_nr}{suffix}")
            matching_frames = self._comparison_matching_frames(first_data_frame, track_nr)
            frame_nr = next((frame for frame, _payload in matching_frames if frame in self._frames), None)
            label = f"T{track_nr // 2:02d}.{track_nr % 2} sectors {', '.join(sector_labels)}"
            items.append((label, frame_nr, track_nr, sectors))
        return items

    def _coerce_repaired_block_items(self, value) -> list[tuple[str, int, int, list[int], int | None]]:
        if not isinstance(value, list):
            return []

        items: list[tuple[str, int, int, list[int], int | None]] = []
        for entry in value:
            if not isinstance(entry, dict):
                continue
            track_nr = entry.get("track")
            frame_nr = entry.get("frame")
            slot_index = entry.get("slot")
            block_nr = entry.get("block")
            if not isinstance(track_nr, int) or isinstance(track_nr, bool):
                continue
            if not isinstance(frame_nr, int) or isinstance(frame_nr, bool):
                continue
            if not isinstance(block_nr, int) or isinstance(block_nr, bool):
                continue
            if not isinstance(slot_index, int) or isinstance(slot_index, bool):
                slot_index = None
            repair_actions = tuple(str(action) for action in entry.get("repair_actions", ()) if str(action))
            selected = bool(entry.get("selected", False))
            repair_text = ", ".join(repair_actions) if repair_actions else "repair"
            selection_text = "selected" if selected else "candidate"
            slot_text = f" slot {slot_index:02d}" if slot_index is not None else ""
            label = (
                f"Frame {self._display_frame_id(frame_nr)}{slot_text} "
                f"Block {block_nr:03d}  {selection_text}; repair={repair_text}"
            )
            items.append((label, frame_nr, track_nr, [block_nr], slot_index))
        return items

    def _track_nr_for_frame(self, first_data_frame: int | None, frame_nr: int) -> int | None:
        payload = self._cached_frame_payload(frame_nr)
        track_nr = payload.get("track_nr") if isinstance(payload, dict) else None
        return track_nr if isinstance(track_nr, int) and not isinstance(track_nr, bool) else None

    def _format_track_label(self, track_nr: int | None, count: int) -> str:
        base = "Other frames" if track_nr is None else self._format_track_name(track_nr)
        return f"{base} ({count})"

    def _sector_track_frames_for_entry(self, entry: dict, first_data_frame: int | None) -> tuple[tuple[int, int], ...]:
        cached_frames = entry.get("_cached_frames")
        track_frames: dict[int, int] = {}
        if isinstance(cached_frames, dict):
            for frame_nr, payload in sorted(cached_frames.items()):
                if not isinstance(frame_nr, int) or isinstance(frame_nr, bool) or frame_nr not in self._frames:
                    continue
                if not isinstance(payload, dict):
                    continue
                track_nr = payload.get("track_nr")
                if not isinstance(track_nr, int) or isinstance(track_nr, bool):
                    continue
                track_frames.setdefault(track_nr, frame_nr)

        for _label, frame_nr, track_nr, _sector_nrs in self._coerce_bad_sector_items(
            entry.get("decode", {}).get("bad_sector_list") if isinstance(entry.get("decode"), dict) else None,
            first_data_frame,
        ):
            if frame_nr in self._frames:
                track_frames.setdefault(track_nr, frame_nr)

        return tuple(sorted(track_frames.items()))

    def _insert_goto_lazy_placeholder(self, parent_id: str, text: str) -> None:
        if self._goto_tree is None:
            return
        placeholder_id = self._goto_tree.insert(parent_id, "end", text=text)
        self._goto_tree_lazy_placeholders.add(placeholder_id)

    def _clear_goto_tree_item_state(self, item_id: str) -> None:
        self._goto_tree_frames.pop(item_id, None)
        self._goto_tree_slots.pop(item_id, None)
        self._goto_tree_bad_sectors.pop(item_id, None)
        self._goto_tree_lazy_specs.pop(item_id, None)
        self._goto_tree_lazy_placeholders.discard(item_id)

    def _delete_goto_tree_subtree(self, item_id: str) -> None:
        if self._goto_tree is None:
            return
        for child_id in self._goto_tree.get_children(item_id):
            self._delete_goto_tree_subtree(child_id)
        self._clear_goto_tree_item_state(item_id)
        self._goto_tree.delete(item_id)

    def _delete_goto_tree_children(self, parent_id: str) -> None:
        if self._goto_tree is None:
            return
        for child_id in list(self._goto_tree.get_children(parent_id)):
            self._delete_goto_tree_subtree(child_id)

    def _goto_tree_current_item(self) -> str | None:
        if self._goto_tree is None:
            return None
        # ttk focuses the clicked item before <<TreeviewOpen>>, so focus wins over a stale selection.
        focus = getattr(self._goto_tree, "focus", None)
        if callable(focus):
            item_id = focus()
            if isinstance(item_id, str) and item_id:
                return item_id
        selection = self._goto_tree.selection()
        if selection:
            return selection[0]
        return None

    def _sector_block_numbers(self, first_data_frame: int, track_nr: int, sector_nr: int) -> tuple[int, ...]:
        for entry in self._load_sequence_cache_entries():
            if entry.get("first_data_frame") != first_data_frame:
                continue
            numbers = entry.get("sector_numbers", {}).get(track_nr, ())
            if sector_nr in numbers:
                return _slot_overlapping_block_numbers(numbers.index(sector_nr))
        return ()

    def _populate_goto_sector_children(
        self, parent_id: str, *, first_data_frame: int, track_nr: int, frame_nr: int, sector_nr: int
    ) -> None:
        if self._goto_tree is None:
            return
        block_positions: dict[int, tuple[int, int]] = {}
        for candidate_frame, payload in self._comparison_matching_frames(first_data_frame, track_nr):
            if candidate_frame not in self._frames:
                continue
            for slot_index, slot_info in enumerate(payload.get("slot_infos", ())):
                if slot_info.block_nr is not None:
                    block_positions.setdefault(slot_info.block_nr, (candidate_frame, slot_index))
        for block_nr in self._sector_block_numbers(first_data_frame, track_nr, sector_nr):
            child_id = self._goto_tree.insert(parent_id, "end", text=f"Block {block_nr:03d}")
            position = block_positions.get(block_nr)
            if position is not None:
                self._goto_tree_frames[child_id], self._goto_tree_slots[child_id] = position
            self._goto_tree_bad_sectors[child_id] = (first_data_frame, track_nr, [block_nr])

    def _insert_goto_sector_item(
        self, parent_id: str, *, first_data_frame: int, track_nr: int, frame_nr: int, sector_nr: int
    ) -> None:
        if self._goto_tree is None:
            return
        abs_sector_nr = track_nr * SECTORS_PER_TRACK + sector_nr
        block_nrs = list(self._sector_block_numbers(first_data_frame, track_nr, sector_nr))
        reasons = []
        for entry in self._load_sequence_cache_entries():
            if entry.get("first_data_frame") != first_data_frame:
                continue
            for sector in entry.get("decode", {}).get("bad_sector_list", ()):
                if sector.get("track") == track_nr and sector.get("sector") == sector_nr:
                    reasons = sector.get("checksum_errors", [])
                    break
            break
        suffix = f" [{', '.join(reasons)}]" if reasons else ""
        sector_id = self._goto_tree.insert(
            parent_id,
            "end",
            text=f"Sector {abs_sector_nr:04d}  {self._format_track_name(track_nr)} s{sector_nr:02d}{suffix}",
            open=False,
        )
        if frame_nr is not None:
            self._goto_tree_frames[sector_id] = frame_nr
        if not block_nrs:
            self._goto_tree.insert(sector_id, "end", text="Position unavailable in dump")
            return
        self._goto_tree_bad_sectors[sector_id] = (first_data_frame, track_nr, block_nrs)
        self._goto_tree_lazy_specs[sector_id] = {
            "kind": "sector",
            "first_data_frame": first_data_frame,
            "track_nr": track_nr,
            "frame_nr": frame_nr,
            "sector_nr": sector_nr,
        }
        self._insert_goto_lazy_placeholder(sector_id, "Expand to load blocks...")

    def _populate_goto_sectors_root(self, parent_id: str, *, group: GotoGroup) -> None:
        if self._goto_tree is None or group.first_data_frame is None:
            return
        for track_nr, frame_nr in group.sector_track_frames:
            for sector_nr in range(SECTORS_PER_TRACK):
                self._insert_goto_sector_item(
                    parent_id,
                    first_data_frame=group.first_data_frame,
                    track_nr=track_nr,
                    frame_nr=frame_nr,
                    sector_nr=sector_nr,
                )

    def _bad_sector_entries(self, group: GotoGroup) -> list[tuple[int, int, int]]:
        seen: set[tuple[int, int]] = set()
        bad_sectors: list[tuple[int, int, int]] = []
        for _label, frame_nr, track_nr, sector_nrs in group.bad_sector_items:
            for sector_nr in sorted(sector_nrs):
                key = (track_nr, sector_nr)
                if key in seen:
                    continue
                seen.add(key)
                bad_sectors.append((track_nr, frame_nr, sector_nr))
        bad_sectors.sort(key=lambda item: (item[0], item[2], item[1]))
        return bad_sectors

    def _populate_goto_bad_sectors_root(self, parent_id: str, *, group: GotoGroup) -> None:
        if self._goto_tree is None or group.first_data_frame is None:
            return
        for track_nr, frame_nr, sector_nr in self._bad_sector_entries(group):
            self._insert_goto_sector_item(
                parent_id,
                first_data_frame=group.first_data_frame,
                track_nr=track_nr,
                frame_nr=frame_nr,
                sector_nr=sector_nr,
            )

    def _group_items_by_track(self, items, first_data_frame: int | None):
        grouped: dict[int | None, list] = {}
        for item in items:
            frame_nr = item[1]
            track_nr = (
                item[2]
                if len(item) > 2 and isinstance(item[2], int) and not isinstance(item[2], bool)
                else self._track_nr_for_frame(first_data_frame, frame_nr)
            )
            grouped.setdefault(track_nr, []).append(item)
        return [
            (track_nr, grouped[track_nr])
            for track_nr in sorted(grouped, key=lambda value: (value is None, value if value is not None else 0))
        ]

    def _build_goto_groups(self) -> list[GotoGroup]:
        if self._goto_groups_cache is not None:
            return list(self._goto_groups_cache)

        self._set_status_message("Building Go To index...")
        entries = self._load_sequence_cache_entries()
        self._goto_error_entries.clear()

        fps = getattr(self._source, "fps", None)
        visual_header_frames = (
            max(1, int(round(float(fps) * VISUAL_HEADER_SECONDS)))
            if isinstance(fps, (int, float)) and fps > 0
            else None
        )

        groups: list[GotoGroup] = []
        for entry in entries:
            header = entry.get("header")
            if not isinstance(header, dict):
                header = {}

            disk_name = str(
                header.get("name")
                or entry.get("video_dir")
                or getattr(getattr(self._source, "video_dir", None), "name", "disk")
            )
            if entry.get("file_backup_type"):
                disk_name = f"{disk_name}  ({entry['file_backup_type']})"
            sync_frames = self._coerce_int_list(entry.get("sync_frames"))
            data_sync_frames = self._coerce_int_list(entry.get("data_sync_frames"))

            header_frame = entry.get("header_frame")
            if not isinstance(header_frame, int) or isinstance(header_frame, bool):
                header_frame = None

            first_data_frame = entry.get("first_data_frame")
            if not isinstance(first_data_frame, int) or isinstance(first_data_frame, bool):
                first_data_frame = None

            decode = entry.get("decode") if isinstance(entry.get("decode"), dict) else {}
            missing_items, error_items = self._split_error_items(decode.get("error_frames"), first_data_frame)
            bad_sector_items = self._coerce_bad_sector_items(decode.get("bad_sector_list"), first_data_frame)
            unconfirmed_sector_items = self._coerce_bad_sector_items(
                decode.get("unconfirmed_sector_list"), first_data_frame
            )
            repaired_block_items = self._coerce_repaired_block_items(decode.get("repaired_blocks"))
            sector_track_frames = self._sector_track_frames_for_entry(entry, first_data_frame)
            items = self._goto_group_items(
                entry,
                decode,
                sync_frames,
                data_sync_frames,
                header_frame,
                first_data_frame,
                visual_header_frames,
            )
            root_frame = self._goto_group_root_frame(items, header_frame, first_data_frame, error_items, missing_items)

            groups.append(
                GotoGroup(
                    disk_name=disk_name,
                    root_frame=root_frame,
                    items=tuple(items),
                    first_data_frame=first_data_frame,
                    error_items=tuple(error_items),
                    missing_items=tuple(missing_items),
                    bad_sector_items=tuple(bad_sector_items),
                    repaired_block_items=tuple(repaired_block_items),
                    sector_track_frames=sector_track_frames,
                    unconfirmed_sector_items=tuple(unconfirmed_sector_items),
                )
            )

        groups.sort(
            key=lambda item: (
                item.root_frame is None,
                item.root_frame if item.root_frame is not None else 0,
                item.disk_name.lower(),
            )
        )
        self._goto_groups_cache = groups
        return list(groups)

    def _goto_group_items(
        self,
        entry: dict,
        decode: dict,
        sync_frames: list[int],
        data_sync_frames: list[int],
        header_frame: int | None,
        first_data_frame: int | None,
        visual_header_frames: int | None,
    ) -> list[tuple[str, int]]:
        items: list[tuple[str, int]] = []
        if sync_frames:
            if visual_header_frames is not None:
                visual_start = max(self._frames[0], sync_frames[0] - visual_header_frames)
                items.append(
                    (
                        "Visual Header ("
                        f"{self._display_frame_id(visual_start)}-"
                        f"{self._display_frame_id(sync_frames[0])})",
                        visual_start,
                    )
                )
            items.append((f"Header sync ({self._format_frame_range(sync_frames)})", sync_frames[0]))
        if header_frame is not None:
            items.append((f"Backup header ({self._display_frame_id(header_frame)})", header_frame))
        if data_sync_frames:
            items.append((f"First data sync ({self._format_frame_range(data_sync_frames)})", data_sync_frames[0]))
        if first_data_frame is not None:
            items.append(self._goto_group_data_item(entry, decode, first_data_frame))
        for chunk in entry.get("file_chunks", ()):
            items.append((self._file_chunk_label(chunk), chunk.start_frame))
        return items

    def _file_chunk_label(self, chunk: VbsFileChunkReport) -> str:
        section = "file tree" if chunk.section == "tree" else "payload"
        frames = f"{self._display_frame_id(chunk.start_frame)}-{self._display_frame_id(chunk.end_frame)}"
        if chunk.corrected_errors is not None:
            blocks = chunk.present_blocks
            quality = f"{chunk.corrected_errors} RS fixes"
        else:
            blocks = chunk.prefix_blocks
            quality = f"Assembled: OK {chunk.checksum_blocks}/{blocks}, bad {len(chunk.bad_block_numbers)}"
            if chunk.bad_slot_reads is not None and chunk.missing_slot_reads is not None:
                quality += f" · Slot reads: {chunk.bad_slot_reads} bad, {chunk.missing_slot_reads} unrecognized"
        return f"Chunk {chunk.index + 1} {section} ({frames}) · {blocks} blocks · {quality}"

    def _file_frame_context_text(self, frame_nr: int) -> str | None:
        payload = self._cached_frame_payload(frame_nr)
        frame = payload.get("file_frame") if isinstance(payload, dict) else None
        if not isinstance(frame, VbsFileFrameReport):
            return None
        section = "file tree" if frame.section == "tree" else "payload"
        return f"FileSystem backup, chunk {frame.chunk_index + 1} ({section})"

    def _goto_group_data_item(
        self,
        entry: dict,
        decode: dict,
        first_data_frame: int,
    ) -> tuple[str, int]:
        decode_last_frame_raw = decode.get("last_frame")
        decode_last_frame = (
            decode_last_frame_raw
            if isinstance(decode_last_frame_raw, int) and not isinstance(decode_last_frame_raw, bool)
            else None
        )
        if decode_last_frame is not None:
            return (
                f"Data ({self._display_frame_id(first_data_frame)}-{self._display_frame_id(decode_last_frame)})",
                first_data_frame,
            )

        data_decode = entry.get("data_decode")
        if isinstance(data_decode, dict):
            frames = data_decode.get("frames")
            if isinstance(frames, int) and not isinstance(frames, bool) and frames > 1:
                return (
                    "Data ("
                    f"{self._display_frame_id(first_data_frame)}-"
                    f"{self._display_frame_id(first_data_frame + frames - 1)}"
                    ")",
                    first_data_frame,
                )

        return (f"Data ({self._display_frame_id(first_data_frame)})", first_data_frame)

    def _goto_group_root_frame(
        self,
        items: list[tuple[str, int]],
        header_frame: int | None,
        first_data_frame: int | None,
        error_items: list[tuple[str, int]],
        missing_items: list[tuple[str, int]],
    ) -> int | None:
        if items:
            return items[0][1]
        if header_frame is not None:
            return header_frame
        if first_data_frame is not None:
            return first_data_frame
        if error_items:
            return error_items[0][1]
        if missing_items:
            return missing_items[0][1]
        return None

    def _cached_expanded_error_items(
        self,
        error_items: tuple[tuple[str, int], ...],
        first_data_frame: int | None,
    ) -> list[tuple[str, int, int | None, list[int] | None, int | None]]:
        key = (first_data_frame, error_items)
        cached = self._expanded_error_items_cache.get(key)
        if cached is not None:
            return list(cached)

        self._set_status_message(f"Building Go To error index: {len(error_items)} frame(s)...", 0, len(error_items))
        expanded = self._expand_error_items_per_block(list(error_items), first_data_frame)
        self._expanded_error_items_cache[key] = expanded
        return list(expanded)

    def _populate_goto_tree_group(
        self,
        group: GotoGroup,
        *,
        non_error_categories: set[str],
        comparison_targets: list[dict[str, object]],
        insert_expanded_section,
        insert_grouped_frame_section,
    ) -> None:
        assert self._goto_tree is not None
        root_id = self._goto_tree.insert("", "end", text=group.disk_name, open=True)
        root_frame = group.root_frame
        if root_frame is not None:
            self._goto_tree_frames[root_id] = root_frame
        for label, frame_nr in group.items:
            child_id = self._goto_tree.insert(root_id, "end", text=label)
            self._goto_tree_frames[child_id] = frame_nr
        insert_grouped_frame_section(root_id, "Missing slots/frames", group.missing_items, group.first_data_frame)
        if group.error_items:
            expanded = self._cached_expanded_error_items(group.error_items, group.first_data_frame)
            if expanded:
                real_errors: list[tuple[str, int, int | None, list[int] | None]] = []
                non_errors: dict[str, list[tuple[str, int, int | None, list[int] | None]]] = {
                    category: [] for category in sorted(non_error_categories)
                }
                for item in expanded:
                    label = item[0]
                    category, _, _child_label = label.partition(": ")
                    if category in non_error_categories:
                        non_errors[category].append(item)
                    else:
                        real_errors.append(item)
                insert_expanded_section(
                    root_id,
                    "Errors",
                    real_errors,
                    group.first_data_frame,
                    comparison_targets=comparison_targets,
                    include_comparison_targets=True,
                )
                for category in sorted(non_error_categories):
                    insert_expanded_section(
                        root_id,
                        category,
                        non_errors[category],
                        group.first_data_frame,
                        include_comparison_targets=False,
                        flatten_categories=True,
                    )
        if group.bad_sector_items:
            self._populate_goto_tree_bad_sector_sections(root_id, group, comparison_targets)
        if group.unconfirmed_sector_items:
            self._populate_goto_tree_sectors_by_track(
                root_id, group, group.unconfirmed_sector_items, title="Unconfirmed sectors by track"
            )
        if group.repaired_block_items:
            self._populate_goto_tree_repaired_sections(root_id, group)
        if group.sector_track_frames and group.first_data_frame is not None:
            sector_count = len(group.sector_track_frames) * SECTORS_PER_TRACK
            sectors_id = self._goto_tree.insert(root_id, "end", text=f"Sectors ({sector_count})", open=False)
            self._goto_tree_frames[sectors_id] = group.sector_track_frames[0][1]
            self._goto_tree_lazy_specs[sectors_id] = {
                "kind": "sectors-root",
                "group": group,
            }
            self._insert_goto_lazy_placeholder(sectors_id, "Expand to load sectors...")

    def _populate_goto_tree_bad_sector_sections(
        self,
        root_id: str,
        group: GotoGroup,
        comparison_targets: list[dict[str, object]],
    ) -> None:
        assert self._goto_tree is not None
        bad_sector_entries = self._bad_sector_entries(group)
        if bad_sector_entries and group.first_data_frame is not None:
            bad_sectors_id = self._goto_tree.insert(
                root_id, "end", text=f"Bad sectors ({len(bad_sector_entries)})", open=False
            )
            self._goto_tree_frames[bad_sectors_id] = bad_sector_entries[0][1]
            self._goto_tree_lazy_specs[bad_sectors_id] = {
                "kind": "bad-sectors-root",
                "group": group,
            }
            self._insert_goto_lazy_placeholder(bad_sectors_id, "Expand to load bad sectors...")

        self._populate_goto_tree_sectors_by_track(root_id, group, group.bad_sector_items, title="Bad sectors by track")

    def _populate_goto_tree_sectors_by_track(
        self,
        root_id: str,
        group: GotoGroup,
        sector_items: tuple[tuple[str, int, int, list[int]], ...],
        *,
        title: str,
    ) -> None:
        assert self._goto_tree is not None
        bad_by_track_id = self._goto_tree.insert(
            root_id, "end", text=f"{title} ({len(sector_items)} tracks)", open=False
        )
        self._goto_tree_frames[bad_by_track_id] = sector_items[0][1]
        for track_nr, items_for_track in self._group_items_by_track(sector_items, group.first_data_frame):
            track_id = self._goto_tree.insert(
                bad_by_track_id,
                "end",
                text=self._format_track_label(track_nr, len(items_for_track)),
                open=False,
            )
            self._goto_tree_frames[track_id] = items_for_track[0][1]
            for label, frame_nr, item_track_nr, sector_nrs in items_for_track:
                _track_label, _separator, child_label = label.partition(" ")
                child_id = self._goto_tree.insert(track_id, "end", text=child_label or label)
                self._goto_tree_frames[child_id] = frame_nr
                if group.first_data_frame is not None:
                    self._goto_tree_bad_sectors[child_id] = (
                        group.first_data_frame,
                        item_track_nr,
                        self._block_numbers_for_sectors(group.first_data_frame, item_track_nr, sector_nrs),
                    )

    def _block_numbers_for_sectors(self, first_data_frame: int, track_nr: int, sector_nrs: list[int]) -> list[int]:
        """VBS block numbers overlapping the given sectors-within-track, in order and without duplicates."""
        block_nrs: list[int] = []
        for sector_nr in sector_nrs:
            for block_nr in self._sector_block_numbers(first_data_frame, track_nr, sector_nr):
                if block_nr not in block_nrs:
                    block_nrs.append(block_nr)
        return block_nrs

    def _populate_goto_tree_repaired_sections(self, root_id: str, group: GotoGroup) -> None:
        assert self._goto_tree is not None
        repaired_id = self._goto_tree.insert(
            root_id, "end", text=f"Repaired blocks ({len(group.repaired_block_items)})", open=False
        )
        self._goto_tree_frames[repaired_id] = group.repaired_block_items[0][1]
        for track_nr, items_for_track in self._group_items_by_track(group.repaired_block_items, group.first_data_frame):
            track_id = self._goto_tree.insert(
                repaired_id, "end", text=self._format_track_label(track_nr, len(items_for_track)), open=False
            )
            self._goto_tree_frames[track_id] = items_for_track[0][1]
            for label, frame_nr, item_track_nr, block_nrs, slot_index in items_for_track:
                child_id = self._goto_tree.insert(track_id, "end", text=label)
                self._goto_tree_frames[child_id] = frame_nr
                if slot_index is not None:
                    self._goto_tree_slots[child_id] = slot_index
                if group.first_data_frame is not None:
                    self._goto_tree_bad_sectors[child_id] = (group.first_data_frame, item_track_nr, block_nrs)

    def _goto_insert_expanded_section(
        self,
        parent_id: str,
        section_title: str,
        expanded_items: list[tuple[str, int, int | None, list[int] | None, int | None]],
        first_data_frame: int | None,
        *,
        comparison_targets: list[dict[str, object]] | None = None,
        include_comparison_targets: bool = False,
        flatten_categories: bool = False,
    ) -> None:
        if self._goto_tree is None or not expanded_items:
            return
        if comparison_targets is None:
            comparison_targets = []
        section_id = self._goto_tree.insert(
            parent_id, "end", text=f"{section_title} ({len(expanded_items)})", open=False
        )
        self._goto_tree_frames[section_id] = expanded_items[0][1]

        def _insert_leaf(
            parent: str,
            label: str,
            child_label: str,
            frame_nr: int,
            track_nr: int | None,
            block_nrs: list[int] | None,
            slot_index: int | None,
        ) -> None:
            assert self._goto_tree is not None
            child_id = self._goto_tree.insert(parent, "end", text=child_label)
            self._goto_tree_frames[child_id] = frame_nr
            if slot_index is not None:
                self._goto_tree_slots[child_id] = slot_index
            if include_comparison_targets and first_data_frame is not None and track_nr is not None and block_nrs:
                self._goto_tree_bad_sectors[child_id] = (first_data_frame, track_nr, block_nrs)
                comparison_targets.append(
                    {
                        "label": label,
                        "frame_nr": frame_nr,
                        "first_data_frame": first_data_frame,
                        "track_nr": track_nr,
                        "block_nrs": list(block_nrs),
                    }
                )

        def _insert_track_node(parent: str, track_nr: int | None, items_for_track) -> str:
            assert self._goto_tree is not None
            track_id = self._goto_tree.insert(
                parent, "end", text=self._format_track_label(track_nr, len(items_for_track)), open=False
            )
            self._goto_tree_frames[track_id] = items_for_track[0][1]
            return track_id

        if flatten_categories:
            for track_nr, items_for_track in self._group_items_by_track(expanded_items, first_data_frame):
                track_id = _insert_track_node(section_id, track_nr, items_for_track)
                for item in items_for_track:
                    label, frame_nr, item_track_nr, block_nrs, slot_index = self._expanded_error_item_parts(item)
                    _category, _separator, child_label = label.partition(": ")
                    _insert_leaf(
                        track_id,
                        label,
                        child_label or label,
                        frame_nr,
                        item_track_nr,
                        block_nrs,
                        slot_index,
                    )
            return

        category_items: dict[str, list[tuple[str, int, int | None, list[int] | None, int | None]]] = {}
        for item in expanded_items:
            label, frame_nr, track_nr, block_nrs, slot_index = self._expanded_error_item_parts(item)
            category, _, child_label = label.partition(": ")
            if not child_label:
                category = "Other"
            category_items.setdefault(category, []).append((label, frame_nr, track_nr, block_nrs, slot_index))

        for category, items_for_category in category_items.items():
            category_id = self._goto_tree.insert(
                section_id, "end", text=f"{category} ({len(items_for_category)})", open=False
            )
            self._goto_tree_frames[category_id] = items_for_category[0][1]
            for track_nr, items_for_track in self._group_items_by_track(items_for_category, first_data_frame):
                track_id = _insert_track_node(category_id, track_nr, items_for_track)
                for item in items_for_track:
                    label, frame_nr, item_track_nr, block_nrs, slot_index = self._expanded_error_item_parts(item)
                    _category, _separator, child_label = label.partition(": ")
                    _insert_leaf(
                        track_id,
                        label,
                        child_label or label,
                        frame_nr,
                        item_track_nr,
                        block_nrs,
                        slot_index,
                    )

    def _goto_insert_grouped_frame_section(
        self,
        parent_id: str,
        section_title: str,
        items: tuple[tuple[str, int], ...],
        first_data_frame: int | None,
    ) -> None:
        if self._goto_tree is None or not items:
            return
        section_id = self._goto_tree.insert(parent_id, "end", text=f"{section_title} ({len(items)})", open=False)
        self._goto_tree_frames[section_id] = items[0][1]
        for track_nr, items_for_track in self._group_items_by_track(items, first_data_frame):
            track_id = self._goto_tree.insert(
                section_id, "end", text=self._format_track_label(track_nr, len(items_for_track)), open=False
            )
            self._goto_tree_frames[track_id] = items_for_track[0][1]
            for label, frame_nr in items_for_track:
                child_id = self._goto_tree.insert(track_id, "end", text=label)
                self._goto_tree_frames[child_id] = frame_nr

    def _populate_goto_tree(self) -> None:
        if self._goto_tree is None:
            return

        self._set_status_message("Building Go To tree...", 0, 1)
        self._goto_tree_frames.clear()
        self._goto_tree_slots.clear()
        self._goto_tree_bad_sectors.clear()
        self._goto_tree_lazy_specs.clear()
        self._goto_tree_lazy_placeholders.clear()
        for item_id in self._goto_tree.get_children():
            self._goto_tree.delete(item_id)

        non_error_categories = {"Empty", "Non-data", "Out of order", "Out of range", "Tracksync", "Unknown"}

        comparison_targets: list[dict[str, object]] = []
        groups = self._build_goto_groups()
        total_groups = len(groups) or 1
        for group_index, group in enumerate(groups, start=1):
            self._set_status_message(
                f"Building Go To tree: {group_index}/{total_groups}", group_index - 1, total_groups
            )
            self._populate_goto_tree_group(
                group,
                non_error_categories=non_error_categories,
                comparison_targets=comparison_targets,
                insert_expanded_section=self._goto_insert_expanded_section,
                insert_grouped_frame_section=self._goto_insert_grouped_frame_section,
            )
            self._set_status_message(f"Building Go To tree: {group_index}/{total_groups}", group_index, total_groups)
        self._comparison_error_targets_cache = comparison_targets
        self._hide_busy_overlay()

    def _on_goto_tree_open(self, _event=None) -> None:
        if self._goto_tree is None:
            return
        item_id = self._goto_tree_current_item()
        if item_id is None:
            return
        spec = self._goto_tree_lazy_specs.get(item_id)
        if spec is None:
            return
        children = self._goto_tree.get_children(item_id)
        if children and not any(child_id in self._goto_tree_lazy_placeholders for child_id in children):
            return
        self._delete_goto_tree_children(item_id)
        kind = spec.get("kind")
        if kind == "sectors-root":
            group = spec.get("group")
            if isinstance(group, GotoGroup):
                self._populate_goto_sectors_root(item_id, group=group)
        elif kind == "bad-sectors-root":
            group = spec.get("group")
            if isinstance(group, GotoGroup):
                self._populate_goto_bad_sectors_root(item_id, group=group)
        elif kind == "sector":
            first_data_frame = spec.get("first_data_frame")
            track_nr = spec.get("track_nr")
            frame_nr = spec.get("frame_nr")
            sector_nr = spec.get("sector_nr")
            if all(
                isinstance(value, int) and not isinstance(value, bool)
                for value in (first_data_frame, track_nr, frame_nr, sector_nr)
            ):
                self._populate_goto_sector_children(
                    item_id,
                    first_data_frame=int(first_data_frame),
                    track_nr=int(track_nr),
                    frame_nr=int(frame_nr),
                    sector_nr=int(sector_nr),
                )

    def _on_goto_tree_close(self, _event=None) -> None:
        if self._goto_tree is None:
            return
        item_id = self._goto_tree_current_item()
        if item_id is None or item_id not in self._goto_tree_lazy_specs:
            return
        kind = self._goto_tree_lazy_specs[item_id].get("kind")
        self._delete_goto_tree_children(item_id)
        if kind == "sectors-root":
            self._insert_goto_lazy_placeholder(item_id, "Expand to load sectors...")
        elif kind == "bad-sectors-root":
            self._insert_goto_lazy_placeholder(item_id, "Expand to load bad sectors...")
        elif kind == "sector":
            self._insert_goto_lazy_placeholder(item_id, "Expand to load blocks...")

    def _goto_tree_visible_items(self) -> list[str]:
        if self._goto_tree is None:
            return []

        item_getter = getattr(self._goto_tree, "item", None)

        def _is_open(item_id: str) -> bool:
            if not callable(item_getter):
                return True
            try:
                return bool(item_getter(item_id, "open"))
            except TypeError:
                item = item_getter(item_id)
                return bool(item.get("open")) if isinstance(item, dict) else True

        visible: list[str] = []

        def _append_visible(item_id: str) -> None:
            visible.append(item_id)
            if not _is_open(item_id):
                return
            for child_id in self._goto_tree.get_children(item_id):
                _append_visible(child_id)

        for root_id in self._goto_tree.get_children(""):
            _append_visible(root_id)
        return visible

    def _move_goto_tree_selection(self, delta: int, _event=None) -> str:
        if self._goto_tree is None:
            return "break"
        visible = self._goto_tree_visible_items()
        if not visible:
            return "break"
        selection = self._goto_tree.selection()
        current_item = selection[0] if selection else visible[0]
        try:
            current_index = visible.index(current_item)
        except ValueError:
            current_index = 0
        target_index = max(0, min(len(visible) - 1, current_index + delta))
        target_id = visible[target_index]

        selection_setter = getattr(self._goto_tree, "selection_set", None)
        if callable(selection_setter):
            selection_setter(target_id)
        focus = getattr(self._goto_tree, "focus", None)
        if callable(focus):
            focus(target_id)
        see = getattr(self._goto_tree, "see", None)
        if callable(see):
            see(target_id)
        self._on_goto_tree_select()
        return "break"

    def _populate_goto_tree_after_first_paint(self) -> None:
        if self._goto_tree is None:
            return
        self._set_status_message("Building Go To tree...", 0, 1)
        self._populate_goto_tree()
        self._apply_initial_target_once()

    def _goto_raw_frame(self, frame_nr: int, slot_index: int | None = None) -> None:
        try:
            idx = self._frames.index(frame_nr)
        except ValueError:
            idx = min(range(len(self._frames)), key=lambda i: abs(self._frames[i] - frame_nr))
        if idx != self._frame_idx:
            self._frame_idx = idx
            self._gray_cache = None
            self._sync_trackbar()
            self._refresh()
        if slot_index is None:
            self._clear_goto_highlight()
            self._redraw()
        else:
            self._goto_highlight_slot_idx = slot_index
            self._selected_slot_idx = slot_index
            self._update_slot_detail()
            self._redraw()

    def _frame_for_initial_track(self, track_nr: int) -> int | None:
        groups = self._goto_groups_cache or []
        for group in groups:
            for candidate_track_nr, frame_nr in group.sector_track_frames:
                if candidate_track_nr == track_nr:
                    return frame_nr
        return None

    def _frame_for_initial_sector(self, abs_sector_nr: int) -> int | None:
        if abs_sector_nr < 0:
            return None
        track_nr = abs_sector_nr // SECTORS_PER_TRACK
        sector_nr = abs_sector_nr % SECTORS_PER_TRACK
        groups = self._goto_groups_cache or []
        for group in groups:
            for _label, frame_nr, candidate_track_nr, sector_nrs in group.bad_sector_items:
                if candidate_track_nr == track_nr and sector_nr in sector_nrs:
                    return frame_nr
        return self._frame_for_initial_track(track_nr)

    def _apply_initial_target_once(self) -> None:
        target = self._initial_target
        self._initial_target = None
        if target is None:
            return
        kind = target.get("kind")
        if kind in {"frame", "slot"}:
            frame_nr = target.get("frame")
            slot_index = target.get("slot") if kind == "slot" else None
            if isinstance(frame_nr, int) and not isinstance(frame_nr, bool):
                if isinstance(slot_index, int) and not isinstance(slot_index, bool):
                    self._goto_raw_frame(frame_nr, slot_index)
                else:
                    self._goto_raw_frame(frame_nr)
            return
        if kind == "track":
            track_nr = target.get("track")
            if isinstance(track_nr, int) and not isinstance(track_nr, bool):
                frame_nr = self._frame_for_initial_track(track_nr)
                if frame_nr is not None:
                    self._goto_raw_frame(frame_nr)
            return
        if kind == "sector":
            abs_sector_nr = target.get("sector")
            if isinstance(abs_sector_nr, int) and not isinstance(abs_sector_nr, bool):
                frame_nr = self._frame_for_initial_sector(abs_sector_nr)
                if frame_nr is not None:
                    self._goto_raw_frame(frame_nr)
                if target.get("edit") is True:
                    self._root.after(50, lambda sector=abs_sector_nr: self._show_sector_viewer(sector))

    def _initial_refresh_then_populate_goto(self) -> None:
        self._set_status_message("Preparing first preview...", 0, 1)
        self._refresh()
        self._set_status_message("Preparing first preview...", 1, 1)
        if self._root is not None:
            self._root.after(50, self._populate_goto_tree_after_first_paint)

    def _on_goto_tree_select(self, _event=None) -> None:
        if self._goto_tree is None or self._var_goto_frame is None:
            return
        focus_set = getattr(self._goto_tree, "focus_set", None)
        if callable(focus_set):
            focus_set()
        selection = self._goto_tree.selection()
        if not selection:
            return
        item_id = selection[0]
        if self._goto_tree.get_children(item_id):
            self._clear_goto_highlight()
            self._redraw()
            return
        target = self._goto_tree_frames.get(item_id)
        if target is None:
            self._clear_goto_highlight()
            self._redraw()
            return
        slot_index = self._goto_tree_slots.get(item_id)
        self._var_goto_frame.set(self._display_frame_id(target))
        self._do_goto_frame()
        focus_set = getattr(self._goto_tree, "focus_set", None)
        if callable(focus_set):
            focus_set()
        if slot_index is not None:
            self._goto_highlight_slot_idx = slot_index
            self._selected_slot_idx = slot_index
            self._update_slot_detail()
            self._redraw()
        else:
            self._clear_goto_highlight()
            self._redraw()

    def _slot_error_categories(self, cached_payload: dict) -> dict[int, list[str]]:
        slot_errors = cached_payload.get("slot_errors") if isinstance(cached_payload.get("slot_errors"), list) else []
        slot_error_categories: dict[int, list[str]] = {}
        for slot_error in slot_errors:
            if not isinstance(slot_error, dict):
                continue
            slot_index = slot_error.get("slot_index")
            category = slot_error.get("category")
            if not isinstance(slot_index, int) or isinstance(slot_index, bool) or not isinstance(category, str):
                continue
            slot_error_categories.setdefault(slot_index, []).append(category)
        return slot_error_categories

    # ── Build and run ─────────────────────────────────────────────────────────

    def _build_root_window(self, tk) -> None:
        self._root = tk.Tk()
        self._root.title(_INSPECTOR_TITLE)
        self._root.geometry("1440x860")
        self._root.minsize(1000, 640)
        self._root.resizable(True, True)
        self._theme = apply_theme(self._root)

    def _build_status_bar(self, tk) -> None:
        from tkinter import ttk

        bar = ttk.Frame(self._root, padding=(10, 3, 10, 4))
        bar.pack(side=tk.BOTTOM, fill=tk.X)
        ttk.Separator(self._root, orient="horizontal").pack(side=tk.BOTTOM, fill=tk.X)
        self._var_status = tk.StringVar(value="")
        ttk.Label(bar, textvariable=self._var_status, style="Hint.TLabel").pack(side=tk.LEFT)
        shortcuts = ttk.Label(bar, text="Keyboard shortcuts", style="Status.TLabel", cursor="question_arrow")
        shortcuts.pack(side=tk.RIGHT)
        Tooltip(shortcuts, "Keyboard and mouse", _INSPECTOR_SHORTCUTS_TEXT)
        legend = ttk.Label(bar, text="Legend", style="Status.TLabel", cursor="question_arrow")
        legend.pack(side=tk.RIGHT, padx=(0, 16))
        Tooltip(legend, "Colours and markers", legend=_INSPECTOR_LEGEND)

    def _build_main_pane(self, ttk):
        pane = ttk.PanedWindow(self._root, orient="horizontal")
        pane.pack(side="top", fill="both", expand=True, padx=8, pady=(8, 6))
        left_frame = ttk.Frame(pane)
        right_panel = ttk.Frame(pane, padding=(8, 0, 0, 0))
        pane.add(left_frame, weight=3)
        pane.add(right_panel, weight=1)

        def _place_sash(attempts_left: int = 40) -> None:
            width = pane.winfo_width()
            if width < 2 * _RIGHT_PANEL_WIDTH and attempts_left > 0:
                self._root.after(50, lambda: _place_sash(attempts_left - 1))
                return
            pane.sashpos(0, max(width // 2, width - _RIGHT_PANEL_WIDTH))

        self._root.after(50, _place_sash)
        return left_frame, right_panel

    def _build_left_panel(self, tk, ttk, left_frame) -> None:
        left_frame.rowconfigure(1, weight=1)
        left_frame.columnconfigure(0, weight=1)
        self._build_tab_row(tk, ttk, left_frame)
        self._build_canvas_row(tk, left_frame)
        self._build_trackbar(tk, left_frame)
        self._build_navigation_bar(tk, left_frame)

    def _build_tab_row(self, tk, ttk, left_frame) -> None:
        toolbar = ttk.Frame(left_frame, padding=(0, 0, 0, 6))
        toolbar.grid(row=0, column=0, sticky="ew")
        ttk.Label(toolbar, text="View", style="Hint.TLabel").pack(side=tk.LEFT, padx=(0, 6))
        self._tab_mode_var = tk.StringVar(value=self._tab_mode)
        for mode, text, tip in _INSPECTOR_VIEW_MODES:
            button = ttk.Radiobutton(
                toolbar,
                text=text,
                value=mode,
                variable=self._tab_mode_var,
                style="Toolbutton",
                command=lambda selected=mode: self._set_tab_mode(selected),
            )
            button.pack(side=tk.LEFT)
            Tooltip(button, f"{text} view", tip)
        ttk.Separator(toolbar, orient="vertical").pack(side=tk.LEFT, fill=tk.Y, padx=12)
        ttk.Label(toolbar, text="Overlay", style="Hint.TLabel").pack(side=tk.LEFT, padx=(0, 6))
        self._show_slots_var = tk.BooleanVar(value=self._show_slots)
        self._btn_slots = ttk.Checkbutton(
            toolbar,
            text="Slots",
            variable=self._show_slots_var,
            style="Toolbutton",
            command=self._toggle_slots,
        )
        self._btn_slots.pack(side=tk.LEFT)
        Tooltip(self._btn_slots, "Slot overlay", "Colour each slot by its decoded category and show slot labels.")
        self._show_lines_var = tk.BooleanVar(value=self._show_lines)
        self._btn_lines = ttk.Checkbutton(
            toolbar,
            text="Lines",
            variable=self._show_lines_var,
            style="Toolbutton",
            command=self._toggle_lines,
        )
        self._btn_lines.pack(side=tk.LEFT)
        Tooltip(self._btn_lines, "Guide lines (L)", "Show sync-anchor columns and the bbox top/bottom lines.")
        export = ttk.Button(toolbar, text="Export PNG…", command=self._export_png)
        export.pack(side=tk.RIGHT)
        Tooltip(export, "Export PNG (Ctrl+S)", "Save the current preview as a PNG image.")
        from ._output_paths import FFMPEG_UNAVAILABLE_HINT, ffmpeg_copy_available

        save_video = ttk.Button(toolbar, text="Save video…", command=self._save_vbss_video)
        save_video.pack(side=tk.RIGHT, padx=(0, 6))
        save_video_hint = (
            "Save this backup's part of the video to a separate file, cut like --split-video "
            "(stream copy with ffmpeg, visual header included)."
        )
        if not ffmpeg_copy_available():
            save_video.state(["disabled"])
            save_video_hint = FFMPEG_UNAVAILABLE_HINT
        Tooltip(save_video, "Save video", save_video_hint)
        self._btn_sector_viewer = ttk.Button(toolbar, text="Sector viewer…", command=self._open_current_sector_viewer)
        self._btn_sector_viewer.pack(side=tk.RIGHT, padx=(0, 6))
        Tooltip(
            self._btn_sector_viewer,
            "Sector viewer",
            "Inspect every VBS block candidate of the first sector on the current track and simulate candidate "
            "choices. Available on floppy data frames.",
        )

    def _vbss_video_range(self) -> tuple[int, int, float] | None:
        """``(first_frame, last_frame, lead_in_seconds)`` of the loaded dump, as ``--split-video`` cuts it."""
        if self._vbss_path is None:
            return None
        starts: list[int] = []
        ends: list[int] = []
        lead_in_seconds = 0.0
        for entry in self._load_sequence_cache_entries():
            frames = self._coerce_int_list(entry.get("sync_frames"))
            header_frame = entry.get("header_frame")
            for value in (header_frame, entry.get("first_data_frame")):
                if isinstance(value, int) and not isinstance(value, bool):
                    frames.append(value)
            decode = entry.get("decode") if isinstance(entry.get("decode"), dict) else {}
            last_frame = decode.get("last_frame")
            if not frames or not isinstance(last_frame, int) or isinstance(last_frame, bool):
                continue
            starts.append(min(frames))
            ends.append(last_frame)
            if isinstance(header_frame, int) and not isinstance(header_frame, bool):
                # --split-video keeps the visual header shown before the sync of every non-data-only backup.
                lead_in_seconds = VISUAL_HEADER_SECONDS
        if not starts:
            return None
        return min(starts), max(ends), lead_in_seconds

    def _frames_in_vbss_range(self, frames: list[int]) -> list[int]:
        video_range = self._vbss_video_range()
        if video_range is None:
            return frames
        first_frame, last_frame, lead_in_seconds = video_range
        fps = getattr(self._source, "fps", None)
        if lead_in_seconds > 0 and isinstance(fps, (int, float)) and fps > 0:
            first_frame -= int(round(float(fps) * lead_in_seconds))
        inside = [frame_nr for frame_nr in frames if first_frame <= frame_nr <= last_frame]
        return inside or frames

    def _save_vbss_video(self) -> None:
        import threading
        from tkinter import filedialog

        from ._output_paths import export_video_frame_range

        video_range = self._vbss_video_range()
        input_path = getattr(self._source, "source_path", None)
        if video_range is None or not isinstance(input_path, Path) or self._vbss_path is None:
            self._set_status_text("Save video needs a video input and the .vbss dump passed with --inspect.")
            return
        first_frame, last_frame, lead_in_seconds = video_range
        suffix = input_path.suffix or ".avi"
        video_dir = self._vbss_path.parent.parent / "video" if self._vbss_path.parent.name == "vbss" else None
        path = filedialog.asksaveasfilename(
            defaultextension=suffix,
            filetypes=[("Video files", f"*{suffix}"), ("All files", "*.*")],
            initialdir=str(video_dir if video_dir is not None and video_dir.is_dir() else self._vbss_path.parent),
            initialfile=f"{self._vbss_path.stem}{suffix}",
            title="Save the backup's video range",
        )
        if not path:
            return
        root = self._root
        self._set_status_text(f"Saving video to {path}...")

        def _export() -> None:
            import subprocess

            try:
                export_video_frame_range(
                    self._source,
                    input_path,
                    Path(path),
                    first_frame=first_frame,
                    last_frame=last_frame,
                    lead_in_seconds=lead_in_seconds,
                )
                message = f"Saved video to {path}"
            except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                message = f"Saving video failed: {exc}"
            if root is not None:
                root.after(0, lambda: self._set_status_text(message))

        threading.Thread(target=_export, daemon=True).start()

    def _open_current_sector_viewer(self) -> None:
        _first_data_frame, track_nr = self._frame_track_context()
        if track_nr is None:
            self._set_status_text("Sector viewer needs a floppy data frame with a known track.")
            return
        self._show_sector_viewer(track_nr * SECTORS_PER_TRACK + (self._selected_slot_sector_index() or 0))

    def _selected_slot_sector_index(self) -> int | None:
        """Sector viewer slot of the track that holds the dump block number of the selected frame slot."""
        slot_idx = self._selected_slot_idx
        if slot_idx is None or not 0 <= slot_idx < len(self._slot_infos):
            return None
        block_nr = self._slot_infos[slot_idx].block_nr
        if block_nr is None:
            return None
        first_data_frame, track_nr = self._frame_track_context()
        if first_data_frame is None or track_nr is None:
            return None
        return next(
            (
                index
                for index in range(SECTORS_PER_TRACK)
                if block_nr in self._sector_block_numbers(first_data_frame, track_nr, index)
            ),
            None,
        )

    def _build_canvas_row(self, tk, left_frame) -> None:
        self._canvas = tk.Canvas(left_frame, bg="black", highlightthickness=0, borderwidth=0)
        self._canvas.grid(row=1, column=0, sticky="nsew")
        self._canvas.bind("<Configure>", self._on_canvas_configure)
        self._canvas.bind("<MouseWheel>", self._on_wheel)
        self._canvas.bind("<Button-4>", self._on_wheel)
        self._canvas.bind("<Button-5>", self._on_wheel)
        self._canvas.bind("<ButtonPress-1>", self._on_canvas_press)
        self._canvas.bind("<B1-Motion>", self._on_canvas_drag)
        self._canvas.bind("<ButtonRelease-1>", self._on_canvas_release)
        self._canvas.bind("<Motion>", self._on_canvas_motion)
        self._canvas.bind("<Leave>", self._on_canvas_leave)

    def _build_trackbar(self, tk, left_frame) -> None:
        from tkinter import ttk

        self._trackbar_var = tk.DoubleVar(value=self._frame_idx)
        self._trackbar = ttk.Scale(
            left_frame,
            from_=0,
            to=max(0, len(self._frames) - 1),
            orient=tk.HORIZONTAL,
            variable=self._trackbar_var,
            command=self._on_trackbar_change,
        )
        self._trackbar.grid(row=2, column=0, sticky="ew", pady=(6, 0))

    def _build_navigation_bar(self, tk, left_frame) -> None:
        from tkinter import ttk

        nav = ttk.Frame(left_frame, padding=(0, 6, 0, 0))
        nav.grid(row=3, column=0, sticky="ew")
        for text, delta, tip in (
            ("-18", -18, "Back 18 frames (Page Up)"),
            ("-6", -6, "Back 6 frames (Shift+Left)"),
            ("◀", -1, "Previous frame (Left)"),
            ("▶", 1, "Next frame (Right)"),
            ("+6", 6, "Forward 6 frames (Shift+Right)"),
            ("+18", 18, "Forward 18 frames (Page Down)"),
        ):
            button = ttk.Button(nav, text=text, width=3, command=lambda step=delta: self._navigate(step))
            button.pack(side=tk.LEFT, padx=(0, 2))
            Tooltip(button, tip)
        self._var_frame = tk.StringVar(value="")
        ttk.Label(nav, textvariable=self._var_frame, font=self._theme.bold).pack(side=tk.LEFT, padx=(12, 0))
        self._var_frame_position = tk.StringVar(value="")
        ttk.Label(nav, textvariable=self._var_frame_position, style="Hint.TLabel").pack(side=tk.LEFT, padx=(10, 0))
        go_button = ttk.Button(nav, text="Go", width=4, command=self._do_goto_frame)
        go_button.pack(side=tk.RIGHT)
        self._var_goto_frame = tk.StringVar(value="")
        goto_entry = ttk.Entry(nav, textvariable=self._var_goto_frame, width=10)
        goto_entry.pack(side=tk.RIGHT, padx=(6, 4))
        goto_entry.bind("<Return>", lambda _e: self._do_goto_frame())
        goto_help = "Frame number, or interlaced display id such as 25600A / 25600B."
        Tooltip(goto_entry, "Go to frame", goto_help)
        Tooltip(go_button, "Go to frame", goto_help)
        ttk.Label(nav, text="Go to frame", style="Hint.TLabel").pack(side=tk.RIGHT)

    def _build_right_panel(self, tk, ttk, right_panel) -> None:
        notebook = ttk.Notebook(right_panel)
        notebook.pack(fill="both", expand=True)
        self._right_notebook = notebook
        self._build_goto_tab(tk, ttk, notebook)
        self._build_decode_tab(tk, ttk, notebook)

    def _info_grid(self, ttk, parent, fields: tuple[tuple[str, str], ...]) -> dict[str, object]:
        import tkinter as tk

        grid = ttk.Frame(parent)
        grid.pack(fill="x")
        grid.columnconfigure(1, weight=1)
        variables: dict[str, object] = {}
        for row, (key, caption) in enumerate(fields):
            ttk.Label(grid, text=caption, style="Hint.TLabel").grid(row=row, column=0, sticky="nw", padx=(0, 12))
            var = tk.StringVar(value="–")
            value = ttk.Label(grid, textvariable=var, style="Value.TLabel", wraplength=300, justify="left")
            value.grid(row=row, column=1, sticky="nw", pady=1)
            variables[key] = var
            self._info_value_labels[key] = value
        return variables

    def _build_decode_tab(self, tk, ttk, notebook) -> None:
        decode_tab = ttk.Frame(notebook, padding=(10, 8, 10, 8))
        notebook.add(decode_tab, text="Decode")
        ttk.Label(decode_tab, text="Frame", style="Section.TLabel").pack(anchor="w")
        ttk.Separator(decode_tab).pack(fill="x", pady=(2, 6))
        self._info_vars = self._info_grid(ttk, decode_tab, _FRAME_INFO_FIELDS)
        ttk.Label(decode_tab, text="Slot", style="Section.TLabel").pack(anchor="w", pady=(12, 0))
        ttk.Separator(decode_tab).pack(fill="x", pady=(2, 6))
        self._slot_vars = self._info_grid(ttk, decode_tab, _SLOT_INFO_FIELDS)
        self._build_decode_detail_area(tk, ttk, decode_tab)

    def _build_decode_detail_area(self, tk, ttk, decode_tab) -> None:
        header = ttk.Frame(decode_tab)
        header.pack(fill="x", pady=(12, 0))
        ttk.Label(header, text="Block data", style="Section.TLabel").pack(side="left")
        ttk.Separator(decode_tab).pack(fill="x", pady=(2, 6))
        text_frame = ttk.Frame(decode_tab)
        text_frame.pack(fill="both", expand=True)
        text_frame.rowconfigure(0, weight=1)
        text_frame.columnconfigure(0, weight=1)
        self._txt_detail = tk.Text(
            text_frame,
            width=52,
            height=18,
            wrap="none",
            state=tk.DISABLED,
            font=self._theme.mono,
            relief="solid",
            borderwidth=1,
            padx=6,
            pady=4,
            background=TEXT_BACKGROUND,
            foreground=TEXT_FOREGROUND,
            highlightthickness=0,
        )
        y_scroll = ttk.Scrollbar(text_frame, orient="vertical", command=self._txt_detail.yview)
        x_scroll = ttk.Scrollbar(text_frame, orient="horizontal", command=self._txt_detail.xview)
        self._txt_detail.configure(yscrollcommand=y_scroll.set, xscrollcommand=x_scroll.set)
        self._txt_detail.grid(row=0, column=0, sticky="nsew")
        y_scroll.grid(row=0, column=1, sticky="ns")
        x_scroll.grid(row=1, column=0, sticky="ew")
        self._configure_detail_tags()

    def _configure_detail_tags(self) -> None:
        configure_detail_tags(self._txt_detail, self._theme)

    def _build_goto_tab(self, tk, ttk, notebook) -> None:
        goto_tab = ttk.Frame(notebook, padding=(10, 8, 10, 8))
        notebook.add(goto_tab, text="Go to")
        ttk.Label(
            goto_tab,
            text="Sections, errors, and sectors from the cached .vbss analysis. Enter opens the slot comparison.",
            style="Description.TLabel",
            wraplength=330,
            justify="left",
        ).pack(anchor="w", pady=(0, 6))
        goto_tree_frame = ttk.Frame(goto_tab)
        goto_tree_frame.pack(fill="both", expand=True)
        goto_scroll = ttk.Scrollbar(goto_tree_frame, orient="vertical")
        self._goto_tree = ttk.Treeview(goto_tree_frame, show="tree", selectmode="browse", height=14)
        self._goto_tree.configure(yscrollcommand=goto_scroll.set)
        goto_scroll.configure(command=self._goto_tree.yview)
        goto_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self._goto_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self._goto_tree.bind("<<TreeviewSelect>>", self._on_goto_tree_select)
        self._goto_tree.bind("<<TreeviewOpen>>", self._on_goto_tree_open)
        self._goto_tree.bind("<<TreeviewClose>>", self._on_goto_tree_close)
        self._goto_tree.bind("<Button-1>", self._focus_goto_tree, add="+")
        self._goto_tree.bind("<Up>", lambda event: self._move_goto_tree_selection(-1, event))
        self._goto_tree.bind("<Down>", lambda event: self._move_goto_tree_selection(1, event))
        self._goto_tree.bind("<Return>", self._activate_goto_tree_selection)
        self._goto_tree.bind("<KP_Enter>", self._activate_goto_tree_selection)
        self._goto_tree.insert("", "end", text="Building the Go to index…", open=True)

    def _finalize_run_setup(self) -> None:
        self._root.bind("<KeyPress>", self._on_key)
        self._root.protocol("WM_DELETE_WINDOW", self._close_window)
        self._root.focus_set()
        self._set_status_message("Preparing first preview...", 0, 1)
        self._root.update()
        self._root.after(10, self._initial_refresh_then_populate_goto)

    def run(self) -> None:
        import tkinter as tk
        from tkinter import ttk

        self._build_root_window(tk)
        self._build_status_bar(tk)
        left_frame, right_panel = self._build_main_pane(ttk)
        self._build_left_panel(tk, ttk, left_frame)
        self._build_right_panel(tk, ttk, right_panel)
        self._finalize_run_setup()
        self._root.mainloop()
        return None


# ── Public entry point ────────────────────────────────────────────────────────


def run_vbs_inspector(
    source: FrameSource,
    initial_bbox: tuple[int, int, int, int],
    initial_frame: int | None = None,
    initial_sample_effort: int = 1,
    vbss_path: Path | None = None,
    initial_target: dict[str, object] | None = None,
    loaded_dump: VbsDiskDump | VbsFileDump | None = None,
) -> None:
    """Open the interactive decode inspector; blocks until the window closes."""
    return VbsInspector(
        source,
        initial_bbox,
        initial_frame,
        initial_sample_effort=initial_sample_effort,
        vbss_path=vbss_path,
        initial_target=initial_target,
        loaded_dump=loaded_dump,
    ).run()
