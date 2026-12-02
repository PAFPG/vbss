"""Frame rendering, overlay drawing, and preview panel construction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import constants
from .constants import (
    BLOCK_HEIGHT,
    BYTES_PER_LINE,
)
from .gui_types import (
    ANCHOR_RGBA,
    BBOX_BOTTOM_RGBA,
    BBOX_TOP_RGBA,
    PREVIEW_BAD_RGB,
    PREVIEW_BG_RGB,
    PREVIEW_DIM_RGB,
    PREVIEW_LEFT_GUTTER,
    PREVIEW_OK_RGB,
    PREVIEW_PANEL_LINE,
    PREVIEW_PANEL_RGB,
    PREVIEW_RIGHT_GUTTER,
    PREVIEW_TEXT_RGB,
    RS_SYNC_LABELS,
    SAMPLE_POINT_RGB,
    SLOT_BAD_DARK_RGBA,
    SLOT_BAD_RGBA,
    SLOT_GRID_RGBA,
    SLOT_HOVER_LINE,
    SLOT_HOVER_RGBA,
    SLOT_OK_DARK_RGBA,
    SLOT_OK_RGBA,
    SLOT_REPAIRED_DARK_RGBA,
    SLOT_REPAIRED_RGBA,
    SLOT_SELECTED_RGBA,
    SYNC_FILL_RGBA,
    SYNC_LABEL_DEFAULT,
    SYNC_LABELS,
    SlotInfo,
    default_rs_section_rows,
)
from .png_input import _gray_to_mask, carrier_column_geometry, logical_pixel_sample_points

# ── PIL font ──────────────────────────────────────────────────────────────────


def load_font(size: int = 10) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)  # Pillow ≥ 10.1
    except TypeError:
        return ImageFont.load_default()


# ── Dark-slot zebra helper ────────────────────────────────────────────────────


def build_dark_slots(infos: list[SlotInfo]) -> frozenset[int]:
    """Return indices of slots that should use the darker zebra variant."""
    dark: set[int] = set()
    n = len(infos)
    i = 0
    while i < n:
        s = infos[i].status
        if s not in ("ok", "bad"):
            i += 1
            continue
        j = i
        while j < n and infos[j].status == s:
            j += 1
        if j - i > 1:  # consecutive run of same colour
            for k in range(i + 1, j, 2):
                dark.add(k)
        i = j
    return frozenset(dark)


def rendered_preview_size(gray: np.ndarray) -> tuple[int, int]:
    return (gray.shape[1] + PREVIEW_LEFT_GUTTER + PREVIEW_RIGHT_GUTTER, gray.shape[0])


def _slot_preview_block_label(info: SlotInfo) -> str | None:
    # The dump stores the canonical block number per slot; no number means it is unknown.
    return f"Block {info.block_nr:03d}" if info.block_nr is not None else None


def slot_preview_text(info: SlotInfo) -> tuple[str, tuple[int, int, int]]:
    block_label = _slot_preview_block_label(info)
    selection = info.selection_info

    if info.sync_value in RS_SYNC_LABELS:
        rs_block = f"Block {info.block_nr:03d}" if info.block_nr is not None else RS_SYNC_LABELS[info.sync_value]
        if info.status == "bad":
            return (f"(-) {rs_block}", PREVIEW_BAD_RGB)
        if info.status == "ok":
            if selection is not None and selection.selected:
                return (f"(+) {rs_block}", PREVIEW_OK_RGB)
            return (rs_block, PREVIEW_TEXT_RGB)
        return (f"(N) {RS_SYNC_LABELS[info.sync_value]}", PREVIEW_DIM_RGB)

    if info.status == "bad":
        return (f"(-) {block_label or 'Block'}", PREVIEW_BAD_RGB)

    if block_label is not None:
        if selection is not None and selection.selected:
            return (f"(+) {block_label}", PREVIEW_OK_RGB)
        if info.decoded_block is not None and not info.decoded_block.normalized_header_is_expected:
            return (f"(X) {block_label}", PREVIEW_DIM_RGB)
        return (block_label, PREVIEW_TEXT_RGB)

    label, label_rgb = SYNC_LABELS.get(info.sync_value, SYNC_LABEL_DEFAULT)
    if label != SYNC_LABEL_DEFAULT[0]:
        return (f"(N) {label}", label_rgb)
    return ("(X) Not recognized", PREVIEW_DIM_RGB)


def format_error_frame_label(frame_nr: int, error_entry: dict) -> str:
    parts: list[str] = []
    for key, singular, plural in (
        ("unknown_slots", "Unknown slot", "Unknown slots"),
        ("missing_slots", "missing slot", "missing slots"),
        ("bad_checksum_slots", "bad checksum", "bad checksums"),
        ("out_of_range_slots", "out-of-range slot", "out-of-range slots"),
        ("out_of_order_slots", "out-of-order slot", "out-of-order slots"),
        ("non_data_slots", "non-data slot", "non-data slots"),
        ("empty_slots", "empty slot", "empty slots"),
        ("tracksync_slots", "TRACKSYNC slot", "TRACKSYNC slots"),
    ):
        value = error_entry.get(key)
        if isinstance(value, int) and value > 0:
            parts.append(f"{value} {singular if value == 1 else plural}")

    if not parts:
        total_errors = error_entry.get("total_errors")
        if isinstance(total_errors, int) and total_errors > 0:
            parts.append(f"{total_errors} errors")
        else:
            parts.append("errors")

    return f"Frame {frame_nr}: " + ", ".join(parts)


# ── Frame renderer ────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class RenderFrameOptions:
    gray: np.ndarray
    bbox: tuple[int, int, int, int] | None
    slot_infos: list[SlotInfo]
    show_slots: bool
    canvas_w: int
    canvas_h: int
    tab_mode: str = "raw"
    zoom: float = 1.0
    pan_sx: float | None = None
    pan_sy: float | None = None
    sample_effort: int = 1
    anchor_xs: tuple[int, int, int, int] | None = None
    overlay_anchor_xs: tuple[int, ...] | None = None
    hovered_slot: int | None = None
    selected_slot: int | None = None
    rs_frame_mode: bool = False
    # Bitplane row ranges [start, end) of the RS TOP/MID/BOTTOM sections, from the dump geometry.
    rs_section_rows: tuple[tuple[int, int], ...] | None = None
    show_lines: bool = True


def _render_frame_base(
    options: RenderFrameOptions,
) -> tuple[Image.Image, Image.Image, ImageDraw.ImageDraw, ImageFont.ImageFont]:
    show_mask = options.tab_mode in ("mask", "sample")
    arr = np.where(_gray_to_mask(options.gray), np.uint8(255), np.uint8(0)) if show_mask else options.gray
    base = Image.fromarray(arr, mode="L").convert("RGB")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    return base, overlay, ImageDraw.Draw(overlay), load_font(10)


def _draw_render_anchor_lines(
    options: RenderFrameOptions,
    *,
    base: Image.Image,
    draw: ImageDraw.ImageDraw,
) -> None:
    if not options.show_lines:
        return
    display_anchor_xs = options.overlay_anchor_xs if options.overlay_anchor_xs is not None else options.anchor_xs
    if display_anchor_xs is None:
        return
    for anchor_x in display_anchor_xs:
        if 0 <= anchor_x < base.size[0]:
            draw.line([(anchor_x, 0), (anchor_x, base.size[1] - 1)], fill=ANCHOR_RGBA, width=1)


def _draw_render_slot_overlay(
    options: RenderFrameOptions,
    *,
    draw: ImageDraw.ImageDraw,
    font: ImageFont.ImageFont,
) -> None:
    if not options.show_slots or options.bbox is None:
        return
    if options.rs_frame_mode:
        _draw_render_rs_slots(options, draw=draw)
        return
    _draw_render_standard_slots(options, draw=draw, font=font)


def _rs_section_rows(options: RenderFrameOptions) -> tuple[tuple[int, int], ...]:
    if options.rs_section_rows is not None:
        return options.rs_section_rows
    return default_rs_section_rows()


def _draw_render_rs_slots(options: RenderFrameOptions, *, draw: ImageDraw.ImageDraw) -> None:
    left, top, right, bottom = options.bbox
    scale_y = (bottom - top) / constants.FRAME_HEIGHT
    for sec_idx, (sec_start, sec_end) in enumerate(_rs_section_rows(options)):
        sy = int(top + 1 + sec_start * scale_y)
        ey = int(top + 1 + sec_end * scale_y)
        sy = max(top, min(bottom - 1, sy))
        ey = max(sy + 1, min(bottom, ey))
        info = options.slot_infos[sec_idx] if sec_idx < len(options.slot_infos) else None
        if info is not None:
            if info.status == "ok":
                draw.rectangle((left, sy, right - 1, ey - 1), fill=SLOT_OK_RGBA)
            elif info.status == "bad":
                draw.rectangle((left, sy, right - 1, ey - 1), fill=SLOT_BAD_RGBA)
        draw.line([(left, sy), (right - 1, sy)], fill=SLOT_GRID_RGBA, width=1)
    for byte_boundary in (15, 30):
        px = left + 1 + byte_boundary * 16
        if left <= px < right:
            draw.line([(px, top), (px, bottom - 1)], fill=(180, 160, 220, 160), width=1)


def _draw_render_standard_slots(
    options: RenderFrameOptions,
    *,
    draw: ImageDraw.ImageDraw,
    font: ImageFont.ImageFont,
) -> None:
    left, top, right, bottom = options.bbox
    scale_y = (bottom - top) / constants.FRAME_HEIGHT
    dark = build_dark_slots(options.slot_infos)
    for idx in range(constants.BLOCKS_PER_FRAME):
        sy = int(round(top + idx * BLOCK_HEIGHT * scale_y))
        ey = int(round(top + (idx + 1) * BLOCK_HEIGHT * scale_y))
        draw.line([(left, sy), (right - 1, sy)], fill=SLOT_GRID_RGBA, width=1)
        if idx < len(options.slot_infos):
            _draw_render_standard_slot_row(
                options,
                draw=draw,
                font=font,
                idx=idx,
                sy=sy,
                ey=ey,
                darker=idx in dark,
                left=left,
                right=right,
            )


def _draw_render_standard_slot_row(
    options: RenderFrameOptions,
    *,
    draw: ImageDraw.ImageDraw,
    font: ImageFont.ImageFont,
    idx: int,
    sy: int,
    ey: int,
    darker: bool,
    left: int,
    right: int,
) -> None:
    info = options.slot_infos[idx]
    fill = _render_standard_slot_fill(info, darker=darker)
    if fill:
        draw.rectangle((left, sy, right - 1, ey - 1), fill=fill)
    if options.hovered_slot == idx:
        draw.rectangle((left, sy, right - 1, ey - 1), fill=SLOT_HOVER_RGBA, outline=SLOT_HOVER_LINE, width=1)
    _draw_slot_index_label(draw, font=font, idx=idx, sy=sy, ey=ey, left=left)


def _render_standard_slot_fill(info: SlotInfo, *, darker: bool):
    if info.status == "ok":
        if info.decoded_block is not None and info.decoded_block.repair_actions:
            return SLOT_REPAIRED_DARK_RGBA if darker else SLOT_REPAIRED_RGBA
        return SLOT_OK_DARK_RGBA if darker else SLOT_OK_RGBA
    if info.status == "bad":
        return SLOT_BAD_DARK_RGBA if darker else SLOT_BAD_RGBA
    return SYNC_FILL_RGBA.get(info.sync_value)


def _draw_slot_index_label(
    draw: ImageDraw.ImageDraw,
    *,
    font: ImageFont.ImageFont,
    idx: int,
    sy: int,
    ey: int,
    left: int,
) -> None:
    sl_text = f"{idx:02d}"
    try:
        nb = draw.textbbox((0, 0), sl_text, font=font)
        nw, nh = nb[2] - nb[0], nb[3] - nb[1]
    except Exception:
        nw, nh = 14, 9
    ty_text = sy + max(0, (ey - sy - nh) // 2)
    lx_slot = max(0, left - nw - 6)
    draw.rectangle((lx_slot - 1, ty_text - 1, lx_slot + nw + 3, ty_text + nh + 1), fill=(0, 0, 0, 130))
    draw.text((lx_slot + 1, ty_text), sl_text, font=font, fill=(210, 210, 210, 220))


def _apply_sample_overlay(options: RenderFrameOptions, result: Image.Image) -> Image.Image:
    if options.tab_mode != "sample" or options.bbox is None:
        return result

    result_arr = np.array(result)
    H_res, W_res = result_arr.shape[:2]
    left_b, top_b, right_b, bottom_b = options.bbox
    column_lefts, column_rights, group_edges = carrier_column_geometry(left_b, right_b, options.anchor_xs)
    column_widths = column_rights - column_lefts
    y_factor_sp = (bottom_b - top_b) / constants.FRAME_HEIGHT
    for column_index in range(1, BYTES_PER_LINE):
        x_line = int(round(column_lefts[column_index]))
        if 0 <= x_line < W_res:
            result_arr[top_b:bottom_b, x_line : x_line + 1] = [96, 96, 96]
    for x_edge in group_edges[1:-1]:
        x_line = int(round(x_edge))
        left_line = max(left_b, x_line - 1)
        right_line = min(right_b, x_line + 1)
        if left_line < right_line:
            result_arr[top_b:bottom_b, left_line:right_line] = [196, 196, 196]
    for x_rel, y_rel in logical_pixel_sample_points(options.sample_effort):
        x_cols = np.clip(np.floor(column_lefts + column_widths * x_rel).astype(np.int32), 0, W_res - 1)
        y_rows = np.clip(
            np.floor(top_b + (np.arange(constants.FRAME_HEIGHT) + y_rel) * y_factor_sp).astype(np.int32),
            0,
            H_res - 1,
        )
        result_arr[np.ix_(y_rows, x_cols)] = SAMPLE_POINT_RGB
    return Image.fromarray(result_arr)


def _build_preview_panel(
    options: RenderFrameOptions,
    *,
    result: Image.Image,
    font: ImageFont.ImageFont,
) -> Image.Image:
    source_width, image_height = result.size
    panelled = Image.new(
        "RGB",
        (source_width + PREVIEW_LEFT_GUTTER + PREVIEW_RIGHT_GUTTER, image_height),
        PREVIEW_BG_RGB,
    )
    panelled.paste(result, (PREVIEW_LEFT_GUTTER, 0))
    panel_draw = ImageDraw.Draw(panelled)
    _draw_preview_bbox_lines(options, panelled=panelled, panel_draw=panel_draw, font=font, image_height=image_height)
    panelled = _draw_preview_slot_panel(
        options,
        panelled=panelled,
        panel_draw=panel_draw,
        font=font,
        image_height=image_height,
    )
    return panelled


def _draw_preview_bbox_lines(
    options: RenderFrameOptions,
    *,
    panelled: Image.Image,
    panel_draw: ImageDraw.ImageDraw,
    font: ImageFont.ImageFont,
    image_height: int,
) -> None:
    if not options.show_lines or options.bbox is None:
        return
    _, top, _, bottom = options.bbox
    y_top = min(max(top, 0), image_height - 1)
    y_bottom = min(max(bottom - 1, 0), image_height - 1)
    panel_draw.line([(0, y_top), (panelled.size[0] - 1, y_top)], fill=BBOX_TOP_RGBA[:3], width=1)
    panel_draw.line([(0, y_bottom), (panelled.size[0] - 1, y_bottom)], fill=BBOX_BOTTOM_RGBA[:3], width=1)
    _draw_preview_bbox_label(
        panel_draw,
        font=font,
        label=f"y0={top}",
        y=y_top,
        image_height=image_height,
        fill=BBOX_TOP_RGBA[:3],
        above=True,
    )
    _draw_preview_bbox_label(
        panel_draw,
        font=font,
        label=f"y1={bottom - 1}",
        y=y_bottom,
        image_height=image_height,
        fill=BBOX_BOTTOM_RGBA[:3],
        above=False,
    )


def _draw_preview_bbox_label(
    panel_draw: ImageDraw.ImageDraw,
    *,
    font: ImageFont.ImageFont,
    label: str,
    y: int,
    image_height: int,
    fill: tuple[int, int, int],
    above: bool,
) -> None:
    try:
        text_box = panel_draw.textbbox((0, 0), label, font=font)
        text_width = text_box[2] - text_box[0]
        text_height = text_box[3] - text_box[1]
    except Exception:
        text_width, text_height = 40, 9
    text_y = min(
        max(y - text_height - 2 if above else y + 2, 0),
        max(0, image_height - text_height - 1),
    )
    panel_draw.rectangle((1, text_y, 1 + text_width + 4, text_y + text_height + 2), fill=(0, 0, 0))
    panel_draw.text((3, text_y + 1), label, font=font, fill=fill)


def _draw_preview_slot_panel(
    options: RenderFrameOptions,
    *,
    panelled: Image.Image,
    panel_draw: ImageDraw.ImageDraw,
    font: ImageFont.ImageFont,
    image_height: int,
) -> Image.Image:
    if not options.show_slots or options.bbox is None:
        return panelled
    left, top, _right, bottom = options.bbox
    _ = left
    source_width = panelled.size[0] - PREVIEW_LEFT_GUTTER - PREVIEW_RIGHT_GUTTER
    scale_y = (bottom - top) / constants.FRAME_HEIGHT
    panel_x0 = PREVIEW_LEFT_GUTTER + source_width
    panel_x1 = panelled.size[0] - 1
    panel_top = min(max(top, 0), image_height - 1)
    panel_bottom = min(max(bottom - 1, panel_top), image_height - 1)
    panel_draw.rectangle((panel_x0, panel_top, panel_x1, panel_bottom), fill=PREVIEW_PANEL_RGB)
    panelled, panel_draw = _apply_selected_slot_overlay(
        options,
        panelled=panelled,
        panel_draw=panel_draw,
        scale_y=scale_y,
        image_height=image_height,
    )
    if options.rs_frame_mode:
        _draw_preview_rs_slots(
            options,
            panel_draw=panel_draw,
            font=font,
            panel_x0=panel_x0,
            panel_x1=panel_x1,
            top=top,
            scale_y=scale_y,
            image_height=image_height,
        )
    else:
        _draw_preview_standard_slots(
            options,
            panel_draw=panel_draw,
            font=font,
            panel_x0=panel_x0,
            panel_x1=panel_x1,
            top=top,
            scale_y=scale_y,
        )
    panel_draw.line([(panel_x0, panel_bottom), (panel_x1, panel_bottom)], fill=PREVIEW_PANEL_LINE, width=1)
    return panelled


def _apply_selected_slot_overlay(
    options: RenderFrameOptions,
    *,
    panelled: Image.Image,
    panel_draw: ImageDraw.ImageDraw,
    scale_y: float,
    image_height: int,
) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    if options.selected_slot is None or options.bbox is None:
        return panelled, panel_draw
    _left, top, _right, _bottom = options.bbox
    selected_span = _selected_slot_span(options, top=top, scale_y=scale_y)
    if selected_span is None:
        return panelled, panel_draw
    sy, ey = selected_span
    sy = max(0, min(image_height - 1, sy))
    ey = max(sy + 1, min(image_height, ey))
    selected_overlay = Image.new("RGBA", panelled.size, (0, 0, 0, 0))
    selected_draw = ImageDraw.Draw(selected_overlay)
    selected_draw.rectangle((0, sy, panelled.size[0] - 1, ey - 1), fill=SLOT_SELECTED_RGBA)
    panelled = Image.alpha_composite(panelled.convert("RGBA"), selected_overlay).convert("RGB")
    return panelled, ImageDraw.Draw(panelled)


def _selected_slot_span(
    options: RenderFrameOptions,
    *,
    top: int,
    scale_y: float,
) -> tuple[int, int] | None:
    if options.selected_slot is None:
        return None
    if options.rs_frame_mode:
        selected_range = next(
            (
                (sec_start, sec_end)
                for sec_idx, (sec_start, sec_end) in enumerate(_rs_section_rows(options))
                if options.selected_slot == sec_idx
            ),
            None,
        )
        if selected_range is None:
            return None
        sec_start, sec_end = selected_range
        return int(top + 1 + sec_start * scale_y), int(top + 1 + sec_end * scale_y)
    if 0 <= options.selected_slot < constants.BLOCKS_PER_FRAME:
        return (
            int(round(top + options.selected_slot * BLOCK_HEIGHT * scale_y)),
            int(round(top + (options.selected_slot + 1) * BLOCK_HEIGHT * scale_y)),
        )
    return None


def _draw_preview_rs_slots(
    options: RenderFrameOptions,
    *,
    panel_draw: ImageDraw.ImageDraw,
    font: ImageFont.ImageFont,
    panel_x0: int,
    panel_x1: int,
    top: int,
    scale_y: float,
    image_height: int,
) -> None:
    for sec_idx, (sec_start, sec_end) in enumerate(_rs_section_rows(options)):
        sy = max(0, min(image_height - 1, int(top + 1 + sec_start * scale_y)))
        ey = max(sy + 1, min(image_height, int(top + 1 + sec_end * scale_y)))
        _draw_preview_slot_row(
            options,
            panel_draw=panel_draw,
            font=font,
            panel_x0=panel_x0,
            panel_x1=panel_x1,
            sy=sy,
            ey=ey,
            slot_idx=sec_idx,
        )


def _draw_preview_standard_slots(
    options: RenderFrameOptions,
    *,
    panel_draw: ImageDraw.ImageDraw,
    font: ImageFont.ImageFont,
    panel_x0: int,
    panel_x1: int,
    top: int,
    scale_y: float,
) -> None:
    for idx in range(constants.BLOCKS_PER_FRAME):
        sy = int(round(top + idx * BLOCK_HEIGHT * scale_y))
        ey = int(round(top + (idx + 1) * BLOCK_HEIGHT * scale_y))
        _draw_preview_slot_row(
            options,
            panel_draw=panel_draw,
            font=font,
            panel_x0=panel_x0,
            panel_x1=panel_x1,
            sy=sy,
            ey=ey,
            slot_idx=idx,
        )


def _draw_preview_slot_row(
    options: RenderFrameOptions,
    *,
    panel_draw: ImageDraw.ImageDraw,
    font: ImageFont.ImageFont,
    panel_x0: int,
    panel_x1: int,
    sy: int,
    ey: int,
    slot_idx: int,
) -> None:
    panel_draw.line([(panel_x0, sy), (panel_x1, sy)], fill=PREVIEW_PANEL_LINE, width=1)
    if options.hovered_slot == slot_idx:
        panel_draw.rectangle(
            (panel_x0, sy, panel_x1, ey - 1),
            fill=SLOT_HOVER_RGBA[:3],
            outline=SLOT_HOVER_LINE[:3],
            width=1,
        )
    if slot_idx >= len(options.slot_infos):
        return
    s_text, s_rgb = slot_preview_text(options.slot_infos[slot_idx])
    text_y = sy + max(0, (ey - sy - 9) // 2)
    panel_draw.text((panel_x0 + 8, text_y), s_text, font=font, fill=s_rgb)


def _resize_render_frame(options: RenderFrameOptions, result: Image.Image) -> Image.Image:
    width, height = result.size
    if width == 0 or height == 0:
        return result
    fit_scale = min(options.canvas_w / width, options.canvas_h / height)
    effective = fit_scale * max(1.0, options.zoom)
    if options.zoom <= 1.0001:
        nw = max(1, int(width * effective))
        nh = max(1, int(height * effective))
        resampling = Image.Resampling.LANCZOS if effective < 0.99 else Image.Resampling.NEAREST
        return result.resize((nw, nh), resampling)
    return _crop_zoomed_render(
        result,
        canvas_w=options.canvas_w,
        canvas_h=options.canvas_h,
        effective=effective,
        pan_sx=options.pan_sx,
        pan_sy=options.pan_sy,
    )


def _crop_zoomed_render(
    result: Image.Image,
    *,
    canvas_w: int,
    canvas_h: int,
    effective: float,
    pan_sx: float | None,
    pan_sy: float | None,
) -> Image.Image:
    width, height = result.size
    scaled = result.resize(
        (max(1, int(width * effective)), max(1, int(height * effective))),
        Image.Resampling.NEAREST,
    )
    scaled_width, scaled_height = scaled.size
    cx = int((pan_sx if pan_sx is not None else width / 2) * effective)
    cy = int((pan_sy if pan_sy is not None else height / 2) * effective)
    x0 = max(0, cx - canvas_w // 2)
    y0 = max(0, cy - canvas_h // 2)
    x1 = min(scaled_width, x0 + canvas_w)
    y1 = min(scaled_height, y0 + canvas_h)
    if x1 - x0 < canvas_w and x0 > 0:
        x0 = max(0, x1 - canvas_w)
    if y1 - y0 < canvas_h and y0 > 0:
        y0 = max(0, y1 - canvas_h)
    return scaled.crop((x0, y0, x1, y1))


def render_frame(options: RenderFrameOptions) -> Image.Image:
    base, overlay, draw, font = _render_frame_base(options)
    _draw_render_anchor_lines(options, base=base, draw=draw)
    _draw_render_slot_overlay(options, draw=draw, font=font)
    result = Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")
    result = _apply_sample_overlay(options, result)
    result = _build_preview_panel(options, result=result, font=font)
    return _resize_render_frame(options, result)
