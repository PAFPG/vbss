"""Shared look of the tkinter GUIs (``--wizard`` wizard and ``--inspect`` inspector).

One ttk theme, one font set, one colour palette, and one tooltip implementation, so both windows look alike.
"""

from __future__ import annotations

import tkinter as tk
from dataclasses import dataclass
from tkinter import font as tkfont
from tkinter import ttk

ACCENT_COLOR = "#0a5ea8"
MUTED_COLOR = "#6b6b6b"
SECTION_COLOR = "#303030"
TEXT_BACKGROUND = "#ffffff"
TEXT_FOREGROUND = "#1f1f1f"
OK_COLOR = "#1a7f37"
BAD_COLOR = "#c42b1c"
WARN_COLOR = "#9a6700"
TOOLTIP_BACKGROUND = "#ffffff"
TOOLTIP_BORDER = "#8a8a8a"
TOOLTIP_FOREGROUND = "#1f1f1f"

# Foreground colours of text tags in read-only detail panes (white background).
DETAIL_TAG_COLORS: dict[str, str] = {
    "hdr": SECTION_COLOR,
    "info": "#0b5394",
    "meta": MUTED_COLOR,
    "sync": "#7b2cbf",
    "checksum": "#b0306e",
    "blocknr": "#0a5ea8",
    "payload": TEXT_FOREGROUND,
    "payload-label": WARN_COLOR,
    "ok": OK_COLOR,
    "bad": BAD_COLOR,
    "none": "#9a9a9a",
}


def ui_font(name: str = "TkDefaultFont", **overrides: object) -> tkfont.Font:
    font = tkfont.nametofont(name).copy()
    font.configure(**overrides)
    return font


@dataclass(frozen=True)
class GuiTheme:
    background: str
    title: tkfont.Font
    bold: tkfont.Font
    mono: tkfont.Font
    mono_bold: tkfont.Font


def apply_theme(root: tk.Misc) -> GuiTheme:
    """Select the native ttk theme and register the named styles used by both GUIs."""
    style = ttk.Style(root)
    for theme in ("vista", "clam"):
        if theme in style.theme_names():
            style.theme_use(theme)
            break
    background = style.lookup("TFrame", "background") or root.cget("background")
    bold = ui_font(weight="bold")
    mono = ui_font("TkFixedFont")
    gui_theme = GuiTheme(
        background=background,
        title=ui_font(size=14, weight="bold"),
        bold=bold,
        mono=mono,
        mono_bold=ui_font("TkFixedFont", weight="bold"),
    )
    style.configure("Title.TLabel", font=gui_theme.title)
    style.configure("Subtitle.TLabel", foreground=MUTED_COLOR)
    style.configure("Hint.TLabel", foreground=MUTED_COLOR)
    style.configure("Description.TLabel", foreground=MUTED_COLOR)
    style.configure("Section.TLabel", foreground=SECTION_COLOR, font=bold)
    style.configure("Status.TLabel", foreground=ACCENT_COLOR)
    style.configure("Value.TLabel", foreground=TEXT_FOREGROUND)
    style.configure("Ok.TLabel", foreground=OK_COLOR, font=bold)
    style.configure("Bad.TLabel", foreground=BAD_COLOR, font=bold)
    style.configure("Active.TLabel", foreground=ACCENT_COLOR, font=bold)
    style.configure("Active.TCheckbutton", foreground=ACCENT_COLOR, font=bold)
    style.configure("Ok.TRadiobutton", foreground=OK_COLOR)
    style.configure("Bad.TRadiobutton", foreground=BAD_COLOR)
    style.configure("Repaired.TRadiobutton", foreground=ACCENT_COLOR)
    style.configure("TNotebook.Tab", padding=(10, 5))
    style.configure("Primary.TButton", font=bold)
    style.configure("Toolbutton", padding=(10, 3))
    return gui_theme


def configure_detail_tags(widget: tk.Text, theme: GuiTheme) -> None:
    for tag, color in DETAIL_TAG_COLORS.items():
        widget.tag_configure(tag, foreground=color)
    widget.tag_configure("hdr", font=theme.bold)


def _pack_legend_rows(inner: tk.Frame, legend: tuple[tuple[str, str, str], ...]) -> None:
    """Rows of ``(swatch colour, marker text, description)`` under the tooltip body.

    A row without swatch and marker is a section heading; an all-empty row starts the next column.
    """
    columns = tk.Frame(inner, background=TOOLTIP_BACKGROUND)
    columns.pack(anchor="w", pady=(3, 0))
    rows = tk.Frame(columns, background=TOOLTIP_BACKGROUND)
    rows.pack(side=tk.LEFT, anchor="n")
    heading_font = ui_font(weight="bold")
    marker_font = ui_font("TkFixedFont", weight="bold")
    row = 0
    for color, marker, text in legend:
        if not (color or marker or text):
            rows = tk.Frame(columns, background=TOOLTIP_BACKGROUND)
            rows.pack(side=tk.LEFT, anchor="n", padx=(24, 0))
            row = 0
            continue
        row += 1
        if not color and not marker:
            tk.Label(rows, text=text, background=TOOLTIP_BACKGROUND, foreground=SECTION_COLOR, font=heading_font).grid(
                row=row, column=0, columnspan=3, sticky="w", pady=(6 if row > 1 else 0, 1)
            )
            continue
        if color:
            swatch = tk.Frame(rows, background=color, width=22, height=12)
            swatch.configure(highlightthickness=1, highlightbackground=TOOLTIP_BORDER)
            swatch.grid(row=row, column=0, sticky="w", padx=(0, 6), pady=1)
        tk.Label(
            rows, text=marker, background=TOOLTIP_BACKGROUND, foreground=TOOLTIP_FOREGROUND, font=marker_font
        ).grid(row=row, column=1, sticky="w", padx=(0, 6))
        tk.Label(rows, text=text, background=TOOLTIP_BACKGROUND, foreground=TOOLTIP_FOREGROUND, justify="left").grid(
            row=row, column=2, sticky="w"
        )


def show_tooltip_window(
    master: tk.Misc,
    x: int,
    y: int,
    title: str,
    body: str,
    *,
    wrap: int = 460,
    legend: tuple[tuple[str, str, str], ...] = (),
) -> tk.Toplevel:
    """Borderless tooltip toplevel at screen position ``x``/``y`` (kept on screen)."""
    window = tk.Toplevel(master)
    window.withdraw()
    window.wm_overrideredirect(True)
    border = tk.Frame(window, background=TOOLTIP_BORDER, padx=1, pady=1)
    border.pack()
    inner = tk.Frame(border, background=TOOLTIP_BACKGROUND, padx=10, pady=7)
    inner.pack()
    tk.Label(
        inner,
        text=title,
        background=TOOLTIP_BACKGROUND,
        foreground=ACCENT_COLOR,
        font=ui_font(weight="bold"),
        justify="left",
    ).pack(anchor="w")
    if body:
        tk.Label(
            inner,
            text=body,
            background=TOOLTIP_BACKGROUND,
            foreground=TOOLTIP_FOREGROUND,
            justify="left",
            wraplength=wrap,
        ).pack(anchor="w", pady=(3, 0))
    if legend:
        _pack_legend_rows(inner, legend)
    window.update_idletasks()
    x = max(0, min(x, window.winfo_screenwidth() - window.winfo_reqwidth() - 8))
    if y + window.winfo_reqheight() > window.winfo_screenheight() - 8:
        y = y - window.winfo_reqheight() - 24
    window.wm_geometry(f"+{x}+{max(0, y)}")
    window.attributes("-topmost", True)
    window.deiconify()
    return window


class Tooltip:
    """Hover tooltip with a bold title line, a wrapped description, and optional legend rows."""

    _DELAY_MS = 450

    def __init__(
        self,
        widget: tk.Widget,
        title: str,
        body: str = "",
        *,
        legend: tuple[tuple[str, str, str], ...] = (),
    ) -> None:
        self._widget = widget
        self.title = title
        self.body = body
        self.legend = legend
        self._after_id: str | None = None
        self._window: tk.Toplevel | None = None
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")

    def _schedule(self, _event: tk.Event) -> None:
        self._cancel_pending()
        self._after_id = self._widget.after(self._DELAY_MS, self._show)

    def _cancel_pending(self) -> None:
        if self._after_id is not None:
            self._widget.after_cancel(self._after_id)
            self._after_id = None

    def _show(self) -> None:
        self._after_id = None
        if self._window is not None or not self._widget.winfo_viewable():
            return
        x = self._widget.winfo_rootx() + 12
        y = self._widget.winfo_rooty() + self._widget.winfo_height() + 4
        self._window = show_tooltip_window(self._widget, x, y, self.title, self.body, legend=self.legend)

    def _hide(self, _event: tk.Event | None = None) -> None:
        self._cancel_pending()
        if self._window is not None:
            self._window.destroy()
            self._window = None
