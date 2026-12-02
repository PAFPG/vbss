"""Shared tkinter widgets of the ``--wizard`` wizard."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk


class _ScrollableFrame(ttk.Frame):
    """Vertically scrollable container; put child widgets into ``body``."""

    def __init__(self, master: tk.Misc, *, padding: tuple[int, int, int, int] = (16, 12, 16, 12)) -> None:
        super().__init__(master)
        self._canvas = tk.Canvas(self, borderwidth=0, highlightthickness=0)
        self._scrollbar = ttk.Scrollbar(self, orient="vertical", command=self._canvas.yview)
        self.body = ttk.Frame(self._canvas, padding=padding)
        self.body.bind("<Configure>", self._sync_scroll_region)
        self._canvas_window = self._canvas.create_window((0, 0), window=self.body, anchor="nw")
        self._canvas.configure(yscrollcommand=self._scrollbar.set)
        self._canvas.bind("<Configure>", self._sync_width)
        self._canvas.pack(side="left", fill="both", expand=True)
        self._scrollbar.pack(side="right", fill="y")

    def scrollbar_width(self) -> int:
        return self._scrollbar.winfo_reqwidth()

    def set_background(self, color: str) -> None:
        self._canvas.configure(background=color)

    def _sync_scroll_region(self, _event: tk.Event) -> None:
        self._canvas.configure(scrollregion=self._canvas.bbox("all"))

    def _sync_width(self, event: tk.Event) -> None:
        self._canvas.itemconfigure(self._canvas_window, width=event.width)

    def scroll(self, delta: int) -> None:
        if delta and self.body.winfo_reqheight() > self._canvas.winfo_height():
            self._canvas.yview_scroll(-1 if delta > 0 else 1, "units")
