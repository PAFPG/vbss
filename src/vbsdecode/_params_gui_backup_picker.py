"""Modal dialog of the ``--wizard`` wizard that selects ``--restore-backup`` numbers from a backup index."""

from __future__ import annotations

import tkinter as tk
from collections.abc import Iterable, Sequence
from tkinter import ttk

from ._backup_index import _backup_index_row_is_incomplete_restore_candidate, _BackupIndexRow

_COLUMNS = (
    ("#", 44, 0, "w"),
    ("Label", 240, 3, "w"),
    ("Bad sectors", 90, 0, "e"),
    ("ID", 170, 2, "w"),
    ("Frames", 120, 0, "e"),
)


def format_backup_selection(numbers: Iterable[int]) -> str:
    """Compact ``--restore-backup`` value, e.g. ``1-3,5``."""
    ordered = sorted(set(numbers))
    parts: list[str] = []
    index = 0
    while index < len(ordered):
        start = ordered[index]
        while index + 1 < len(ordered) and ordered[index + 1] == ordered[index] + 1:
            index += 1
        end = ordered[index]
        parts.append(str(start) if start == end else f"{start}-{end}")
        index += 1
    return ",".join(parts)


def _row_has_frames(row: _BackupIndexRow) -> bool:
    return row.start_frame is not None and row.end_frame is not None


def _bad_sectors_text(row: _BackupIndexRow) -> str:
    if row.bad_sectors is None:
        return "unknown"
    return "none" if row.bad_sectors == 0 else str(row.bad_sectors)


def _frames_text(row: _BackupIndexRow) -> str:
    if not _row_has_frames(row):
        return "no frame range"
    return f"{row.start_frame}–{row.end_frame}"


class _BackupPickerDialog:
    def __init__(
        self,
        parent: tk.Misc,
        rows: Sequence[_BackupIndexRow],
        selected: Iterable[int],
        source_text: str,
    ) -> None:
        self._rows = {row.backup_number: row for row in rows}
        selected_numbers = set(selected)
        self._result: list[int] | None = None
        self._window = tk.Toplevel(parent)
        self._window.withdraw()
        self._window.title("Select backups to restore")
        self._window.transient(parent.winfo_toplevel())
        self._window.minsize(680, 360)
        self._build(source_text)
        self._set_checked(selected_numbers)
        self._refresh()
        self._place(parent)
        self._window.deiconify()
        self._window.grab_set()
        self._list.focus_set()

    def run(self) -> list[int] | None:
        self._window.wait_window()
        return self._result

    def _build(self, source_text: str) -> None:
        outer = ttk.Frame(self._window, padding=(14, 12, 14, 12))
        outer.pack(fill="both", expand=True)
        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(1, weight=1)

        ttk.Label(outer, text=source_text, style="Subtitle.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 8))

        table = ttk.Frame(outer)
        table.grid(row=1, column=0, sticky="nsew")
        table.columnconfigure(0, weight=1)
        table.rowconfigure(0, weight=1)
        columns = tuple(heading for heading, *_rest in _COLUMNS)
        self._list = ttk.Treeview(table, columns=columns, show="headings", selectmode="extended")
        self._list.grid(row=0, column=0, sticky="nsew")
        for heading, width, weight, anchor in _COLUMNS:
            self._list.heading(heading, text=heading, anchor=anchor)
            self._list.column(heading, width=width, minwidth=width, stretch=bool(weight), anchor=anchor)
        vertical = ttk.Scrollbar(table, orient="vertical", command=self._list.yview)
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal = ttk.Scrollbar(table, orient="horizontal", command=self._list.xview)
        horizontal.grid(row=1, column=0, sticky="ew")
        self._list.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        self._list.tag_configure("unavailable", foreground="gray")
        for number, row in self._rows.items():
            self._list.insert(
                "",
                "end",
                iid=str(number),
                values=(f"{number:03d}", row.label, _bad_sectors_text(row), row.identification, _frames_text(row)),
                tags=() if _row_has_frames(row) else ("unavailable",),
            )
        self._list.bind("<<TreeviewSelect>>", lambda _event: self._refresh())

        buttons = ttk.Frame(outer)
        buttons.grid(row=2, column=0, sticky="ew", pady=(10, 0))
        ttk.Button(buttons, text="All", command=lambda: self._set_checked(self._rows)).pack(side="left")
        ttk.Button(buttons, text="None", command=lambda: self._set_checked(())).pack(side="left", padx=(6, 0))
        ttk.Button(buttons, text="Incomplete only", command=self._check_incomplete).pack(side="left", padx=(6, 0))
        ttk.Button(buttons, text="OK", command=self._accept, default="active").pack(side="right")
        ttk.Button(buttons, text="Cancel", command=self._cancel).pack(side="right", padx=(0, 8))
        self._count = ttk.Label(buttons, text="", style="Hint.TLabel")
        self._count.pack(side="right", padx=(0, 16))

        self._window.protocol("WM_DELETE_WINDOW", self._cancel)
        self._window.bind("<Escape>", lambda _event: self._cancel())
        self._window.bind("<Return>", lambda _event: self._accept())
        self._window.bind("<Control-a>", lambda _event: self._set_checked(self._rows))

    def _refresh(self) -> None:
        unavailable = [item for item in self._list.selection() if not _row_has_frames(self._rows[int(item)])]
        if unavailable:
            self._list.selection_remove(unavailable)
        checked = len(self._list.selection())
        self._count.configure(text=f"{checked} of {len(self._rows)} selected")

    def _set_checked(self, numbers: Iterable[int]) -> str:
        wanted = set(numbers)
        self._list.selection_set(
            [str(number) for number, row in self._rows.items() if number in wanted and _row_has_frames(row)]
        )
        self._refresh()
        return "break"

    def _check_incomplete(self) -> None:
        self._set_checked(
            number for number, row in self._rows.items() if _backup_index_row_is_incomplete_restore_candidate(row)
        )

    def _place(self, parent: tk.Misc) -> None:
        self._window.update_idletasks()
        toplevel = parent.winfo_toplevel()
        width = max(self._window.winfo_reqwidth(), 860)
        height = min(max(self._window.winfo_reqheight(), 440), toplevel.winfo_screenheight() - 120)
        x = toplevel.winfo_rootx() + max(0, (toplevel.winfo_width() - width) // 2)
        y = toplevel.winfo_rooty() + max(0, (toplevel.winfo_height() - height) // 3)
        self._window.geometry(f"{width}x{height}+{x}+{y}")

    def _accept(self) -> None:
        self._result = sorted(int(item) for item in self._list.selection() if _row_has_frames(self._rows[int(item)]))
        self._window.destroy()

    def _cancel(self) -> None:
        self._result = None
        self._window.destroy()


def pick_backups(
    parent: tk.Misc,
    rows: Sequence[_BackupIndexRow],
    selected: Iterable[int],
    source_text: str,
) -> list[int] | None:
    """Show the modal backup list; return the checked backup numbers or None on cancel."""
    return _BackupPickerDialog(parent, rows, selected, source_text).run()
