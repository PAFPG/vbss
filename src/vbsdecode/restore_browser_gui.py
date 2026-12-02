from __future__ import annotations

import argparse
import os
import queue
import subprocess
import tempfile
import threading
import time
import tkinter as tk
from dataclasses import replace
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from ._atomic_replace import replace_file
from ._gui_style import Tooltip as _Tooltip
from ._gui_style import apply_theme, show_tooltip_window
from ._output_paths import (
    FFMPEG_UNAVAILABLE_HINT,
    _split_output_path,
    _unique_output_path,
    ffmpeg_copy_available,
    video_frame_range_command,
)
from ._restore_runs import RestoreRun, comparison, matches_filter, progress_text, score_text
from ._run_profiles import load_profiles
from ._summary_formatting import _format_disk_identification_summary
from .png_input import VideoFileSource
from .restore_browser import (
    RestoreBackup,
    RestoreCatalog,
    attention_status,
    decoder_command,
    editable_actions,
    needs_attention,
    settings_argv,
    stop_process,
)
from .runtime_options_gui import format_command_line, select_runtime_options


def _property_rows(values: dict) -> list[tuple[str, str]]:
    if not values:
        return []
    rows = []

    def collect(label: str, value) -> None:
        if isinstance(value, dict) and value:
            for key, child in value.items():
                child_label = {
                    "id": "ID",
                    "adfw": "ADF-W",
                    "tosec": "TOSEC",
                    "md5": "MD5",
                    "crc32": "CRC32",
                }.get(str(key), str(key).replace("_", " ").capitalize())
                collect(f"{label} / {child_label}" if label else child_label, child)
        elif isinstance(value, (list, tuple)) and value:
            if any(isinstance(child, (dict, list, tuple)) for child in value):
                for index, child in enumerate(value, start=1):
                    collect(f"{label} [{index}]", child)
            else:
                rows.append((label, ", ".join(str(child) for child in value)))
        else:
            text = "unknown" if value is None else "Yes" if value is True else "No" if value is False else str(value)
            if isinstance(value, (dict, list, tuple)):
                text = "none"
            rows.append((label, "; ".join(text.splitlines())))

    collect("", values)
    return sorted(rows, key=lambda row: row[0].casefold())


def _full_identification(entry: dict) -> bool:
    identification = entry.get("disk_identification")
    if not isinstance(identification, dict):
        return False
    if identification.get("selected_source") == "tosec":
        return True
    if identification.get("selected_source") != "adfw":
        return False
    ratio = identification.get("selected_similarity_ratio")
    if not isinstance(ratio, (int, float)):
        adfw = identification.get("adfw")
        best = adfw.get("best_match") if isinstance(adfw, dict) else None
        ratio = best.get("similarity_ratio") if isinstance(best, dict) else None
    return type(ratio) in (int, float) and ratio == 1.0


def _clean_unidentified_restore(entry: dict) -> bool:
    identification = entry.get("disk_identification")
    identified = isinstance(identification, dict) and bool(identification.get("selected_source"))
    return (
        not identified
        and entry.get("decoded") is True
        and not entry.get("interrupted")
        and all(type(entry.get(key)) is int and entry[key] == 0 for key in ("bad_sectors", "missing_sectors"))
        and score_text(entry) in ("100%", "100.0%", "100.00%")
        and (not isinstance(entry.get("file_backup"), dict) or not needs_attention(entry))
    )


class _BackupRowTooltip(_Tooltip):
    def __init__(self, widget: ttk.Treeview, catalog: RestoreCatalog, run: RestoreRun | None = None) -> None:
        super().__init__(widget, "Sector status")
        self._catalog = catalog
        self._run = run
        self._row = ""
        self._position = (0, 0)
        widget.bind("<Motion>", self._motion, add="+")
        widget.bind("<MouseWheel>", self._hide, add="+")
        widget.bind("<Configure>", self._hide, add="+")

    def _motion(self, event) -> None:
        row = self._widget.identify_row(event.y)
        self._position = (event.x_root + 16, event.y_root + 20)
        if row != self._row:
            self._hide()
            self._row = row
        backup = next((item for item in self._catalog.backups if str(item.number) == row), None)
        if backup is None:
            self._hide()
            self.body = ""
            return
        self.title = f"Backup {backup.number:03d} - Sector status"
        entry = self._run.results.get(backup.number, backup.entry) if self._run else backup.entry
        self.body = RestoreBrowser._backup_tooltip(entry)
        if self._run:
            if backup.number in self._run.results:
                self.body += "\n\n" + comparison(backup.entry, entry)[1]
            elif backup.number in self._run.errors:
                self.body = self._run.errors[backup.number]
            elif backup.number in self._run.selected:
                self.body = f"Run: {self._run.state}; no completed result."
            else:
                self.body = "Not selected for this run."
        if self._window is None and self._after_id is None:
            self._schedule(event)

    def _show(self) -> None:
        self._after_id = None
        if not self.body or not self._row or self._window is not None or not self._widget.winfo_viewable():
            return
        self._window = show_tooltip_window(self._widget, *self._position, self.title, self.body)


class _ParameterRowTooltip(_Tooltip):
    def __init__(self, widget: ttk.Treeview) -> None:
        super().__init__(widget, "Parameter")
        self._row = ""
        widget.bind("<Motion>", self._motion, add="+")
        widget.bind("<MouseWheel>", self._hide, add="+")
        widget.bind("<Configure>", self._hide, add="+")

    def _motion(self, event) -> None:
        row = self._widget.identify_row(event.y)
        if row == self._row:
            return
        self._hide()
        self._row = row
        if row:
            label, value = self._widget.item(row, "values")
            self.title = label
            self.body = value
            self._schedule(event)


class RestoreBrowser:
    def __init__(self, catalog: RestoreCatalog) -> None:
        self.catalog = catalog
        self.root = tk.Tk()
        self.root.title(f"VBS restore browser - {catalog.directory}")
        self.root.minsize(960, 640)
        self.root.geometry(
            f"{min(1380, self.root.winfo_screenwidth() - 60)}x{min(900, self.root.winfo_screenheight() - 90)}"
        )
        self.theme = apply_theme(self.root)
        self._events: queue.Queue = queue.Queue()
        self._process: subprocess.Popen | None = None
        self._cancelled = threading.Event()
        self._running = False
        self._closing = False
        self._inspectors: list[subprocess.Popen] = []
        self._output_window: tk.Toplevel | None = None
        self._search = tk.StringVar(self.root)
        self._filter = tk.StringVar(self.root, value="All")
        self._table_sorts: dict[ttk.Treeview, tuple[str, bool]] = {}
        self._profile = tk.StringVar(self.root, value="Saved backup settings")
        self._custom_settings: list[str] | None = None
        self._previous_profile = "Saved backup settings"
        self._default_profile = "Saved backup settings"
        self._default_dry_run = False
        self._dry_run = tk.BooleanVar(self.root, value=False)
        self._run_views: dict[str, tuple[RestoreRun | None, ttk.Treeview, _BackupRowTooltip]] = {}
        self._run_serial = 0
        self._pressed_close_page: str | None = None
        self._active_run: RestoreRun | None = None
        self._batch_run: RestoreRun | None = None
        self._started_at = 0.0
        self._completed = 0
        self._mode = tk.StringVar(self.root, value="video" if catalog.payload.get("kind") == "video" else "vbss")
        self._status = tk.StringVar(self.root, value="Ready")
        self._buttons: list[ttk.Button] = []
        self._build()
        self._search.trace_add("write", lambda *_args: self._refresh_rows())
        self._refresh_rows()
        for path in sorted((catalog.directory / "restore-runs").glob("*/run.json")):
            try:
                self._add_run_tab(RestoreRun.load(path), select=False)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self._status.set(f"Cannot load run {path.parent.name}: {exc}")
        self.root.protocol("WM_DELETE_WINDOW", self._close)
        self.root.after(100, self._poll)

    def _build(self) -> None:
        outer = ttk.Frame(self.root, padding=12)
        outer.pack(fill="both", expand=True)
        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(1, weight=3)
        outer.rowconfigure(2, weight=1)
        self._build_toolbar(outer)
        panes = ttk.Panedwindow(outer, orient="horizontal")
        panes.grid(row=1, column=0, sticky="nsew")
        listing = ttk.Frame(panes)
        listing.columnconfigure(0, weight=1)
        listing.rowconfigure(0, weight=1)
        panes.add(listing, weight=3)
        self._run_notebook = ttk.Notebook(listing)
        self._run_notebook.grid(row=0, column=0, sticky="nsew")
        self._run_close_image = tk.PhotoImage(master=self.root, width=12, height=12)
        for offset in range(3, 9):
            self._run_close_image.put("#555555", (offset, offset))
            self._run_close_image.put("#555555", (11 - offset, offset))
        self._run_notebook.bind("<ButtonPress-1>", self._press_run_close)
        self._run_notebook.bind("<ButtonRelease-1>", self._release_run_close)
        default_page = ttk.Frame(self._run_notebook)
        default_page.columnconfigure(0, weight=1)
        default_page.rowconfigure(0, weight=1)
        self._run_notebook.add(default_page, text="Default run")
        self._tree = self._backup_table(default_page)
        self._default_tree = self._tree
        self._run_views[str(default_page)] = (None, self._tree, self._row_tooltip)
        self._run_notebook.bind("<<NotebookTabChanged>>", self._switch_run)
        detail = ttk.Frame(panes, padding=(12, 0, 0, 0))
        detail.columnconfigure(0, weight=1)
        detail.rowconfigure(1, weight=1)
        panes.add(detail, weight=2)
        self._build_detail_panel(detail)
        notebook = ttk.Notebook(outer)
        self._notebook = notebook
        notebook.grid(row=2, column=0, sticky="nsew", pady=(12, 0))
        self._output_page = ttk.Frame(notebook)
        notebook.add(self._output_page, text="Decoder output")
        self._build_output_panel(self._output_page)
        footer = ttk.Frame(outer)
        footer.grid(row=3, column=0, sticky="ew", pady=(8, 0))
        ttk.Label(footer, textvariable=self._status, style="Status.TLabel", width=1).pack(
            side="left",
            fill="x",
            expand=True,
        )
        self._progress = ttk.Progressbar(footer, mode="indeterminate", length=180)
        self._progress.pack(side="right")

    def _build_detail_panel(self, detail: ttk.Frame) -> None:
        header = ttk.Frame(detail)
        header.grid(row=0, sticky="ew")
        ttk.Label(header, text="Selected backup", style="Section.TLabel").pack(side="left")
        self._inspect_button = self._button(header, "Inspect", self._inspect)
        self._inspect_button.pack_configure(side="right")
        self._details = self._property_table(detail, height=5, row=1)
        profile_row = ttk.Frame(detail)
        profile_row.grid(row=2, sticky="ew", pady=6)
        ttk.Label(profile_row, text="Profile").pack(side="left", padx=(0, 8))
        self._profile_picker = ttk.Combobox(
            profile_row,
            textvariable=self._profile,
            state="readonly",
            postcommand=self._reload_profiles,
        )
        self._profile_picker.pack(side="left", fill="x", expand=True)
        self._profile_picker.bind("<<ComboboxSelected>>", lambda _event: self._profile_changed())
        self._reload_profiles()
        self._parameters = self._property_table(detail, height=4, row=3)
        self._parameter_tooltip = _ParameterRowTooltip(self._parameters)
        runs = ttk.Frame(detail)
        runs.grid(row=4, sticky="ew", pady=(8, 0))
        runs.columnconfigure((0, 1), weight=1, uniform="decode-actions")
        video = ttk.Button(runs, text="Decode from video", command=lambda: self._start("video"), padding=(8, 10))
        dump = ttk.Button(runs, text="Decode from VBSS", command=lambda: self._start("vbss"), padding=(8, 10))
        self._run_buttons = (video, dump)
        self._cancel_button = ttk.Button(runs, text="Stop decoding", command=self._cancel, padding=(8, 10))
        self._copy_button = ttk.Button(
            runs,
            text="Copy result to catalog",
            command=self._copy_to_catalog,
            padding=(8, 10),
        )
        for index, button in enumerate((*self._run_buttons, self._cancel_button, self._copy_button)):
            button.grid(row=index // 2, column=index % 2, sticky="ew", padx=2, pady=3)
        self._dry_run_checkbox = ttk.Checkbutton(
            detail,
            text="Dry run (backup is not saved to disk)",
            variable=self._dry_run,
        )
        self._dry_run_checkbox.grid(row=5, sticky="w", pady=(6, 0))

    def _build_toolbar(self, outer: ttk.Frame) -> None:
        toolbar = ttk.Frame(outer)
        toolbar.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        titlebar = ttk.Frame(toolbar)
        titlebar.pack(fill="x")
        ttk.Label(titlebar, text="Restore catalog", style="Title.TLabel").pack(side="left")
        ttk.Label(titlebar, text="Search").pack(side="left", padx=(16, 4))
        ttk.Entry(titlebar, textvariable=self._search, width=20).pack(side="left", fill="x", expand=True)
        self._count = ttk.Label(titlebar)
        self._count.pack(side="right", padx=(12, 0))
        selectionbar = ttk.Frame(toolbar)
        selectionbar.pack(fill="x", pady=(6, 0))
        filters = ttk.Combobox(
            selectionbar,
            textvariable=self._filter,
            state="readonly",
            width=11,
            values=("All", "Attention", "<100%", "MFM bads", "DOS bads"),
        )
        filters.pack(side="left", padx=6)
        filters.bind("<<ComboboxSelected>>", lambda _event: self._refresh_rows())
        ttk.Button(selectionbar, text="Select matching", command=self._select_matching).pack(side="left")
        ttk.Button(selectionbar, text="Select all", command=self._select_all).pack(side="left", padx=6)
        ttk.Button(selectionbar, text="Select none", command=self._select_none).pack(side="left")

    def _build_output_panel(self, parent: tk.Misc) -> None:
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(0, weight=1)
        self._output_frame = ttk.Frame(parent)
        self._output_frame.grid(row=0, column=0, sticky="nsew")
        self._output_frame.columnconfigure(0, weight=1)
        self._output_frame.rowconfigure(1, weight=1)
        toolbar = ttk.Frame(self._output_frame)
        toolbar.grid(row=0, column=0, columnspan=2, sticky="ew", pady=3)
        detached = self._output_window is not None
        self._output_detach_button = ttk.Button(
            toolbar,
            text="Attach" if detached else "Detach",
            command=self._attach_output if detached else self._detach_output,
        )
        self._output_detach_button.pack(side="right", padx=4)
        _Tooltip(
            self._output_detach_button,
            "Attach output" if detached else "Detach output",
            "Return the log to the browser." if detached else "Open the log in a separate resizable window.",
        )
        self._output = self._text(self._output_frame, height=8, terminal=True)
        self._output.configure(wrap="none")
        self._output.grid(row=1, column=0, sticky="nsew")
        self._output_y_scroll = ttk.Scrollbar(self._output_frame, orient="vertical", command=self._output.yview)
        self._output_y_scroll.grid(row=1, column=1, sticky="ns")
        self._output_x_scroll = ttk.Scrollbar(self._output_frame, orient="horizontal", command=self._output.xview)
        self._output_x_scroll.grid(row=2, column=0, sticky="ew")
        self._output.configure(yscrollcommand=self._output_y_scroll.set, xscrollcommand=self._output_x_scroll.set)

    def _move_output(self, parent: tk.Misc) -> None:
        text = self._output.get("1.0", "end-1c")
        vertical, horizontal = self._output.yview()[0], self._output.xview()[0]
        selection = tuple(str(index) for index in self._output.tag_ranges("sel"))
        self._output_frame.destroy()
        self._build_output_panel(parent)
        self._set_text(self._output, text)
        if selection:
            self._output.tag_add("sel", *selection)
        self._output.update_idletasks()
        self._output.yview_moveto(vertical)
        self._output.xview_moveto(horizontal)

    def _detach_output(self) -> None:
        if self._output_window is not None:
            self._output_window.lift()
            return
        window = tk.Toplevel(self.root)
        self._output_window = window
        window.title("VBS decoder output")
        window.geometry("1000x600")
        window.minsize(640, 320)
        window.resizable(True, True)
        window.protocol("WM_DELETE_WINDOW", self._attach_output)
        self._move_output(window)
        self._notebook.grid_remove()
        self._notebook.master.rowconfigure(2, weight=0)

    def _attach_output(self) -> None:
        window = self._output_window
        if window is None:
            return
        self._output_window = None
        self._notebook.grid()
        self._notebook.master.rowconfigure(2, weight=1)
        self._move_output(self._output_page)
        window.destroy()
        self._notebook.select(self._output_page)

    def _show_output(self) -> None:
        if self._output_window is not None:
            self._output_window.lift()
        else:
            self._notebook.select(self._output_page)

    def _append_output(self, text: str) -> None:
        at_bottom = self._output.yview()[1] >= 0.999
        self._output.configure(state="normal")
        self._output.insert("end", text)
        if at_bottom:
            self._output.see("end")
        self._output.configure(state="disabled")

    def _text(self, parent, *, height: int, terminal: bool = False) -> tk.Text:
        return tk.Text(
            parent,
            height=height,
            width=36,
            wrap="word",
            state="disabled",
            font=("Consolas", 10) if terminal else self.theme.mono,
            background="#282c34" if terminal else "#ffffff",
            foreground="#dcdfe4" if terminal else "#1f1f1f",
            selectbackground="#474e5d" if terminal else "#0078d7",
            selectforeground="#dcdfe4" if terminal else "#ffffff",
            insertbackground="#dcdfe4" if terminal else "#1f1f1f",
            relief="solid",
            borderwidth=1,
        )

    @staticmethod
    def _backup_tooltip(entry: dict) -> str:
        text = entry.get("sector_status_tooltip") or "Sector details are unknown."
        count = entry.get("unconfirmed_sectors")
        if type(count) is int and count > 0:
            text += (
                f"\nUnconfirmed: {count}\n"
                "Checksum-valid sectors without independent confirmation; not necessarily bad sectors."
            )
        return text

    def _backup_table(self, parent, run: RestoreRun | None = None) -> ttk.Treeview:
        columns = ("number", "label", "bad", "missing", "unused", "unconfirmed", "id", "score", "comparison")
        table = ttk.Treeview(
            parent,
            columns=columns,
            show="headings",
            selectmode="extended",
            displaycolumns=columns if run else columns[:-1],
        )
        for key, title, width in zip(
            columns,
            ("#", "Backup", "Bad", "Missing", "Unused", "Unconfirmed", "Identification", "Score", "vs Default"),
            (48, 260, 55, 65, 60, 95, 125, 85, 85),
            strict=True,
        ):
            table.heading(key, text=title, command=lambda column=key: self._sort_table(table, column))
            table.column(key, width=width, minwidth=45, stretch=key == "label")
        table.grid(row=0, column=0, sticky="nsew")
        vertical = ttk.Scrollbar(parent, orient="vertical", command=table.yview)
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal = ttk.Scrollbar(parent, orient="horizontal", command=table.xview)
        horizontal.grid(row=1, column=0, sticky="ew")
        table.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        table.tag_configure("bad", foreground="#c42b1c")
        table.tag_configure("unconfirmed", foreground="#9a6700")
        table.tag_configure("match", foreground="#1a7f37", background="#eaf4eb")
        table.tag_configure("disabled", foreground="#8a8a8a", background="#f2f2f2")
        table.tag_configure("failed", foreground="#c42b1c")
        table.bind("<<TreeviewSelect>>", lambda _event: self._selection_changed())
        table.bind(
            "<Double-1>", lambda event: self._settings() if table.identify_region(event.x, event.y) == "cell" else None
        )
        table.bind("<Button-3>", self._context_menu)
        self._row_tooltip = _BackupRowTooltip(table, self.catalog, run)
        return table

    def _sort_table(self, table: ttk.Treeview, column: str) -> None:
        previous, descending = self._table_sorts.get(table, ("", False))
        self._table_sorts[table] = (column, not descending if previous == column else False)
        self._apply_table_sort(table)

    def _apply_table_sort(self, table: ttk.Treeview) -> None:
        if table not in self._table_sorts:
            return
        column, descending = self._table_sorts[table]
        numeric = column in ("number", "bad", "missing", "unused", "unconfirmed", "score")
        known: list[tuple[float | str, str]] = []
        unknown: list[str] = []
        for row in table.get_children():
            value = table.set(row, column)
            if value in ("", "-", "unknown"):
                unknown.append(row)
                continue
            if numeric:
                try:
                    key = float(value.removesuffix("%"))
                except ValueError:
                    unknown.append(row)
                    continue
            else:
                key = value.casefold()
            known.append((key, row))
        ordered = [row for _key, row in sorted(known, key=lambda item: item[0], reverse=descending)]
        for index, row in enumerate([*ordered, *unknown]):
            table.move(row, "", index)

    @staticmethod
    def _property_table(parent, *, height: int, row: int) -> ttk.Treeview:
        frame = ttk.Frame(parent)
        frame.grid(row=row, sticky="nsew", pady=(6, 8))
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)
        table = ttk.Treeview(frame, columns=("label", "value"), show="headings", height=height)
        table.heading("label", text="Label")
        table.heading("value", text="Value")
        table.column("label", width=180, minwidth=100, stretch=False)
        table.column("value", width=360, minwidth=180)
        table.grid(row=0, column=0, sticky="nsew")
        vertical = ttk.Scrollbar(frame, orient="vertical", command=table.yview)
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal = ttk.Scrollbar(frame, orient="horizontal", command=table.xview)
        horizontal.grid(row=1, column=0, sticky="ew")
        table.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        return table

    @staticmethod
    def _set_properties(table: ttk.Treeview, rows: list[tuple[str, str]]) -> None:
        table.delete(*table.get_children())
        for label, value in rows:
            table.insert("", "end", values=(label, value))

    @staticmethod
    def _set_text(widget: tk.Text, text: str) -> None:
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", text)
        widget.configure(state="disabled")

    def _button(self, parent, text: str, command) -> ttk.Button:
        button = ttk.Button(parent, text=text, command=command)
        button.pack(side="left", padx=(0, 6))
        self._buttons.append(button)
        return button

    def _selected(self) -> RestoreBackup | None:
        selection = self._tree.selection()
        backup = next(
            (backup for backup in self.catalog.backups if selection and str(backup.number) == selection[0]), None
        )
        if backup is not None and self._active_run is not None:
            run = self._active_run
            if backup.number not in run.selected:
                return None
            entry = run.results.get(backup.number)
            if entry is not None:
                dump = entry.get("dump_path")
                dump_path = Path(dump) if isinstance(dump, str) else None
                if dump_path is not None and not dump_path.is_absolute():
                    dump_path = run.directory / f"{backup.number:03d}" / dump_path
                return replace(
                    backup,
                    entry=entry,
                    dump_path=dump_path,
                    result_index=run.directory / f"{backup.number:03d}" / "index.json",
                    settings={run.mode: run.settings[backup.number]},
                )
        return backup

    def _reload_profiles(self) -> None:
        try:
            self._profile_values = load_profiles()
        except (OSError, ValueError) as exc:
            self._profile_values = {}
            messagebox.showerror("Cannot load profiles", str(exc), parent=self.root)
        self._profile_picker.configure(
            values=(
                "Saved backup settings",
                *sorted(self._profile_values, key=str.casefold),
                *(("Current Settings (unsaved)",) if self._custom_settings is not None else ()),
                "Custom settings",
            )
        )
        if (
            self._profile.get()
            not in (
                "Saved backup settings",
                "Current Settings (unsaved)",
                "Custom settings",
                *self._profile_values,
            )
            and self._active_run is None
        ):
            self._profile.set("Saved backup settings")

    def _profile_changed(self) -> None:
        if self._profile.get() == "Custom settings":
            self._settings()
        else:
            self._previous_profile = self._profile.get()
            self._selection_changed()

    def _effective_settings(self, backup: RestoreBackup | None, mode: str) -> list[str]:
        name = self._profile.get()
        if name in self._profile_values:
            argv = self._profile_values[name]
        elif name == "Current Settings (unsaved)" and self._custom_settings is not None:
            argv = self._custom_settings
        else:
            argv = backup.settings.get(mode, []) if backup is not None else []
        return self.catalog.normalize_settings(argv, mode)

    def _add_run_tab(self, run: RestoreRun, *, select: bool = True) -> None:
        page = ttk.Frame(self._run_notebook)
        page.columnconfigure(0, weight=1)
        page.rowconfigure(0, weight=1)
        self._run_serial += 1
        self._run_notebook.add(
            page,
            text=f"{run.name} [{self._run_serial}]",
            image=self._run_close_image,
            compound="right",
        )
        table = self._backup_table(page, run)
        self._run_views[str(page)] = (run, table, self._row_tooltip)
        self._populate_table(table, run)
        if select:
            self._run_notebook.select(page)
            self._switch_run()
        else:
            self._row_tooltip = self._run_views[self._run_notebook.select()][2]

    def _run_close_at(self, x: int, y: int) -> str | None:
        notebook = self._run_notebook
        try:
            index = notebook.index(f"@{x},{y}")
        except tk.TclError:
            return None
        page = notebook.tabs()[index]
        view = self._run_views.get(page)
        if view is None or view[0] is None or notebook.identify(x, y) not in ("label", "image"):
            return None
        right = x
        while right < notebook.winfo_width() and notebook.identify(right, y) in ("label", "image"):
            right += 1
        return page if right - x <= self._run_close_image.width() else None

    def _press_run_close(self, event) -> str | None:
        self._pressed_close_page = self._run_close_at(event.x, event.y)
        return "break" if self._pressed_close_page is not None else None

    def _release_run_close(self, event) -> str | None:
        page = self._pressed_close_page
        self._pressed_close_page = None
        if page is None:
            return None
        if self._run_close_at(event.x, event.y) == page:
            self._close_run_tab(page)
        return "break"

    def _close_run_tab(self, page: str) -> bool:
        view = self._run_views.get(page)
        if view is None or view[0] is None:
            return False
        run, table, tooltip = view
        if run is self._batch_run:
            self._status.set("Stop decoding before closing this run.")
            return False
        try:
            run.delete(self.catalog.directory)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Cannot close run", str(exc), parent=self.root)
            return False
        tooltip._hide()
        if self._run_notebook.select() == page:
            default = next(key for key, item in self._run_views.items() if item[0] is None)
            self._run_notebook.select(default)
            self._switch_run()
        self._run_notebook.forget(page)
        del self._run_views[page]
        self._table_sorts.pop(table, None)
        self.root.nametowidget(page).destroy()
        self._status.set(f"Closed run: {run.name}")
        return True

    def _switch_run(self, _event=None) -> None:
        view = self._run_views.get(self._run_notebook.select())
        if view is None:
            return
        self._row_tooltip._hide()
        if self._active_run is None:
            self._default_profile = self._profile.get()
            self._default_dry_run = self._dry_run.get()
        self._active_run, self._tree, self._row_tooltip = view
        if self._active_run is not None:
            self._mode.set(self._active_run.mode)
            self._profile.set(self._active_run.profile_name or self._active_run.name)
            self._dry_run.set(self._active_run.dry_run)
        else:
            self._profile.set(self._default_profile)
            self._dry_run.set(self._default_dry_run)
        self._refresh_rows()

    def _select_matching(self) -> None:
        run = self._active_run
        numbers = [
            str(backup.number)
            for backup in self.catalog.backups
            if self._tree.exists(str(backup.number))
            and (run is None or backup.number in run.selected)
            and matches_filter(
                run.results.get(backup.number, backup.entry) if run else backup.entry, self._filter.get()
            )
        ]
        self._tree.selection_set(numbers)
        self._selection_changed()

    def _select_all(self) -> None:
        self._tree.selection_set(
            [
                row
                for row in self._tree.get_children()
                if self._active_run is None or int(row) in self._active_run.selected
            ]
        )
        self._selection_changed()

    def _select_none(self) -> None:
        self._tree.selection_remove(self._tree.selection())
        self._selection_changed()

    def _copy_to_catalog(self) -> None:
        backup = self._selected()
        run = self._active_run
        if backup is None or run is None or backup.number not in run.results or run.dry_run or self._running:
            return
        if not messagebox.askyesno(
            "Copy result to catalog",
            f"Copy backup {backup.number:03d} and its dump/log as a new numbered variant?",
            parent=self.root,
        ):
            return
        try:
            self.catalog.save()
            paths = run.copy_to_catalog(backup.number, self.catalog.directory)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Cannot copy result", str(exc), parent=self.root)
            return
        self._status.set("Copied: " + ", ".join(path.name for path in paths))

    def _can_copy_result(self, backup: RestoreBackup | None) -> bool:
        run = self._active_run
        if backup is None or run is None or run.dry_run:
            return False
        recorded = run.results.get(backup.number, {}).get("output_path")
        if not isinstance(recorded, str):
            return False
        output = (run.directory / f"{backup.number:03d}").resolve()
        path = Path(recorded)
        path = path.resolve() if path.is_absolute() else (output / path).resolve()
        return path.is_relative_to(output) and path.exists()

    def _refresh_rows(self) -> None:
        self._row_tooltip._hide()
        self._populate_table(self._tree, self._active_run)
        self._selection_changed()

    def _populate_table(self, table: ttk.Treeview, run: RestoreRun | None) -> None:
        selected = table.selection()
        had_rows = bool(table.get_children())
        scroll_position = table.yview()[0]
        table.delete(*table.get_children())
        search = self._search.get().casefold()
        for backup in self.catalog.backups:
            entry = backup.entry
            if run:
                entry = run.results.get(backup.number, backup.entry if backup.number not in run.selected else {})
            if run is None and not matches_filter(entry, self._filter.get()):
                continue
            label = str(entry.get("backup_name") or backup.entry.get("backup_name") or "unknown")
            if run is None and search not in f"{backup.number} {label}".casefold():
                continue
            tags = (attention_status(entry),) if needs_attention(entry) else ()
            if _full_identification(entry) or _clean_unidentified_restore(entry):
                tags = ("match",)
            if run and backup.number not in run.selected:
                tags = ("disabled",)
            elif run and backup.number in run.errors:
                tags = ("failed",)
            verdict = comparison(backup.entry, entry)[0] if run and backup.number in run.results else ""
            if run and backup.number not in run.results:
                table.insert(
                    "", "end", iid=str(backup.number), values=(f"{backup.number:03d}", label, *("-",) * 7), tags=tags
                )
                continue
            table.insert(
                "",
                "end",
                iid=str(backup.number),
                values=(
                    f"{backup.number:03d}",
                    label,
                    entry.get("bad_sectors", "unknown"),
                    entry.get("missing_sectors", "unknown"),
                    entry.get("bad_unused_sectors", "unknown"),
                    entry.get("unconfirmed_sectors", "unknown"),
                    _format_disk_identification_summary(entry.get("disk_identification")) or "unknown",
                    score_text(entry),
                    verdict,
                ),
                tags=tags,
            )
            self._apply_table_sort(table)
        children = table.get_children()
        self._count.configure(text=f"{len(children)} / {len(self.catalog.backups)} backups")
        if children:
            retained = [row for row in selected if row in children]
            eligible = [row for row in children if run is None or int(row) in run.selected]
            table.selection_set((retained or eligible[:1]) if selected or not had_rows else [])
        table.yview_moveto(scroll_position)

    def _selection_changed(self) -> None:
        if self._active_run:
            disabled = [row for row in self._tree.selection() if int(row) not in self._active_run.selected]
            if disabled:
                self._tree.selection_remove(disabled)
        backup = self._selected()
        ready = backup is not None and not self._running
        self._inspect_button.configure(state="normal" if ready and backup.dump_path is not None else "disabled")
        self._copy_button.configure(
            state="normal" if self._can_copy_result(backup) and not self._running else "disabled"
        )
        for button in self._run_buttons:
            button.configure(state="normal" if ready and self._active_run is None else "disabled")
        self._cancel_button.configure(state="normal" if self._running else "disabled")
        self._profile_picker.configure(state="disabled" if self._running or self._active_run else "readonly")
        self._dry_run_checkbox.configure(state="disabled" if self._running or self._active_run else "normal")
        self._refresh_parameters(backup)
        if backup is None:
            self._set_properties(self._details, [])
            return
        details = {
            **backup.entry,
            "backup_number": backup.number,
            "dump": str(backup.dump_path) if backup.dump_path else "not selected",
            "video": str(self.catalog.video_path) if self.catalog.video_path else "not located",
            "result_index": str(backup.result_index or self.catalog.index_path),
        }
        tooltip = details.pop("sector_status_tooltip", None)
        if isinstance(tooltip, str):
            ranges = {}
            for line in tooltip.splitlines():
                category, separator, value = line.partition(":")
                if separator:
                    ranges[category.strip()] = value.strip()
            if ranges:
                details["sector_numbers"] = ranges
        self._set_properties(self._details, _property_rows(details))

    def _refresh_parameters(self, backup: RestoreBackup | None) -> None:
        defaults = vars(self.catalog.parser.parse_args([]))
        if self._active_run is not None:
            argv = self._active_run.settings.get(backup.number, []) if backup else []
        else:
            argv = self._effective_settings(backup, "video")
        options = vars(self.catalog.parser.parse_args(argv))
        changed = {
            action.dest: options[action.dest]
            for action in editable_actions(self.catalog.parser, "video")
            if options[action.dest] != defaults[action.dest]
        }
        self._parameter_tooltip._hide()
        self._parameter_tooltip._row = ""
        self._set_properties(self._parameters, _property_rows(changed) if changed else [])

    def _settings(self) -> None:
        backup = self._selected()
        if self._running or self._active_run is not None:
            return
        self._profile.set(self._previous_profile)
        input_path = self.catalog.video_path or (backup.dump_path if backup else None)
        allowed = frozenset(
            option for action in editable_actions(self.catalog.parser, "video") for option in action.option_strings
        )
        applied_profile: list[str | None] = [None]
        selected = select_runtime_options(
            self.catalog.parser,
            [*([str(input_path)] if input_path is not None else []), *self._effective_settings(backup, "video")],
            parent=self.root,
            settings_only=True,
            allowed_options=allowed,
            on_profile_applied=lambda name: applied_profile.__setitem__(0, name),
        )
        if selected is None:
            return
        options = vars(self.catalog.parser.parse_args(selected))
        self._custom_settings = settings_argv(self.catalog.parser, options, "video", only_changes=True)
        self._reload_profiles()
        self._profile.set(
            applied_profile[0] if applied_profile[0] in self._profile_values else "Current Settings (unsaved)"
        )
        self._previous_profile = self._profile.get()
        self._selection_changed()

    def _inspect(self) -> None:
        backup = self._selected()
        if backup is None or self._running:
            return
        if backup.dump_path is None or not backup.dump_path.is_file():
            messagebox.showerror(
                "Dump unavailable",
                "The selected backup has no available .vbss dump.",
                parent=self.root,
            )
            return
        try:
            video = self.catalog.video_path
            inputs = [str(video)] if video is not None and video.is_file() else []
            self._inspectors.append(
                subprocess.Popen(
                    [
                        *decoder_command(),
                        *inputs,
                        "--inspect",
                        str(backup.dump_path),
                    ]
                )
            )
        except OSError as exc:
            messagebox.showerror("Cannot open Inspector", str(exc), parent=self.root)

    def _context_menu(self, event) -> None:
        row = self._tree.identify_row(event.y)
        if not row or self._running:
            return
        self._row_tooltip._hide()
        if row not in self._tree.selection():
            self._tree.selection_set(row)
        menu = tk.Menu(self.root, tearoff=False)
        menu.add_command(label="Inspect", command=self._inspect)
        menu.add_command(label="Extract backup video", command=self._extract_backup_video)
        if self._active_run is None:
            menu.add_command(label="Decode from video", command=lambda: self._start("video"))
            menu.add_command(label="Decode from VBSS", command=lambda: self._start("vbss"))
        elif int(row) in self._active_run.results and not self._active_run.dry_run:
            menu.add_command(label="Copy result to catalog", command=self._copy_to_catalog)
        try:
            menu.tk_popup(event.x_root, event.y_root)
        finally:
            menu.grab_release()

    def _extract_backup_video(self) -> None:
        selection = self._tree.selection()
        backups = [backup for backup in self.catalog.backups if str(backup.number) in selection]
        if not backups or self._running:
            return
        video = self.catalog.video_path
        if video is None or not video.is_file():
            messagebox.showerror("Video unavailable", "Locate the source video first.", parent=self.root)
            return
        if not ffmpeg_copy_available():
            messagebox.showerror("FFmpeg unavailable", FFMPEG_UNAVAILABLE_HINT, parent=self.root)
            return
        try:
            ranges = [self.catalog.video_range(backup) for backup in backups]
        except ValueError as exc:
            messagebox.showerror("Video range unavailable", str(exc), parent=self.root)
            return
        suggested = [
            _split_output_path(video, backup.number, str(backup.entry.get("backup_name") or "Unknown"))
            for backup in backups
        ]
        if len(backups) == 1:
            output_path = self._choose_video_destination(video, suggested[0])
            if output_path is None:
                return
            paths = [output_path]
        else:
            directory = filedialog.askdirectory(
                parent=self.root,
                title="Export backup videos to folder",
                initialdir=str(self.catalog.directory),
                mustexist=True,
            )
            if not directory:
                return
            paths = [_unique_output_path(Path(directory).resolve() / path.name) for path in suggested]
        jobs = tuple((path, *frame_range) for path, frame_range in zip(paths, ranges, strict=True))
        self._begin_operation(f"Extracting video: {len(jobs)} backup(s)")
        threading.Thread(target=self._extract_worker, args=(video, jobs), daemon=False).start()

    def _choose_video_destination(self, video: Path, suggested: Path) -> Path | None:
        selected = filedialog.asksaveasfilename(
            parent=self.root,
            title="Extract backup video",
            initialdir=str(self.catalog.directory),
            initialfile=suggested.name,
            defaultextension=video.suffix,
            filetypes=(("Source video format", f"*{video.suffix}"), ("All files", "*.*")),
            confirmoverwrite=True,
        )
        if not selected:
            return None
        output_path = Path(selected).resolve()
        if output_path == video.resolve():
            messagebox.showerror("Invalid destination", "The source video cannot be overwritten.", parent=self.root)
            return None
        return output_path

    def _extract_worker(self, video: Path, jobs: tuple[tuple[Path, int, int], ...]) -> None:
        saved = 0
        try:
            for output_path, first_frame, last_frame in jobs:
                if self._cancelled.is_set() or not self._extract_clip(video, output_path, first_frame, last_frame):
                    self._events.put(("exported", f"Video extraction cancelled. Saved {saved}/{len(jobs)} clips."))
                    return
                saved += 1
                self._events.put(("output", f"Saved backup video: {output_path}\n"))
        except Exception as exc:
            self._events.put(("export-error", f"Saved {saved}/{len(jobs)} clips. {output_path.name}: {exc}"))
        else:
            self._events.put(("exported", f"Saved {saved}/{len(jobs)} backup videos."))

    def _extract_clip(self, video: Path, output_path: Path, first_frame: int, last_frame: int) -> bool:
        temporary_path = None
        try:
            if output_path.resolve() == video.resolve():
                raise ValueError("The source video cannot be overwritten")
            source = VideoFileSource(video)
            try:
                if not source.has_frame(first_frame) or not source.has_frame(last_frame):
                    raise ValueError("The saved frame window is outside the source video")
                descriptor, temporary_name = tempfile.mkstemp(
                    prefix=".vbss-extract-",
                    suffix=output_path.suffix,
                    dir=output_path.parent,
                )
                os.close(descriptor)
                temporary_path = Path(temporary_name)
                command = video_frame_range_command(
                    source,
                    video,
                    temporary_path,
                    first_frame=first_frame,
                    last_frame=last_frame,
                )
            finally:
                source.close()
            command[1:1] = ["-nostdin", "-y"]
            self._events.put(("output", format_command_line(command) + "\n\n"))
            returncode = self._run_process(command)
            if self._cancelled.is_set():
                return False
            if returncode != 0:
                raise ValueError(f"FFmpeg exited with code {returncode}; the destination was not changed.")
            replace_file(temporary_path, output_path)
            return True
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    def _start(self, mode: str) -> None:
        if self._running or self._active_run is not None:
            return
        selection = self._tree.selection()
        backups = [
            replace(backup, settings={mode: list(argv) for mode, argv in backup.settings.items()})
            for backup in self.catalog.backups
            if str(backup.number) in selection
        ]
        if not backups:
            return
        self._mode.set(mode)
        self._reload_profiles()
        name = self._profile.get()
        try:
            for backup in backups:
                backup.settings[mode] = self._effective_settings(backup, mode)
                self.catalog.command(backup, mode, self.catalog.directory / "restore-runs")
            run = RestoreRun.create(
                self.catalog.directory,
                f"{'Dry run' if self._dry_run.get() else 'Run'} {mode} - {name}",
                mode,
                {backup.number: backup.settings[mode] for backup in backups},
                dry_run=self._dry_run.get(),
                profile_name=name,
            )
        except (OSError, ValueError) as exc:
            messagebox.showerror("Cannot start decoder", str(exc), parent=self.root)
            return
        self._batch_run = run
        self._completed = 0
        self._started_at = time.monotonic()
        self._begin_operation(f"Starting {len(backups)} backups")
        self._progress.stop()
        self._progress.configure(mode="determinate", maximum=len(backups), value=0)
        self._add_run_tab(run)
        threading.Thread(target=self._worker, args=(backups, run), daemon=False).start()

    def _begin_operation(self, status: str) -> None:
        self._running = True
        self._cancelled.clear()
        self._cancel_button.configure(state="normal")
        self._progress.configure(mode="indeterminate")
        self._progress.start()
        self._set_text(self._output, "")
        self._status.set(status)
        self._show_output()
        self._selection_changed()

    def _run_process(self, command: list[str], log_path: Path | None = None) -> int:
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
        try:
            with subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                bufsize=1,
            ) as process:
                self._process = process
                if self._cancelled.is_set():
                    stop_process(process)
                log = log_path.open("w", encoding="utf-8") if log_path is not None else None
                try:
                    for line in process.stdout:
                        if log is not None:
                            log.write(line)
                        self._events.put(("output", line))
                finally:
                    if log is not None:
                        log.close()
                return process.wait()
        finally:
            self._process = None

    def _worker(self, backups: list[RestoreBackup], run: RestoreRun) -> None:
        started = time.monotonic()
        try:
            for backup in backups:
                if self._cancelled.is_set():
                    break
                try:
                    if run.dry_run:
                        with tempfile.TemporaryDirectory(prefix="vbss-dry-run-") as temporary:
                            completed = self._decode_backup(backup, run, Path(temporary))
                    else:
                        output_dir = run.directory / f"{backup.number:03d}"
                        output_dir.mkdir()
                        completed = self._decode_backup(backup, run, output_dir)
                    if not completed:
                        break
                except Exception as exc:
                    run.errors[backup.number] = str(exc)
                run.elapsed = time.monotonic() - started
                run.save()
                self._events.put(("backup", (run, backup.number)))
            run.state = "cancelled" if self._cancelled.is_set() else "finished"
            run.elapsed = time.monotonic() - started
            run.save()
            summary = f"{run.state.capitalize()}: {len(run.results)} results, {len(run.errors)} failed"
            self._events.put(("done", summary))
        except Exception as exc:
            run.state = "failed"
            self._events.put(("error", str(exc)))
        finally:
            self._process = None

    def _decode_backup(self, backup: RestoreBackup, run: RestoreRun, output_dir: Path) -> bool:
        command = self.catalog.command(backup, run.mode, output_dir)
        self._events.put(("output", format_command_line(command) + "\n\n"))
        log = None if run.dry_run else output_dir / f"{backup.number:03d} - run.log"
        returncode = self._run_process(command, log)
        if self._cancelled.is_set():
            return False
        if returncode != 0:
            raise ValueError(f"Decoder exited with code {returncode}")
        run.read_result(backup.number, backup.dump_path, output_dir=output_dir)
        return True

    def _poll(self) -> None:
        for _event_index in range(200):
            try:
                kind, payload = self._events.get_nowait()
            except queue.Empty:
                break
            if kind == "output":
                self._append_output(payload)
            elif kind == "backup":
                run, _number = payload
                self._completed += 1
                self._progress.configure(value=self._completed)
                for view_run, table, _tooltip in self._run_views.values():
                    if view_run is run:
                        self._populate_table(table, run)
                self._selection_changed()
            else:
                self._running = False
                self._progress.stop()
                self._cancel_button.configure(state="disabled")
                self._status.set(payload)
                if self._batch_run is not None:
                    self._status.set(
                        payload
                        + " | "
                        + progress_text(
                            self._completed,
                            len(self._batch_run.selected),
                            time.monotonic() - self._started_at,
                        )
                    )
                    self._batch_run = None
                self._refresh_rows()
                if kind.startswith("export"):
                    self._append_output("\n" + payload + "\n")
                    self._show_output()
                if kind in ("error", "export-error") and not self._closing:
                    title = "Video extraction failed" if kind == "export-error" else "Decoder failed"
                    messagebox.showerror(title, payload, parent=self.root)
        if self._running and self._batch_run is not None:
            self._status.set(
                progress_text(
                    self._completed,
                    len(self._batch_run.selected),
                    time.monotonic() - self._started_at,
                )
            )
        self._inspectors = [process for process in self._inspectors if process.poll() is None]
        if self._closing and not self._running:
            self.root.destroy()
        else:
            self.root.after(100, self._poll)

    def _cancel(self) -> None:
        self._cancelled.set()
        if self._process is not None:
            stop_process(self._process)

    def _close(self) -> None:
        if self._running:
            if not messagebox.askyesno("Decoder running", "Cancel the current run and close?", parent=self.root):
                return
            self._closing = True
            self._cancel()
        else:
            self.root.destroy()


def run_restore_browser(directory: Path, parser: argparse.ArgumentParser) -> int:
    catalog = RestoreCatalog(directory, parser)
    browser = RestoreBrowser(catalog)
    browser.root.mainloop()
    return 0
