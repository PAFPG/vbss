from __future__ import annotations

import argparse
import contextlib
import io
import os
import shlex
import subprocess
import sys
import tkinter as tk
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk

from ._backup_index import _BackupIndexRow, _existing_restore_backup_index_paths, _read_backup_index_rows
from ._block_repair import BlockRepairOptions
from ._cli_argparse_helpers import PARAMS_GUI_OPTION
from ._gui_style import Tooltip as _Tooltip
from ._gui_style import apply_theme
from ._output_paths import _VIDEO_SUFFIXES
from ._params_gui_backup_picker import format_backup_selection, pick_backups
from ._params_gui_icons import tab_icon
from ._params_gui_layout import PARAMS_GUI_TABS, _Option, _Section, _Tab
from ._params_gui_widgets import _ScrollableFrame
from ._run_profiles import load_profiles, profile_tokens, save_profile
from .floppy_restore import REPAIR_BLOCK_CHOICES

_DRY_RUN_OPTION = "--dry-run"
# Multi-input merge options do not fit the single-input wizard; --dry-run is the "Test Run" button.
_NON_RUNTIME_OPTIONS = frozenset(
    (
        "--merge",
        "--merge-dir",
        "--restore-browser",
        PARAMS_GUI_OPTION,
        _DRY_RUN_OPTION,
    )
)
_ADVANCED_HELP = {
    "--repair-max-candidates-per-block": (
        "Floppy Backup and FileSystem Standard: maximum candidates per block during repair (positive integer)."
    ),
    "--repair-max-combinations": (
        "Floppy Backup and FileSystem Standard: maximum combinations during repair; higher limits can be slower."
    ),
    "--repair-max-passes": "Floppy Backup only: maximum repair passes (non-negative integer).",
    "--dos-crc-repair-max-passes": (
        "Floppy Backup only: maximum AmigaDOS CRC repair passes; requires --verify-amiga-dos."
    ),
    "--use-python-mfm": "Force the slower Python MFM decoder for diagnostics; floppy video input only.",
}
_MULTI_CHOICE_OPTIONS: dict[str, tuple[str, ...]] = {"--repair-blocks": REPAIR_BLOCK_CHOICES}
_MULTI_CHOICE_COLUMNS = 4
_RESTORE_BACKUP_OPTION = "--restore-backup"
_RESTORE_INDEX_OPTION = "--restore-index"
_PATH_METAVARS = frozenset(("DIR", "PATH", "dump.vbss"))
_VALUE_ENTRY_WIDTH = 24
_TAB_ICON_SIZE = 16
_OTHER_TAB = _Tab("Other", "", "Options without a place in the wizard layout.", ())
_LayoutItem = _Section | tuple[_Option, list[argparse.Action]]
_VIDEO_PATTERNS = " ".join(f"*{suffix}" for suffix in sorted(_VIDEO_SUFFIXES))
_INPUT_FILETYPES = (
    ("Video or VBS dump", f"{_VIDEO_PATTERNS} *.vbss"),
    ("Video", _VIDEO_PATTERNS),
    ("VBS dump", "*.vbss"),
    ("All files", "*.*"),
)


def _repair_choice_help(choice: str) -> str:
    scope = (
        "Floppy Backup and FileSystem Standard. "
        if choice in BlockRepairOptions().methods
        else "Floppy Backup only; ignored by FileSystem Standard. "
    )
    control = (
        "Header repair remains enabled with --no-repair when explicitly selected. "
        if choice in ("sync", "number")
        else "Disabled by --no-repair. "
    )
    dependency = "Requires --id. " if choice == "adf-w" else ""
    return scope + dependency + control + "FAST/FASTCOMPR use Reed-Solomon decoding and ignore --repair-blocks."


def split_initial_argv(parser: argparse.ArgumentParser, argv: Sequence[str]) -> tuple[list[str], dict[str, list[str]]]:
    """Split raw CLI tokens into positional inputs and raw option values keyed by action dest."""
    option_actions = parser._option_string_actions
    positionals: list[str] = []
    values: dict[str, list[str]] = {}
    index = 0
    while index < len(argv):
        token = argv[index]
        index += 1
        if token == "--":
            positionals.extend(argv[index:])
            break
        if not token.startswith("-"):
            positionals.append(token)
            continue
        option, has_inline_value, inline_value = token.partition("=")
        action = option_actions.get(option)
        if action is None:
            continue
        if action.nargs == 0:
            values[action.dest] = []
        elif has_inline_value:
            values[action.dest] = [inline_value]
        elif action.nargs in ("+", "*"):
            collected: list[str] = []
            while index < len(argv) and not argv[index].startswith("-"):
                collected.append(argv[index])
                index += 1
            values[action.dest] = collected
        elif index < len(argv):
            values[action.dest] = [argv[index]]
            index += 1
    return positionals, values


def format_command_line(argv: Sequence[str]) -> str:
    if os.name == "nt":
        return subprocess.list2cmdline(list(argv))
    return shlex.join(argv)


def _program_tokens(parser: argparse.ArgumentParser) -> list[str]:
    if getattr(sys, "frozen", False):
        return [Path(sys.executable).name]
    return ["python", parser.prog]


def _is_runtime_action(action: argparse.Action) -> bool:
    return (
        bool(action.option_strings)
        and (action.help is not argparse.SUPPRESS or any(option in _ADVANCED_HELP for option in action.option_strings))
        and not isinstance(action, argparse._HelpAction)
        and not any(option in _NON_RUNTIME_OPTIONS for option in action.option_strings)
    )


def _runtime_actions(parser: argparse.ArgumentParser) -> list[argparse.Action]:
    return [action for action in parser._actions if _is_runtime_action(action)]


def _layout_tabs(parser: argparse.ArgumentParser) -> list[tuple[_Tab, list[_LayoutItem]]]:
    """Resolve layout items to parser actions; runtime options missing from the layout go to an extra tab."""
    option_actions = parser._option_string_actions
    placed: set[int] = set()
    tabs: list[tuple[_Tab, list[_LayoutItem]]] = []
    for tab in PARAMS_GUI_TABS:
        items: list[_LayoutItem] = []
        for item in tab.items:
            if isinstance(item, _Section):
                items.append(item)
                continue
            actions = [option_actions[option] for option in item.options if option in option_actions]
            actions = [action for action in actions if _is_runtime_action(action)]
            if actions:
                items.append((item, actions))
                placed.update(id(action) for action in actions)
        tabs.append((tab, items))
    leftovers = [action for action in _runtime_actions(parser) if id(action) not in placed]
    if leftovers:
        other_items: list[_LayoutItem] = [
            (_Option(options=(_primary_option(action),), label=_primary_option(action)), [action])
            for action in leftovers
        ]
        tabs.append((_OTHER_TAB, other_items))
    return tabs


def _primary_option(action: argparse.Action) -> str:
    return action.option_strings[-1]


def _help_text(parser: argparse.ArgumentParser, action: argparse.Action) -> str:
    if action.help is argparse.SUPPRESS:
        return next((_ADVANCED_HELP[option] for option in action.option_strings if option in _ADVANCED_HELP), "")
    try:
        return parser._get_formatter()._expand_help(action)
    except (KeyError, TypeError, ValueError):
        return str(action.help or "")


def _has_default(action: argparse.Action) -> bool:
    return action.nargs != 0 and action.default not in (None, argparse.SUPPRESS, (), [], "")


def _default_text(action: argparse.Action) -> str:
    default = action.default
    if isinstance(default, float) and 0 < default <= 1 and "PCT" in str(action.metavar or ""):
        return f"{default * 100:g}"
    return str(default)


def _option_usage(action: argparse.Action) -> str:
    options = ", ".join(action.option_strings)
    if action.nargs == 0:
        return options
    return f"{options} {action.metavar or action.dest.upper()}"


@dataclass(frozen=True)
class _ControlContext:
    on_change: Callable[[], None]
    attach_tooltip: Callable[[tk.Widget, Sequence[argparse.Action]], None]


class _OptionControl:
    """One wizard row built from a layout item; subclasses map widgets to CLI tokens."""

    def __init__(self, actions: Sequence[argparse.Action], spec: _Option, context: _ControlContext) -> None:
        self.actions = tuple(actions)
        self.action = self.actions[0]
        self.option = _primary_option(self.action)
        self.label = spec.label
        self.none_label = spec.none_label
        self.choice_labels = dict(spec.choice_labels)
        self.unavailable_reason = spec.unavailable_reason() if spec.unavailable_reason is not None else None
        self._context = context
        self.name_widget: ttk.Widget | None = None

    def build(self, parent: ttk.Frame, row: int) -> None:
        raise NotImplementedError

    def tokens(self) -> list[str]:
        raise NotImplementedError

    def load(self, raw_values: list[str]) -> None:
        raise NotImplementedError

    def reset(self) -> None:
        raise NotImplementedError

    def load_from(self, values: dict[str, list[str]]) -> None:
        if self.action.dest in values:
            self.load(values[self.action.dest])

    def is_active(self) -> bool:
        return bool(self.tokens())

    def refresh_style(self) -> None:
        if self.name_widget is None:
            return
        base_style = "TCheckbutton" if isinstance(self.name_widget, ttk.Checkbutton) else "TLabel"
        self.name_widget.configure(style=f"Active.{base_style}" if self.is_active() else f"Option.{base_style}")

    def _changed(self) -> None:
        self._context.on_change()

    def _tooltip(self, widget: tk.Widget, *actions: argparse.Action) -> None:
        self._context.attach_tooltip(widget, actions or self.actions)

    def _name_label(self, parent: ttk.Frame, row: int) -> ttk.Label:
        label = ttk.Label(parent, text=self.label, style="Option.TLabel")
        label.grid(row=row, column=0, sticky="nw", padx=(0, 24), pady=(6, 6))
        self._tooltip(label)
        self.name_widget = label
        return label

    @staticmethod
    def _hint_label(parent: ttk.Frame, text: str, column: int) -> None:
        if text:
            ttk.Label(parent, text=text, style="Hint.TLabel").grid(row=0, column=column, sticky="w", padx=(10, 0))


class _FlagControl(_OptionControl):
    def __init__(self, actions: Sequence[argparse.Action], spec: _Option, context: _ControlContext) -> None:
        super().__init__(actions, spec, context)
        self._enabled = tk.BooleanVar(value=False)
        self._enabled.trace_add("write", lambda *_args: self._changed())

    def build(self, parent: ttk.Frame, row: int) -> None:
        checkbox = ttk.Checkbutton(parent, text=self.label, variable=self._enabled, style="Option.TCheckbutton")
        checkbox.grid(row=row, column=0, columnspan=2, sticky="nw", pady=(4, 4))
        if self.unavailable_reason:
            checkbox.state(["disabled"])
            _Tooltip(checkbox, self.option, self.unavailable_reason)
        else:
            self._tooltip(checkbox)
        self.name_widget = checkbox

    def tokens(self) -> list[str]:
        return [self.option] if self._enabled.get() and not self.unavailable_reason else []

    def load(self, raw_values: list[str]) -> None:
        self._enabled.set(not self.unavailable_reason)

    def reset(self) -> None:
        self._enabled.set(False)


class _RadioGroup:
    """Row of radio buttons; the ``omitted`` value means the option is left out of the command line."""

    def __init__(self, omitted: str, on_change: Callable[[], None]) -> None:
        self.omitted = omitted
        self._var = tk.StringVar(value=omitted)
        self._var.trace_add("write", lambda *_args: on_change())

    def build(self, parent: ttk.Frame, items: Sequence[tuple[str, str]]) -> dict[str, ttk.Radiobutton]:
        buttons: dict[str, ttk.Radiobutton] = {}
        for column, (value, label) in enumerate(items):
            button = ttk.Radiobutton(parent, text=label, variable=self._var, value=value)
            button.grid(row=0, column=column, sticky="w", padx=(0, 18))
            buttons[value] = button
        return buttons

    def selected(self) -> str | None:
        value = self._var.get()
        return None if value == self.omitted else value

    def set(self, value: str | None) -> None:
        self._var.set(self.omitted if value is None else value)


class _ChoiceControl(_OptionControl):
    """Predefined single value as radio buttons; the argparse default (or ``none_label``) omits the option."""

    def __init__(self, actions: Sequence[argparse.Action], spec: _Option, context: _ControlContext) -> None:
        super().__init__(actions, spec, context)
        self._values = [str(choice) for choice in self.action.choices or ()]
        self._default = str(self.action.default) if _has_default(self.action) else None
        self._radios = _RadioGroup(self._default if self._default is not None else "", self._changed)

    def build(self, parent: ttk.Frame, row: int) -> None:
        self._name_label(parent, row)
        frame = ttk.Frame(parent)
        frame.grid(row=row, column=1, sticky="w", pady=(4, 4))
        items = [(value, self._choice_label(value)) for value in self._values]
        if self._default is None:
            items.insert(0, ("", self.none_label or "Not set"))
        for button in self._radios.build(frame, items).values():
            self._tooltip(button)

    def _choice_label(self, value: str) -> str:
        label = self.choice_labels.get(value, value)
        return f"{label} (default)" if value == self._default else label

    def tokens(self) -> list[str]:
        selected = self._radios.selected()
        return [] if selected is None else [self.option, selected]

    def load(self, raw_values: list[str]) -> None:
        value = raw_values[0] if raw_values else None
        self._radios.set(value if value in self._values else None)

    def reset(self) -> None:
        self._radios.set(None)


class _ExclusiveFlagsControl(_OptionControl):
    """Several mutually exclusive store_true options shown as one row of radio buttons."""

    def __init__(self, actions: Sequence[argparse.Action], spec: _Option, context: _ControlContext) -> None:
        super().__init__(actions, spec, context)
        self._by_option = {_primary_option(action): action for action in self.actions}
        self._radios = _RadioGroup("", self._changed)

    def build(self, parent: ttk.Frame, row: int) -> None:
        self._name_label(parent, row)
        frame = ttk.Frame(parent)
        frame.grid(row=row, column=1, sticky="w", pady=(4, 4))
        items = [("", self.none_label or "Not set")]
        items.extend((option, self.choice_labels.get(option, option)) for option in self._by_option)
        for option, button in self._radios.build(frame, items).items():
            if option:
                self._tooltip(button, self._by_option[option])
            else:
                self._tooltip(button)

    def tokens(self) -> list[str]:
        selected = self._radios.selected()
        return [] if selected is None else [selected]

    def load_from(self, values: dict[str, list[str]]) -> None:
        selected = next((option for option, action in self._by_option.items() if action.dest in values), None)
        if selected is not None:
            self._radios.set(selected)

    def load(self, raw_values: list[str]) -> None:
        raise NotImplementedError("exclusive flags are loaded by dest in load_from()")

    def reset(self) -> None:
        self._radios.set(None)


class _MultiChoiceControl(_OptionControl):
    """Predefined comma-separated subset: one checkbox per value."""

    def __init__(
        self,
        actions: Sequence[argparse.Action],
        spec: _Option,
        context: _ControlContext,
        choices: Sequence[str],
    ) -> None:
        super().__init__(actions, spec, context)
        self._choices = list(choices)
        self._all = tk.BooleanVar(value=False)
        self._vars = {choice: tk.BooleanVar(value=False) for choice in self._choices}
        for var in self._vars.values():
            var.trace_add("write", lambda *_args: self._selection_changed())

    def _selection_changed(self) -> None:
        self._all.set(bool(self._vars) and all(var.get() for var in self._vars.values()))
        self._changed()

    def _toggle_all(self) -> None:
        selected = self._all.get()
        for var in self._vars.values():
            var.set(selected)

    def build(self, parent: ttk.Frame, row: int) -> None:
        self._name_label(parent, row)
        frame = ttk.Frame(parent)
        frame.grid(row=row, column=1, sticky="w", pady=(4, 4))
        select_all = ttk.Checkbutton(frame, text="all", variable=self._all, command=self._toggle_all)
        select_all.grid(row=0, column=0, columnspan=_MULTI_CHOICE_COLUMNS, sticky="w", pady=(0, 2))
        self._tooltip(select_all)
        for index, choice in enumerate(self._choices):
            checkbox = ttk.Checkbutton(frame, text=self.choice_labels.get(choice, choice), variable=self._vars[choice])
            checkbox.grid(
                row=1 + index // _MULTI_CHOICE_COLUMNS,
                column=index % _MULTI_CHOICE_COLUMNS,
                sticky="w",
                padx=(0, 18),
                pady=(0, 2),
            )
            if self.option == "--repair-blocks":
                _Tooltip(checkbox, f"--repair-blocks {choice}", _repair_choice_help(choice))
            else:
                self._tooltip(checkbox)

    def tokens(self) -> list[str]:
        if self._all.get():
            return [self.option, "all"]
        selected = [choice for choice in self._choices if self._vars[choice].get()]
        return [self.option, ",".join(selected)] if selected else []

    def load(self, raw_values: list[str]) -> None:
        selected = {str(choice) for choice in _parsed_values(self.action, raw_values[0] if raw_values else "")}
        for choice, var in self._vars.items():
            var.set(choice in selected)

    def reset(self) -> None:
        for var in self._vars.values():
            var.set(False)


def _parsed_values(action: argparse.Action, raw: str) -> tuple[object, ...]:
    if not raw:
        return ()
    try:
        parsed = action.type(raw) if callable(action.type) else raw.split(",")
    except (argparse.ArgumentTypeError, TypeError, ValueError):
        return ()
    return tuple(parsed) if isinstance(parsed, (tuple, list)) else (parsed,)


class _ValueControl(_OptionControl):
    """Free-form value: an empty entry means the option is omitted."""

    def __init__(self, actions: Sequence[argparse.Action], spec: _Option, context: _ControlContext) -> None:
        super().__init__(actions, spec, context)
        self.value = tk.StringVar(value="")
        self.value.trace_add("write", lambda *_args: self._changed())

    def build(self, parent: ttk.Frame, row: int) -> None:
        self._name_label(parent, row)
        self._build_entry(parent, row)

    def _build_entry(self, parent: ttk.Frame, row: int) -> ttk.Frame:
        frame = ttk.Frame(parent)
        metavar = str(self.action.metavar or "")
        is_restore_index = self.option == _RESTORE_INDEX_OPTION
        is_path = is_restore_index or metavar in _PATH_METAVARS
        frame.grid(row=row, column=1, sticky="ew" if is_path else "w", pady=(4, 4))
        if is_path:
            frame.columnconfigure(0, weight=1)
        entry = ttk.Entry(frame, textvariable=self.value, width=_VALUE_ENTRY_WIDTH)
        entry.grid(row=0, column=0, sticky="ew")
        self._tooltip(entry)
        if is_restore_index:
            for column, (label, browse_metavar) in enumerate((("Folder...", "DIR"), ("Index...", "INDEX")), start=1):
                browse = ttk.Button(frame, text=label, command=lambda kind=browse_metavar: self._browse(kind))
                browse.grid(row=0, column=column, padx=(6, 0))
                self._tooltip(browse)
        elif is_path:
            browse = ttk.Button(frame, text="…", width=3, command=lambda: self._browse(metavar))
            browse.grid(row=0, column=1, padx=(6, 0))
            self._tooltip(browse)
        hints = [metavar] if metavar and not is_path else []
        if _has_default(self.action):
            hints.append(f"default: {_default_text(self.action)}")
        self._hint_label(frame, "  ·  ".join(hints), 3 if is_restore_index else 2)
        return frame

    def _browse(self, metavar: str) -> None:
        if metavar == "DIR":
            selected = filedialog.askdirectory(title=f"Select {self.label.lower()}", mustexist=False)
        else:
            filetypes = (("VBS dump", "*.vbss"),) if metavar.endswith(".vbss") else ()
            if metavar == "INDEX":
                filetypes = (("Backup index", "*.json"),)
            filetypes = (*filetypes, ("All files", "*.*"))
            selected = filedialog.askopenfilename(title=f"Select {self.label.lower()}", filetypes=filetypes)
        if selected:
            self.value.set(str(Path(selected)))

    def tokens(self) -> list[str]:
        value = self.value.get().strip()
        if not value:
            return []
        if self.action.nargs in ("+", "*"):
            return [self.option, *shlex.split(value, posix=os.name != "nt")]
        return [self.option, value]

    def load(self, raw_values: list[str]) -> None:
        self.value.set(" ".join(raw_values))

    def reset(self) -> None:
        self.value.set("")


class _ScaleControl(_OptionControl):
    """Bounded integer as a slider with a synced spinbox; the argparse default (if any) omits the option."""

    _SLIDER_LENGTH = 280

    def __init__(self, actions: Sequence[argparse.Action], spec: _Option, context: _ControlContext) -> None:
        super().__init__(actions, spec, context)
        assert spec.value_range is not None
        self._low, self._high = spec.value_range
        self._default = round(float(_default_text(self.action))) if _has_default(self.action) else None
        self._value = tk.StringVar(value=str(self._initial_value()))
        self._enabled = tk.BooleanVar(value=self._default is not None)
        self._scale_var = tk.DoubleVar(value=float(self._initial_value()))
        self._widgets: list[ttk.Widget] = []
        self._value.trace_add("write", lambda *_args: self._on_value_text())
        self._enabled.trace_add("write", lambda *_args: self._on_enabled())

    def _initial_value(self) -> int:
        return self._default if self._default is not None else self._low

    def build(self, parent: ttk.Frame, row: int) -> None:
        self._name_label(parent, row)
        frame = ttk.Frame(parent)
        frame.grid(row=row, column=1, sticky="w", pady=(4, 4))
        column = 0
        if self._default is None:
            enable = ttk.Checkbutton(frame, variable=self._enabled)
            enable.grid(row=0, column=column, sticky="w", padx=(0, 6))
            self._tooltip(enable)
            column += 1
        scale = ttk.Scale(
            frame,
            from_=self._low,
            to=self._high,
            orient="horizontal",
            length=self._SLIDER_LENGTH,
            variable=self._scale_var,
            command=self._on_slide,
        )
        scale.grid(row=0, column=column, sticky="w")
        spinbox = ttk.Spinbox(
            frame,
            from_=self._low,
            to=self._high,
            increment=1,
            width=6,
            textvariable=self._value,
        )
        spinbox.grid(row=0, column=column + 1, sticky="w", padx=(10, 0))
        for widget in (scale, spinbox):
            self._tooltip(widget)
        self._widgets = [scale, spinbox]
        hints = [f"{self._low}–{self._high}"]
        if self._default is not None:
            hints.append(f"default: {self._default}")
        self._hint_label(frame, "  ·  ".join(hints), column + 2)
        self._on_enabled()

    def _on_slide(self, raw: str) -> None:
        value = str(round(float(raw)))
        if self._value.get() != value:
            self._value.set(value)

    def _on_value_text(self) -> None:
        number = self._parsed_number()
        if number is not None and round(self._scale_var.get()) != number:
            self._scale_var.set(float(number))
        self._changed()

    def _on_enabled(self) -> None:
        state = ["!disabled"] if self._enabled.get() else ["disabled"]
        for widget in self._widgets:
            widget.state(state)
        self._changed()

    def _parsed_number(self) -> int | None:
        try:
            number = round(float(self._value.get().strip()))
        except ValueError:
            return None
        return number if self._low <= number <= self._high else None

    def tokens(self) -> list[str]:
        if not self._enabled.get():
            return []
        text = self._value.get().strip()
        if self._default is not None and self._parsed_number() == self._default:
            return []
        return [self.option, text] if text else []

    def load(self, raw_values: list[str]) -> None:
        self._enabled.set(True)
        self._value.set(raw_values[0] if raw_values else str(self._initial_value()))

    def reset(self) -> None:
        self._value.set(str(self._initial_value()))
        self._enabled.set(self._default is not None)


class _RestoreBackupControl(_ValueControl):
    """``--restore-backup``: backup-list picker enabled once an index location is chosen."""

    def __init__(
        self,
        actions: Sequence[argparse.Action],
        spec: _Option,
        context: _ControlContext,
        load_index: Callable[[], tuple[list[_BackupIndexRow], str]],
    ) -> None:
        super().__init__(actions, spec, context)
        self._load_index = load_index
        self._picker_mode = False
        self._picker_button: ttk.Button | None = None
        self._picker_frame: ttk.Frame | None = None
        self._summary: ttk.Label | None = None

    def build(self, parent: ttk.Frame, row: int) -> None:
        self._name_label(parent, row)
        picker = ttk.Frame(parent)
        picker.grid(row=row, column=1, sticky="w", pady=(4, 4))
        button = ttk.Button(picker, text="Select backups…", command=self._open_picker)
        button.grid(row=0, column=0, sticky="w")
        button.state(["disabled"])
        self._picker_button = button
        self._tooltip(button)
        self._summary = ttk.Label(picker, text="", style="Hint.TLabel")
        self._summary.grid(row=0, column=1, sticky="w", padx=(10, 0))
        self._picker_frame = picker
        self.set_picker_mode(False)

    def set_picker_mode(self, enabled: bool) -> None:
        self._picker_mode = enabled
        if self._picker_button is None or self._summary is None:
            return
        self._picker_button.state(["!disabled"] if enabled else ["disabled"])
        value = self.value.get().strip()
        self._summary.configure(text=f"Selected: {value}" if value else "No backups selected")

    def tokens(self) -> list[str]:
        return super().tokens() if self._picker_mode else []

    def _open_picker(self) -> None:
        if self._picker_frame is None or not self._picker_mode:
            return
        try:
            rows, source_text = self._load_index()
        except (OSError, ValueError) as exc:
            messagebox.showerror("Backup index", str(exc), parent=self._picker_frame)
            return
        if not rows:
            messagebox.showinfo("Backup index", f"No backups found.\n\n{source_text}", parent=self._picker_frame)
            return
        current = {
            number for number in _parsed_values(self.action, self.value.get().strip()) if isinstance(number, int)
        }
        selected = pick_backups(self._picker_frame, rows, current, source_text)
        if selected is not None:
            self.value.set(format_backup_selection(selected))


def _make_control(
    actions: Sequence[argparse.Action],
    spec: _Option,
    context: _ControlContext,
    load_index: Callable[[], tuple[list[_BackupIndexRow], str]],
) -> _OptionControl:
    if len(actions) > 1:
        return _ExclusiveFlagsControl(actions, spec, context)
    action = actions[0]
    option = _primary_option(action)
    multi_choices = _MULTI_CHOICE_OPTIONS.get(option)
    if multi_choices is not None:
        return _MultiChoiceControl(actions, spec, context, multi_choices)
    if option == _RESTORE_BACKUP_OPTION:
        return _RestoreBackupControl(actions, spec, context, load_index)
    if spec.value_range is not None:
        return _ScaleControl(actions, spec, context)
    if action.nargs == 0:
        return _FlagControl(actions, spec, context)
    if action.choices is not None:
        return _ChoiceControl(actions, spec, context)
    return _ValueControl(actions, spec, context)


class _RuntimeOptionsGui:
    def __init__(
        self,
        parser: argparse.ArgumentParser,
        initial_argv: Sequence[str],
        *,
        parent: tk.Misc | None = None,
        settings_only: bool = False,
        allowed_options: frozenset[str] | None = None,
        on_profile_applied: Callable[[str | None], None] | None = None,
    ) -> None:
        self._parser = parser
        self._parent = parent
        self._settings_only = settings_only
        self._allowed_options = allowed_options
        self._on_profile_applied = on_profile_applied
        self._program = _program_tokens(parser)
        initial_inputs, initial_values = split_initial_argv(parser, initial_argv)
        self._root = tk.Tk() if parent is None else tk.Toplevel(parent)
        if parent is not None:
            self._root.transient(parent)
        self._root.title("VBS decoder – run options")
        self._root.minsize(820, 600)
        self._result: list[str] | None = None
        self._controls: list[_OptionControl] = []
        self._tabs: list[tuple[ttk.Frame, str, list[_OptionControl]]] = []
        self._tab_icons: list[object] = []
        self._input = tk.StringVar(value=initial_inputs[0] if initial_inputs else "")
        self._status_after_id: str | None = None
        self._ready = False
        self._profile = tk.StringVar(self._root)
        self._configure_style()
        self._build()
        for control in self._controls:
            control.load_from(initial_values)
        self._input.trace_add("write", lambda *_args: self._refresh())
        self._ready = True
        self._refresh()
        self._place_window(1000, 780)

    def run(self) -> list[str] | None:
        if self._parent is None:
            self._root.mainloop()
        else:
            self._root.grab_set()
            self._parent.wait_window(self._root)
        return self._result

    def _configure_style(self) -> None:
        theme = apply_theme(self._root)
        self._background = theme.background
        self._fonts = {"title": theme.title, "bold": theme.bold, "mono": theme.mono}

    def _build(self) -> None:
        outer = ttk.Frame(self._root, padding=(16, 14, 16, 14))
        outer.pack(fill="both", expand=True)
        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(2, weight=1)

        header = ttk.Frame(outer)
        header.grid(row=0, column=0, sticky="ew")
        ttk.Label(header, text="VBS decoder run options", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            header,
            text="Select options for this run. Hover over an option to see its description and CLI flag.",
            style="Subtitle.TLabel",
        ).pack(anchor="w", pady=(2, 0))

        self._build_input_row(outer).grid(row=1, column=0, sticky="ew", pady=(12, 10))

        self._notebook = ttk.Notebook(outer)
        self._notebook.grid(row=2, column=0, sticky="nsew")
        context = _ControlContext(on_change=self._refresh, attach_tooltip=self._attach_tooltip)
        for tab, items in _layout_tabs(self._parser):
            if self._allowed_options is not None:
                filtered: list[_LayoutItem] = []
                for item in items:
                    if isinstance(item, _Section):
                        filtered.append(item)
                    else:
                        spec, actions = item
                        actions = [
                            action
                            for action in actions
                            if set(action.option_strings).intersection(self._allowed_options)
                        ]
                        if actions:
                            filtered.append((spec, actions))
                items = filtered if any(not isinstance(item, _Section) for item in filtered) else []
            if items:
                self._build_tab(tab, items, context)

        self._build_command_panel(outer).grid(row=3, column=0, sticky="ew", pady=(12, 0))
        self._build_buttons(outer).grid(row=4, column=0, sticky="ew", pady=(12, 0))

        self._root.protocol("WM_DELETE_WINDOW", self._cancel)
        self._root.bind("<Escape>", lambda _event: self._cancel())
        self._root.bind("<Control-Return>", lambda _event: self._run_selected())
        if self._parent is None:
            self._root.bind_all("<MouseWheel>", self._on_mouse_wheel)
        else:
            self._root.bind("<MouseWheel>", self._on_mouse_wheel)

    def _on_mouse_wheel(self, event: tk.Event) -> None:
        if not str(event.widget).startswith(str(self._notebook)):
            return
        tab = self._root.nametowidget(self._notebook.select())
        if isinstance(tab, _ScrollableFrame):
            tab.scroll(int(event.delta))

    def _build_input_row(self, parent: ttk.Frame) -> ttk.Frame:
        frame = ttk.LabelFrame(parent, text="Input", padding=(10, 6, 10, 8))
        frame.columnconfigure(0, weight=1)
        entry = ttk.Entry(frame, textvariable=self._input)
        entry.grid(row=0, column=0, sticky="ew")
        if self._settings_only:
            entry.state(["readonly"])
        else:
            ttk.Button(frame, text="Browse…", command=self._browse_input).grid(row=0, column=1, padx=(8, 0))
        positional = next((action for action in self._parser._actions if not action.option_strings), None)
        if positional is not None:
            _Tooltip(entry, str(positional.metavar or positional.dest), _help_text(self._parser, positional))
        return frame

    def _attach_tooltip(self, widget: tk.Widget, actions: Sequence[argparse.Action]) -> None:
        if len(actions) == 1:
            _Tooltip(widget, _option_usage(actions[0]), _help_text(self._parser, actions[0]))
            return
        title = " | ".join(_option_usage(action) for action in actions)
        body = "\n\n".join(f"{_option_usage(action)}: {_help_text(self._parser, action)}" for action in actions)
        _Tooltip(widget, title, body)

    def _build_tab(
        self,
        tab: _Tab,
        items: Sequence[_LayoutItem],
        context: _ControlContext,
    ) -> None:
        page = _ScrollableFrame(self._notebook)
        page.set_background(self._background)
        icon = tab_icon(self._root, tab.icon, _TAB_ICON_SIZE) if tab.icon else None
        if icon is None:
            self._notebook.add(page, text=tab.title)
        else:
            self._tab_icons.append(icon)
            self._notebook.add(page, text=f" {tab.title}", image=icon, compound="left")
        body = page.body
        body.columnconfigure(1, weight=1)
        row = 0
        if tab.description:
            ttk.Label(body, text=tab.description, style="Description.TLabel").grid(
                row=row,
                column=0,
                columnspan=2,
                sticky="w",
                pady=(0, 8),
            )
            row += 1
            ttk.Separator(body).grid(row=row, column=0, columnspan=2, sticky="ew", pady=(0, 6))
            row += 1
        controls: list[_OptionControl] = []
        for item in items:
            if isinstance(item, _Section):
                row = self._build_section(body, row, item.title)
                continue
            spec, actions = item
            control = _make_control(actions, spec, context, self._load_restore_index)
            control.build(body, row)
            controls.append(control)
            row += 1
        self._controls.extend(controls)
        self._tabs.append((page, self._notebook.tab(page, "text"), controls))

    @staticmethod
    def _build_section(body: ttk.Frame, row: int, title: str) -> int:
        ttk.Label(body, text=title, style="Section.TLabel").grid(
            row=row,
            column=0,
            columnspan=2,
            sticky="w",
            pady=(14, 2),
        )
        ttk.Separator(body).grid(row=row + 1, column=0, columnspan=2, sticky="ew", pady=(0, 4))
        return row + 2

    def _build_command_panel(self, parent: ttk.Frame) -> ttk.Frame:
        frame = ttk.LabelFrame(parent, text="Command line", padding=(10, 6, 10, 8))
        frame.columnconfigure(0, weight=1)
        self._command_text = tk.Text(
            frame,
            height=3,
            wrap="word",
            font=self._fonts["mono"],
            relief="solid",
            borderwidth=1,
            padx=6,
            pady=4,
            background="#ffffff",
            foreground="#1f1f1f",
            highlightthickness=0,
            cursor="xterm",
        )
        self._command_text.grid(row=0, column=0, rowspan=2, sticky="ew")
        self._command_text.bind("<Key>", self._block_text_edit)
        self._command_text.bind("<<Paste>>", lambda _event: "break")
        self._command_text.bind("<<Cut>>", lambda _event: "break")
        ttk.Button(frame, text="Copy", command=self._copy_command).grid(row=0, column=1, sticky="n", padx=(8, 0))
        self._status = ttk.Label(frame, text="", style="Status.TLabel")
        self._status.grid(row=1, column=1, sticky="n", padx=(8, 0), pady=(4, 0))
        return frame

    @staticmethod
    def _block_text_edit(event: tk.Event) -> str | None:
        navigation_keys = {"Left", "Right", "Up", "Down", "Home", "End", "Prior", "Next"}
        if event.keysym in navigation_keys or (int(event.state) & 0x4 and event.keysym.lower() in {"a", "c"}):
            return None
        return "break"

    def _build_buttons(self, parent: ttk.Frame) -> ttk.Frame:
        frame = ttk.Frame(parent)
        ttk.Button(frame, text="Reset to defaults", command=self._reset).pack(side="left")
        self._profiles = ttk.Combobox(frame, textvariable=self._profile, state="readonly", width=20)
        self._profiles.pack(side="left", padx=(12, 6))
        self._profiles.bind("<<ComboboxSelected>>", lambda _event: self._load_profile())
        ttk.Button(frame, text="Save profile as...", command=self._save_profile).pack(side="left")
        self._reload_profiles()
        run_button = ttk.Button(
            frame,
            text="Apply" if self._settings_only else "Run",
            command=self._run_selected,
            default="active",
            style="Primary.TButton",
        )
        run_button.pack(side="right")
        if self._settings_only:
            _Tooltip(run_button, "Apply settings", "Save these options for the selected backup (Ctrl+Enter).")
        else:
            _Tooltip(run_button, "Run decoder", "Start decoding with the command line shown above (Ctrl+Enter).")
        test_button = ttk.Button(frame, text="Test Run", command=lambda: self._run_selected(dry_run=True))
        if not self._settings_only:
            test_button.pack(side="right", padx=(0, 8))
        dry_run_action = self._parser._option_string_actions.get(_DRY_RUN_OPTION)
        test_help = _help_text(self._parser, dry_run_action) if dry_run_action is not None else ""
        _Tooltip(test_button, f"Test run ({_DRY_RUN_OPTION})", f"{test_help}. Uses the command line shown above.")
        ttk.Button(frame, text="Cancel", command=self._cancel).pack(side="right", padx=(0, 16))
        return frame

    def _reload_profiles(self) -> None:
        try:
            self._profile_values = load_profiles()
        except (OSError, ValueError) as exc:
            self._profile_values = {}
            messagebox.showerror("Cannot load profiles", str(exc), parent=self._root)
        self._profiles.configure(values=sorted(self._profile_values, key=str.casefold))

    def _load_profile(self) -> None:
        try:
            argv = profile_tokens(self._parser, self._profile_values[self._profile.get()])
        except (ValueError, KeyError) as exc:
            messagebox.showerror("Cannot load profile", str(exc), parent=self._root)
            return
        _, values = split_initial_argv(self._parser, argv)
        self._ready = False
        for control in self._controls:
            control.reset()
            control.load_from(values)
        self._ready = True
        self._refresh()

    def _save_profile(self) -> None:
        name = simpledialog.askstring(
            "Save profile as",
            "Profile name:",
            initialvalue=self._profile.get(),
            parent=self._root,
        )
        if name is None:
            return
        if name.strip() in self._profile_values and not messagebox.askyesno(
            "Replace profile",
            f'Replace profile "{name.strip()}"?',
            parent=self._root,
        ):
            return
        try:
            save_profile(name, profile_tokens(self._parser, self._selected_argv()))
        except (OSError, ValueError) as exc:
            messagebox.showerror("Cannot save profile", str(exc), parent=self._root)
            return
        self._reload_profiles()
        self._profile.set(name.strip())

    def _place_window(self, width: int, height: int) -> None:
        self._root.update_idletasks()
        screen_width = self._root.winfo_screenwidth()
        screen_height = self._root.winfo_screenheight()
        width = min(width, screen_width - 40)
        height = min(height, screen_height - 80)
        x = max(0, (screen_width - width) // 2)
        y = max(0, (screen_height - height) // 3)
        self._root.geometry(f"{width}x{height}+{x}+{y}")

    def _control(self, option: str) -> _OptionControl | None:
        return next((control for control in self._controls if control.option == option), None)

    def _control_value(self, option: str) -> str:
        control = self._control(option)
        return control.value.get().strip() if isinstance(control, _ValueControl) else ""

    def _load_restore_index(self) -> tuple[list[_BackupIndexRow], str]:
        """Backup rows for the restore picker, located like ``--restore-backup`` does at run time."""
        location_text = self._control_value(_RESTORE_INDEX_OPTION)
        if not location_text:
            raise ValueError("Set the backup index directory or index file first.")
        location = Path(location_text).resolve()
        if location.is_file():
            return _read_backup_index_rows([location]), f"Backups listed in {location}"
        if not location.is_dir():
            raise ValueError(f"Backup index directory or file does not exist:\n{location}")
        restore_dir = location
        input_text = self._input.get().strip()
        if not input_text:
            raise ValueError("Select the input video first; the backup index name is derived from it.")
        input_path = Path(input_text).resolve()
        index_paths = _existing_restore_backup_index_paths(input_path, restore_backup_dir=restore_dir)
        if not index_paths:
            raise ValueError(f"No backup index (index.json) for {input_path.name} was found in:\n{restore_dir}")
        return _read_backup_index_rows(index_paths), f"Backups listed in {index_paths[0]}"

    def _selected_argv(self) -> list[str]:
        argv: list[str] = []
        input_path = self._input.get().strip()
        if input_path:
            argv.append(input_path)
        for control in self._controls:
            argv.extend(control.tokens())
        return argv

    def _refresh(self) -> None:
        if not self._ready:
            return
        restore_control = self._control(_RESTORE_BACKUP_OPTION)
        if isinstance(restore_control, _RestoreBackupControl):
            restore_control.set_picker_mode(bool(self._control_value(_RESTORE_INDEX_OPTION)))
        for control in self._controls:
            control.refresh_style()
        for page, title, controls in self._tabs:
            active_count = sum(1 for control in controls if control.is_active())
            self._notebook.tab(page, text=f"{title} ({active_count})" if active_count else title)
        command = format_command_line([*self._program, *self._selected_argv()])
        self._command_text.delete("1.0", "end")
        self._command_text.insert("1.0", command)

    def _copy_command(self) -> None:
        self._root.clipboard_clear()
        self._root.clipboard_append(self._command_text.get("1.0", "end-1c"))
        self._show_status("Copied")

    def _show_status(self, text: str) -> None:
        self._status.configure(text=text)
        if self._status_after_id is not None:
            self._root.after_cancel(self._status_after_id)
        self._status_after_id = self._root.after(1800, lambda: self._status.configure(text=""))

    def _browse_input(self) -> None:
        current = Path(self._input.get().strip()) if self._input.get().strip() else None
        initial_dir = str(current.parent) if current is not None and current.parent.is_dir() else None
        selected = filedialog.askopenfilename(
            parent=self._root,
            title="Select video or .vbss dump",
            initialdir=initial_dir,
            filetypes=_INPUT_FILETYPES,
        )
        if selected:
            self._input.set(str(Path(selected)))

    def _reset(self) -> None:
        self._ready = False
        for control in self._controls:
            control.reset()
        self._ready = True
        self._refresh()

    def _run_selected(self, *, dry_run: bool = False) -> None:
        argv = [*self._selected_argv(), *([_DRY_RUN_OPTION] if dry_run else [])]
        error = _parse_error(self._parser, argv)
        if error is not None:
            messagebox.showerror("Invalid options", error, parent=self._root)
            return
        self._result = argv
        if self._on_profile_applied is not None:
            name = self._profile.get()
            saved = self._profile_values.get(name)
            current = vars(self._parser.parse_args(argv))
            expected = vars(self._parser.parse_args(saved)) if saved is not None else {}
            matches = saved is not None and all(
                current[action.dest] == expected[action.dest]
                for control in self._controls
                for action in control.actions
            )
            self._on_profile_applied(name if matches else None)
        self._root.destroy()

    def _cancel(self) -> None:
        self._result = None
        self._root.destroy()


def _parse_error(parser: argparse.ArgumentParser, argv: Sequence[str]) -> str | None:
    stderr = io.StringIO()
    try:
        with contextlib.redirect_stderr(stderr):
            parser.parse_args(list(argv))
    except SystemExit:
        lines = [line for line in stderr.getvalue().splitlines() if "error:" in line]
        message = lines[-1] if lines else stderr.getvalue().strip()
        return message.split("error:", 1)[-1].strip() or "Invalid options"
    return None


def select_runtime_options(
    parser: argparse.ArgumentParser,
    initial_argv: Sequence[str],
    *,
    parent: tk.Misc | None = None,
    settings_only: bool = False,
    allowed_options: frozenset[str] | None = None,
    on_profile_applied: Callable[[str | None], None] | None = None,
) -> list[str] | None:
    """Open the options wizard prefilled from ``initial_argv``; return the selected argv or None on cancel."""
    return _RuntimeOptionsGui(
        parser,
        initial_argv,
        parent=parent,
        settings_only=settings_only,
        allowed_options=allowed_options,
        on_profile_applied=on_profile_applied,
    ).run()
