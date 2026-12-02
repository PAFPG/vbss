from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

from vbsdecode._backup_index import _read_backup_index_rows
from vbsdecode._block_repair import BlockRepairOptions
from vbsdecode._params_gui_backup_picker import format_backup_selection
from vbsdecode._params_gui_layout import PARAMS_GUI_TABS, _Option, layout_options
from vbsdecode.cli import _build_arg_parser
from vbsdecode.runtime_options_gui import (
    _OTHER_TAB,
    PARAMS_GUI_OPTION,
    _help_text,
    _is_runtime_action,
    _layout_tabs,
    _parse_error,
    _primary_option,
    _repair_choice_help,
    _runtime_actions,
    format_command_line,
    split_initial_argv,
)


def test_runtime_options_gui_hides_merge_wizard_and_dry_run_options() -> None:
    parser = _build_arg_parser()
    visible_options = {
        option
        for group in parser._action_groups
        for action in group._group_actions
        if _is_runtime_action(action)
        for option in action.option_strings
    }

    assert "--merge" not in visible_options
    assert "--merge-dir" not in visible_options
    assert PARAMS_GUI_OPTION not in visible_options
    assert "--dry-run" not in visible_options
    assert "--inspect" in visible_options
    assert "--use-vbss" in visible_options
    assert "--restore-backup" in visible_options


def test_cli_and_gui_help_describe_standard_repairs():
    parser = _build_arg_parser()
    actions = parser._option_string_actions
    repair_help = _help_text(parser, actions["--repair-blocks"])
    assert "FileSystem Standard accepts sync, number, bit-vote" in repair_help
    assert "ghost, missing-sector, known and adf-w are floppy-only" in repair_help
    assert "FAST/FASTCOMPR ignore this option" in repair_help
    assert "repairs remain enabled" in _help_text(parser, actions["--no-repair"])
    assert "FileSystem Standard" in _help_text(parser, actions["--tbc"])
    for option in ("--slot-phase-jitter", "--y0-jitter", "--col-jitter"):
        assert "Floppy Backup and FileSystem Standard" in _help_text(parser, actions[option])
    assert "Sampling jitter is unaffected" in _help_text(parser, actions["--no-repair"])
    help_output = " ".join(parser.format_help().split())
    assert "FileSystem Standard accepts sync, number, bit-vote" in help_output


def test_gui_method_tooltips_follow_standard_support():
    for method in BlockRepairOptions().methods:
        assert _repair_choice_help(method).startswith("Floppy Backup and FileSystem Standard.")
    for method in ("ghost", "missing-sector", "known", "adf-w"):
        assert _repair_choice_help(method).startswith("Floppy Backup only; ignored by FileSystem Standard.")
    for method in ("sync", "number"):
        assert "remains enabled with --no-repair" in _repair_choice_help(method)
    assert "Disabled by --no-repair" in _repair_choice_help("bit-vote")
    parser = _build_arg_parser()
    actions = parser._option_string_actions
    for option in ("--repair-max-candidates-per-block", "--repair-max-combinations"):
        assert "FileSystem Standard" in _help_text(parser, actions[option])
    for option in ("--repair-max-passes", "--dos-crc-repair-max-passes"):
        assert "Floppy Backup only" in _help_text(parser, actions[option])


def test_split_initial_argv_separates_input_and_raw_option_values() -> None:
    parser = _build_arg_parser()

    positionals, values = split_initial_argv(
        parser,
        ["capture.avi", PARAMS_GUI_OPTION, "--brief", "--scan", "i", "--repair-blocks=crc,sync", "--scan-from", "0:10"],
    )

    assert positionals == ["capture.avi"]
    assert values == {
        "params_gui": [],
        "brief": [],
        "scan": ["i"],
        "repair_blocks": ["crc,sync"],
        "scan_from": ["0:10"],
    }


def test_format_command_line_quotes_paths_with_spaces() -> None:
    command = format_command_line(["python", "vbss.py", "my capture.avi", "--scan", "p"])

    expected_path = '"my capture.avi"' if os.name == "nt" else "'my capture.avi'"
    assert command == f"python vbss.py {expected_path} --scan p"


def test_parse_error_reports_argparse_message_without_exiting() -> None:
    parser = _build_arg_parser()

    assert _parse_error(parser, ["capture.avi", "--scan", "p"]) is None
    assert "--scan" in str(_parse_error(parser, ["capture.avi", "--scan", "x"]))


def test_params_gui_layout_places_every_runtime_option_exactly_once() -> None:
    parser = _build_arg_parser()
    runtime_options = {_primary_option(action) for action in _runtime_actions(parser)}
    placed = layout_options()

    assert [option for option, count in Counter(placed).items() if count > 1] == []
    assert sorted(set(placed) - runtime_options) == []
    assert sorted(runtime_options - set(placed)) == []
    assert _OTHER_TAB not in [tab for tab, _items in _layout_tabs(parser)]


def test_params_gui_layout_labels_and_choice_labels_match_parser() -> None:
    parser = _build_arg_parser()
    option_actions = parser._option_string_actions
    for tab in PARAMS_GUI_TABS:
        assert tab.icon
        for item in tab.items:
            if not isinstance(item, _Option):
                continue
            assert item.label and not item.label.startswith("-")
            if len(item.options) > 1:
                assert all(option_actions[option].nargs == 0 for option in item.options)
                assert {key for key, _label in item.choice_labels} == set(item.options)
            elif item.choice_labels:
                choices = {str(choice) for choice in option_actions[item.options[0]].choices or ()}
                assert {key for key, _label in item.choice_labels} == choices


def test_params_gui_exclusive_choices_without_default_offer_an_omit_radio() -> None:
    parser = _build_arg_parser()
    option_actions = parser._option_string_actions
    for tab in PARAMS_GUI_TABS:
        for item in tab.items:
            if not isinstance(item, _Option):
                continue
            action = option_actions[item.options[0]]
            is_exclusive = len(item.options) > 1 or action.choices is not None
            if is_exclusive and action.default in (None, False):
                assert item.none_label, item.options


def test_params_gui_slider_ranges_match_parser_bounds() -> None:
    parser = _build_arg_parser()
    sliders = [item for tab in PARAMS_GUI_TABS for item in tab.items if isinstance(item, _Option) and item.value_range]

    assert {item.options[0] for item in sliders} == {"--id-threshold", "--sector"}
    for item in sliders:
        assert item.value_range is not None
        low, high = item.value_range
        option = item.options[0]
        assert _parse_error(parser, ["capture.avi", option, str(low)]) is None
        assert _parse_error(parser, ["capture.avi", option, str(high)]) is None
        assert _parse_error(parser, ["capture.avi", option, str(high + 1)]) is not None
        assert _parse_error(parser, ["capture.avi", option, str(low - 1)]) is not None


def test_params_gui_identification_is_not_a_repair_option() -> None:
    tab_by_option = {
        option: tab.title
        for tab in PARAMS_GUI_TABS
        for item in tab.items
        if isinstance(item, _Option)
        for option in item.options
    }

    assert tab_by_option["--id"] == "Verify & identify"
    assert tab_by_option["--very-verbose"] == "General"
    assert tab_by_option["--tbc"] == "Floppy decode"
    assert "--tag-dir" not in tab_by_option
    assert "--split-log" not in tab_by_option
    assert "--desperate-repair" not in tab_by_option


def test_format_backup_selection_compacts_ranges() -> None:
    assert format_backup_selection([5, 1, 2, 3, 9, 8]) == "1-3,5,8-9"
    assert format_backup_selection([]) == ""


def test_read_backup_index_rows_keeps_first_occurrence(tmp_path: Path) -> None:
    first = tmp_path / "a.json"
    first.write_text(
        json.dumps(
            {
                "backups": [
                    {
                        "backup_number": 1,
                        "backup_name": "Game A",
                        "bad_sectors": 0,
                        "start": {"frame": 10},
                        "end": {"frame": 250},
                    },
                    {
                        "backup_number": 2,
                        "backup_name": "Game B",
                        "bad_sectors": 3,
                        "start": {"frame": 260},
                        "end": {"frame": None},
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    second = tmp_path / "b.json"
    second.write_text(
        json.dumps(
            {
                "backups": [
                    {
                        "backup_number": 1,
                        "backup_name": "Other",
                        "bad_sectors": 0,
                        "start": {"frame": 1},
                        "end": {"frame": 2},
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    rows = _read_backup_index_rows([first, second])

    assert [(row.backup_number, row.label, row.bad_sectors, row.end_frame) for row in rows] == [
        (1, "Game A", 0, 250),
        (2, "Game B", 3, None),
    ]


def test_params_gui_split_video_reports_missing_ffmpeg(monkeypatch) -> None:
    import vbsdecode._output_paths as output_paths
    from vbsdecode import _params_gui_layout

    split_video = next(
        item
        for tab in PARAMS_GUI_TABS
        for item in tab.items
        if isinstance(item, _Option) and item.options == ("--split-video",)
    )
    assert split_video.unavailable_reason is _params_gui_layout._ffmpeg_unavailable_reason

    monkeypatch.setattr(output_paths, "ffmpeg_copy_available", lambda: True)
    assert split_video.unavailable_reason() is None
    monkeypatch.setattr(output_paths, "ffmpeg_copy_available", lambda: False)
    assert split_video.unavailable_reason() == output_paths.FFMPEG_UNAVAILABLE_HINT


def test_params_gui_restore_index_offers_directory_and_index_dialogs(monkeypatch, tmp_path: Path) -> None:
    import tkinter as tk
    from tkinter import ttk

    import pytest

    from vbsdecode import runtime_options_gui as gui

    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Tk is not available")
    root.withdraw()
    try:
        action = _build_arg_parser()._option_string_actions["--restore-index"]
        context = gui._ControlContext(on_change=lambda: None, attach_tooltip=lambda widget, actions: None)
        spec = _Option(options=("--restore-index",), label="Index directory or file")
        control = gui._make_control([action], spec, context, lambda: ([], ""))
        parent = ttk.Frame(root)
        control.build(parent, 0)
        frame = next(widget for widget in parent.winfo_children() if isinstance(widget, ttk.Frame))
        buttons = {
            str(widget.cget("text")): widget for widget in frame.winfo_children() if isinstance(widget, ttk.Button)
        }
        assert set(buttons) == {"Folder...", "Index..."}

        monkeypatch.setattr(gui.filedialog, "askdirectory", lambda **kwargs: str(tmp_path))
        buttons["Folder..."].invoke()
        assert control.tokens() == ["--restore-index", str(tmp_path)]

        index_path = tmp_path / "index.json"
        dialog_options = {}

        def select_index(**kwargs):
            dialog_options.update(kwargs)
            return str(index_path)

        monkeypatch.setattr(gui.filedialog, "askopenfilename", select_index)
        buttons["Index..."].invoke()
        assert control.tokens() == ["--restore-index", str(index_path)]
        assert dialog_options["filetypes"][0] == ("Backup index", "*.json")
    finally:
        root.destroy()


def test_multichoice_all_toggles_group_and_tracks_selection() -> None:
    import tkinter as tk
    from tkinter import ttk

    import pytest

    from vbsdecode import runtime_options_gui as gui

    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Tk is not available")
    root.withdraw()
    try:
        action = _build_arg_parser()._option_string_actions["--repair-blocks"]
        context = gui._ControlContext(on_change=lambda: None, attach_tooltip=lambda widget, actions: None)
        control = gui._MultiChoiceControl(
            [action], _Option(options=("--repair-blocks",), label="Repair classes"), context, ("known", "sync")
        )
        parent = ttk.Frame(root)
        control.build(parent, 0)
        frame = next(widget for widget in parent.winfo_children() if isinstance(widget, ttk.Frame))
        buttons = {str(widget.cget("text")): widget for widget in frame.winfo_children()}
        select_all = buttons["all"]
        assert int(select_all.grid_info()["row"]) == 0
        assert all(int(buttons[choice].grid_info()["row"]) > 0 for choice in ("known", "sync"))
        assert not control._all.get()

        select_all.invoke()
        assert control.tokens() == ["--repair-blocks", "all"]
        assert control._all.get()
        select_all.invoke()
        assert control.tokens() == []
        assert not control._all.get()

        buttons["known"].invoke()
        assert not control._all.get()
        buttons["sync"].invoke()
        assert control._all.get()
        assert control.tokens() == ["--repair-blocks", "all"]
        buttons["known"].invoke()
        assert not control._all.get()
        assert control.tokens() == ["--repair-blocks", "sync"]
        select_all.invoke()
        assert control.tokens() == ["--repair-blocks", "all"]

        control.load(["known"])
        assert not control._all.get()
        assert control.tokens() == ["--repair-blocks", "known"]
        control.load(["known,sync"])
        assert control._all.get()
        assert control.tokens() == ["--repair-blocks", "all"]
        control.load(["all"])
        assert control._all.get()
        assert all(var.get() for var in control._vars.values())
        assert control.tokens() == ["--repair-blocks", "all"]
        control.reset()
        assert not control._all.get()
        assert control.tokens() == []
    finally:
        root.destroy()


def test_restore_backup_requires_index_and_follows_it_in_layout() -> None:
    import tkinter as tk
    from tkinter import ttk

    import pytest

    from vbsdecode import runtime_options_gui as gui

    restore = next(tab for tab in PARAMS_GUI_TABS if tab.title == "Restore")
    options = [option for item in restore.items if isinstance(item, _Option) for option in item.options]
    assert options.index("--restore-index") < options.index("--restore-backup")
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Tk is not available")
    root.withdraw()
    try:
        action = _build_arg_parser()._option_string_actions["--restore-backup"]
        context = gui._ControlContext(on_change=lambda: None, attach_tooltip=lambda widget, actions: None)
        control = gui._RestoreBackupControl(
            [action], _Option(options=("--restore-backup",), label="Backups"), context, lambda: ([], "")
        )
        parent = ttk.Frame(root)
        control.build(parent, 0)
        control.load(["1-3"])
        assert control._picker_button.instate(["disabled"])
        assert control.tokens() == []
        assert not any(isinstance(widget, ttk.Entry) for widget in control._picker_frame.winfo_children())
        control.set_picker_mode(True)
        assert control._picker_button.instate(["!disabled"])
        assert control.tokens() == ["--restore-backup", "1-3"]
        control.set_picker_mode(False)
        assert control._picker_button.instate(["disabled"])
        assert control.tokens() == []
    finally:
        root.destroy()


def test_backup_picker_uses_treeview_and_filters_unavailable_rows() -> None:
    import tkinter as tk
    from tkinter import ttk

    import pytest

    from vbsdecode._backup_index import _BackupIndexRow
    from vbsdecode._params_gui_backup_picker import _BackupPickerDialog

    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Tk is not available")
    root.withdraw()
    try:
        dialog = _BackupPickerDialog.__new__(_BackupPickerDialog)
        dialog._rows = {
            1: _BackupIndexRow(1, "Complete", 0, "ID 1", 10, 20),
            2: _BackupIndexRow(2, "Incomplete", 3, "ID 2", 30, 40),
            3: _BackupIndexRow(3, "Unavailable", None, "", None, None),
        }
        dialog._result = None
        dialog._window = tk.Toplevel(root)
        dialog._window.withdraw()
        dialog._build("Index")
        assert isinstance(dialog._list, ttk.Treeview)
        assert str(dialog._list.cget("selectmode")) == "extended"
        assert dialog._list.get_children() == ("1", "2", "3")
        assert dialog._list.item("2", "values") == ("002", "Incomplete", "3", "ID 2", "30–40")
        dialog._set_checked([1, 2, 3])
        assert dialog._list.selection() == ("1", "2")
        assert dialog._count.cget("text") == "2 of 3 selected"
        dialog._list.selection_add("3")
        dialog._refresh()
        assert dialog._list.selection() == ("1", "2")
        dialog._check_incomplete()
        assert dialog._list.selection() == ("2",)
        dialog._set_checked([])
        assert dialog._list.selection() == ()
        dialog._set_checked([2, 1])
        dialog._accept()
        assert dialog._result == [1, 2]
    finally:
        root.destroy()


def test_params_gui_unavailable_flag_is_disabled_and_never_emitted() -> None:
    import tkinter as tk

    import pytest

    from vbsdecode.runtime_options_gui import _ControlContext, _FlagControl

    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Tk is not available")
    root.withdraw()
    try:
        action = next(action for action in _build_arg_parser()._actions if "--split-video" in action.option_strings)
        context = _ControlContext(on_change=lambda: None, attach_tooltip=lambda widget, actions: None)
        spec = _Option(options=("--split-video",), label="Split", unavailable_reason=lambda: "no ffmpeg")
        control = _FlagControl([action], spec, context)
        frame = tk.Frame(root)
        control.build(frame, 0)
        control.load([])

        assert control.name_widget.instate(["disabled"])
        assert control.tokens() == []

        available = _FlagControl([action], _Option(options=("--split-video",), label="Split"), context)
        available.load([])
        assert available.tokens() == ["--split-video"]
    finally:
        root.destroy()
